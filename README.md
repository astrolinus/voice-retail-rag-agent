# Retail Store AI Assistant (RAG Model)

A voice- and text-enabled Retrieval-Augmented Generation (RAG) assistant designed to help retail store employees quickly answer product, inventory, and store-policy questions.

## Overview

The assistant combines local Chroma vector search, `rank-bm25` lexical search, Hugging Face embeddings, OpenAI Whisper (`base`), and Google Gemini via LangChain:

1. **Vector Store & Hybrid Retrieval (`vector.py`)**:
   - Loads `embeddings_model`, `catalog_path`, `policies_dir`, `erp_path`, `product_top_k`, and `policy_top_k` from `[project_var]` in `config.toml`.
   - Reads the product catalog from `archive/shop-product-catalog.csv` (enriching records with optional ERP inventory data from `erp_path`) plus optional store policy documents (`.txt`, `.md`, `.csv`) from `policies_dir`.
   - Embeds documents using Hugging Face embeddings (`mixedbread-ai/mxbai-embed-large-v1` by default) into persistent Chroma collections (`Product_Details` and `Store_Policies`) at `./Chroma_langchain_db`.
   - Stores a SHA-256 fingerprint of `embeddings_model` and corpus file contents in each collection's metadata so any config or corpus update automatically resets and re-indexes stale vectors.
   - Exposes `DualHybridRetriever`, combining Chroma dense similarity and `rank-bm25` lexical scores via Reciprocal Rank Fusion to fetch the **Top-4 products** (`product_top_k = 4`) and **Top-2 policies** (`policy_top_k = 2`) per query.

2. **Voice Input & Command Parsing (`voice.py`)**:
   - Decodes WAV recordings captured in the browser via Streamlit's `st.audio_input()` (`16000` Hz, resampling automatically if needed) into `float32` waveforms without requiring `ffmpeg`.
   - Loads the OpenAI Whisper `base` model on demand (using FP32 on CPU/MPS and FP16 on CUDA) and transcribes spoken queries.
   - Recognizes spoken/typed control commands (`clear`, `clear history`, `clear chat`, `reset`, and CLI `q`/`quit`/`exit`).

3. **Shared RAG Chain & Frontends (`rag.py`, `app.py`, `main.py`, `launcher/`)**:
   - `rag.py` loads `config.toml` (`[project_var]`) and `.env`, initializes `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`, `temperature = 0.2` by default) with `StrOutputParser`, and exposes `get_retriever()`.
   - `app.py` provides the Streamlit web frontend with pinned `st.audio_input()` voice recording, `st.chat_input()` text chat, streaming responses, and an expandable **Matched sources** view.
   - `launcher/` packages the Windows setup script, desktop shortcut installer, icon, and Streamlit launcher (`uv run rag-model` or double-clicking the desktop icon).
   - `main.py` provides a lightweight text-only terminal CLI.

## Project Structure

Download the Product Catalog dataset by Supratim Nag at:
https://www.kaggle.com/datasets/supratimnag06/shop-product-catalog

- `app.py` — Streamlit web frontend with `st.audio_input()`, chat history, and matched product/policy sources.
- `launcher/` — Self-contained desktop setup & launcher folder (`create_desktop_shortcut.ps1`, `launch_app.bat`, `launcher.py`, `app_icon.ico`).
- `main.py` — Lightweight text-only terminal CLI loop.
- `rag.py` — Shared configuration loader, Gemini prompt chain, and catalog retriever helpers.
- `voice.py` — In-memory WAV decoding, OpenAI Whisper transcription, and voice command parsing.
- `vector.py` — Catalog/ERP/policy ingestion, Chroma fingerprint validation, and `rank-bm25` hybrid retriever (`product_top_k = 4`, `policy_top_k = 2`).
- `config.toml` — Embedding, Gemini, temperature, corpus paths, and retrieval count configuration (`[project_var]`).
- `.env` — Environment variables storing your Gemini API key (`GOOGLE_API_KEY` or `GEMINI_API_KEY`).
- `pyproject.toml` & `uv.lock` — Project configuration, dependencies, and lockfile managed by `uv`.
- `.python-version` — Pinned Python version (`3.13`).
- `archive/` — Directory created for placing the store's product/inventory catalog dataset (`shop-product-catalog.csv`). The directory structure is tracked in Git while your data files stay gitignored.
- `data/policies/` & `data/erp_inventory.csv` — Directory and starter file for store policy files (`.txt`, `.md`, `.csv`, such as `returns_warranty.md` and `active_promos.md`) and ERP inventory data (kept gitignored while preserving the folder structure).
- `Chroma_langchain_db/` — Local persistent Chroma database (created automatically on first run; gitignored alongside `erp.db` and `.env`).

## Prerequisites & Data Placement

- **Windows PowerShell** (for the automated desktop setup script) or **Python 3.13+** with **[uv](https://docs.astral.sh/uv/)**
- **Google Gemini API key** (stored in `.env`)

The `archive/` and `data/policies/` directories are pre-created in the repository (and ensured at runtime) so you have dedicated locations for your store documents:
- Place the product catalog CSV at `archive/shop-product-catalog.csv`.
- Place store policy documents (`.txt`, `.md`, or `.csv`, such as `returns_warranty.md` and `active_promos.md`) inside `data/policies/`.
- Place or update ERP stock/inventory rows in `data/erp_inventory.csv` (matched by `ProductID`).

All data files inside these directories—along with `.env`, `Chroma_langchain_db/`, and `erp.db`—are ignored by `.gitignore` while the folder structure itself is tracked in Git.

## Setup & Usage

1. **Install `uv`, sync dependencies, and create the Desktop shortcut (Windows)**:

   Run the setup script once from the project root in PowerShell:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\launcher\create_desktop_shortcut.ps1
   ```

   This script will:
   - Locate `uv` or install it automatically (via Astral's installer or `winget`) and add it to your `PATH`.
   - Run `uv sync` to create `.venv` (installing Python `3.13` if needed) and install all locked dependencies from `uv.lock`.
   - Create **Retail Store AI Assistant.lnk** on your Desktop pointing to `launcher\launch_app.bat`.

   *(If you prefer manual environment setup without creating a Desktop shortcut, run `uv sync` directly.)*

2. **Set your Gemini API key**:

   Create a `.env` file in the project root and add your API key (`GOOGLE_API_KEY` or `GEMINI_API_KEY`; `.env` is ignored by `.gitignore`):

   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```

3. **Verify your store data files**:

   Ensure `archive/shop-product-catalog.csv` is in place, and optionally add or customize policy markdown files in `data/policies/` (e.g., `returns_warranty.md`, `active_promos.md`) and inventory rows in `data/erp_inventory.csv`.

4. **(Optional) Configure models, paths, and retrieval counts**:

   `config.toml` is the single source of truth for model, temperature, corpus path, and Top-k settings (speech recognition uses Whisper `base`):

   ```toml
   [project_var]

   embeddings_model = "mixedbread-ai/mxbai-embed-large-v1"
   google_model = "gemini-3.5-flash-lite"
   temperature = 0.2
   catalog_path = "archive/shop-product-catalog.csv"
   policies_dir = "data/policies"
   erp_path = "data/erp_inventory.csv"
   product_top_k = 4
   policy_top_k = 2
   ```

5. **Launch the Web & Voice Assistant (recommended)**:

   - **Desktop icon**: Double-tap **Retail Store AI Assistant** on your Desktop (or run `.\launcher\launch_app.bat`).
   - **Launcher CLI**:

     ```bash
     uv run rag-model
     ```

     Supports `--port <PORT>` (default `8501`) and `--no-browser`. If the assistant is already running on that port, the launcher opens the existing URL instead of starting a duplicate server. Close the console window or press `Ctrl+C` to stop the server.
   - **Direct Streamlit command**:

     ```bash
     uv run streamlit run app.py
     ```

   **Using the web UI**:
   - **Voice query**: Click the microphone widget (`Speak a query or say 'clear'`) at the bottom, speak your question, and stop recording—Whisper transcribes it and queries the catalog/policies automatically. Say `"clear"` or `"clear history"` to reset the conversation.
   - **Text query**: Type in the bottom chat box (`Ask a question about store products...`).
   - **Matched sources & reset**: Expand **Matched sources** beneath any reply to inspect retrieved products, ERP fields, and policy snippets, or click **Clear chat** in the sidebar.

6. **Run the text-only CLI (optional)**:

   ```bash
   uv run main.py
   ```

   Enter product queries at the prompt, type `clear` / `clear history` to reset context, `help` to list commands, or `q` / `quit` / `exit` to leave.
