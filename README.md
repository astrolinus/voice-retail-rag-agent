# Retail Store AI Assistant (RAG Model)

A Retrieval-Augmented Generation (RAG) CLI assistant designed to help retail store employees quickly answer product-related questions using a product catalog.

## Overview

The assistant combines a local vector database (Chroma) with Hugging Face embeddings and Google Gemini via LangChain:

1. **Vector Store & Hybrid Retrieval (`vector.py`)**:
   - Loads `embeddings_model`, `catalog_path`, `policies_dir`, `erp_path`, `product_top_k`, and `policy_top_k` from `[project_var]` in `config.toml`.
   - Reads the product catalog from `archive/shop-product-catalog.csv` (and enriches records with optional ERP inventory data from `erp_path` if present) plus optional store policy documents (`.txt`, `.md`, `.csv`) from `policies_dir`.
   - Embeds documents using Hugging Face embeddings (`mixedbread-ai/mxbai-embed-large-v1` by default) into persistent Chroma collections (`Product_Details` and `Store_Policies`) at `./Chroma_langchain_db`.
   - Stores a SHA-256 fingerprint of `embeddings_model` and corpus file contents in each collection's metadata so any config or corpus update automatically resets and re-indexes stale vectors.
   - Exposes a hybrid `DualHybridRetriever` combining Chroma dense similarity and `rank-bm25` lexical scores via Reciprocal Rank Fusion to fetch the **Top-4 products** (`product_top_k = 4`) and **Top-2 policies** (`policy_top_k = 2`) per query.

2. **Voice Input & Command Parsing (`voice.py`)**:
   - Decodes WAV recordings captured in the browser via Streamlit's `st.audio_input()` (default 16 kHz, resampling automatically when needed) into `float32` waveforms without requiring `ffmpeg`.
   - Loads the OpenAI Whisper `base` model on demand and transcribes spoken queries.
   - Supports spoken `"clear"` / `"clear history"` commands alongside natural-language product queries.

3. **Shared RAG Chain & Frontends (`rag.py`, `app.py`, `main.py`)**:
   - `rag.py` loads `config.toml` (`[project_var]`) and `.env`, initializes `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite` by default) with `StrOutputParser`, and exposes the Chroma catalog `retriever`.
   - `app.py` provides the Streamlit web frontend with `st.audio_input()` voice recording, `st.chat_input()` text chat, streaming responses, and matched catalog products.
   - `main.py` provides a text-only terminal CLI.

## Project Structure

Download the Product Catalog dataset by Supratim Nag at:
https://www.kaggle.com/datasets/supratimnag06/shop-product-catalog

- `app.py` — Streamlit web frontend with `st.audio_input()`, chat history, and matched product sources.
- `main.py` — Lightweight text-only terminal CLI loop.
- `rag.py` — Shared configuration loader, Gemini prompt chain, and catalog retriever helpers.
- `voice.py` — In-memory WAV decoding, OpenAI Whisper transcription, and voice command parsing.
- `vector.py` — Catalog/ERP/policy ingestion, Chroma fingerprint validation, and `rank-bm25` hybrid retriever (`product_top_k = 4`, `policy_top_k = 2`).
- `config.toml` — Embedding, Gemini, corpus paths, and retrieval count configuration (`[project_var]`).
- `.env` — Environment variables storing your Gemini API key (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).
- `pyproject.toml` & `uv.lock` — Project configuration, dependencies, and lockfile managed by `uv`.
- `.python-version` — Pinned Python version (`3.13`).
- `archive/` — Directory created for placing the store's product/inventory catalog dataset (`shop-product-catalog.csv`). The directory structure is tracked in Git while your data files stay gitignored.
- `data/policies/` & `data/erp_inventory.csv` — Directory and starter file for store policy markdown files (e.g., `returns_warranty.md`, `active_promos.md`) and ERP inventory data (kept gitignored while preserving the folder structure).
- `Chroma_langchain_db/` — Local persistent Chroma database (created automatically on first run; gitignored alongside `erp.db` and `.env`).

## Prerequisites & Data Placement

- **Python 3.13+** (specified in `.python-version` and `pyproject.toml`)
- **[uv](https://docs.astral.sh/uv/)** for environment and dependency management
- **Google Gemini API key** (stored in `.env`)

The `archive/` and `data/policies/` directories are pre-created in the repository (and ensured at runtime) so you have dedicated locations to place the store's different documents:
- Place the product catalog CSV at `archive/shop-product-catalog.csv`.
- Place store policy documents (`.txt`, `.md`, or `.csv`, such as `returns_warranty.md` and `active_promos.md`) inside `data/policies/`.
- Place or update ERP stock/inventory rows in `data/erp_inventory.csv` (matched by `ProductID`).

All data files inside these directories—along with `.env`, `Chroma_langchain_db/`, and `erp.db`—are ignored by `.gitignore` while the folder structure itself is tracked in Git.

## Setup & Usage

1. **Install dependencies**:

   ```bash
   uv sync
   ```

2. **Set your Gemini API key**:

   Create a `.env` file in the project root and add your API key (either `GOOGLE_API_KEY` or `GEMINI_API_KEY`; `.env` is ignored by `.gitignore`):

   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```

3. **(Optional) Configure models, paths, and retrieval counts**:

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

4. **Run the Streamlit web app (recommended, with voice input)**:

   ```bash
   uv run streamlit run app.py
   ```

   - **Voice query**: Record with the microphone widget (`st.audio_input`) to transcribe with Whisper and query the catalog (say `clear` / `clear history` to reset chat).
   - **Text query**: Type in the chat input box at the bottom.

5. **Run the text-only CLI (optional)**:

   ```bash
   uv run main.py
   ```
