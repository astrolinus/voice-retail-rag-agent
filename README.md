# Retail Store AI Assistant & Live ERP Copilot (RAG Model)

A local-first Retrieval-Augmented Generation (RAG) store copilot and live ERP inventory dashboard combining ChromaDB + `rank-bm25` hybrid search, real-time SQLite WAL inventory streaming, OpenAI Whisper (`base`) voice input, and Google Gemini via LangChain.

## Architecture Overview

1. **Static Catalog & Policy Vector Store (`vector.py`)**:
   - Loads `embeddings_model`, `catalog_path`, `policies_dir`, `product_top_k`, and `policy_top_k` from `[project_var]` in `config.toml`.
   - Embeds catalog items (`archive/shop-product-catalog.csv`) into `./Chroma_langchain_db` (`Product_Details` collection with `ProductID`, `ProductName`, `Price`, `Brand`, `Colour`, `Gender` metadata—no live stock counts are stored in ChromaDB) and optional policy docs (`data/policies/*.md`, `.txt`, `.csv`) into `Store_Policies`.
   - Uses SHA-256 collection fingerprinting so changing `embeddings_model` or corpus files automatically resets and re-indexes stale vectors.
   - Exposes `DualHybridRetriever` (Chroma dense + `rank-bm25` RRF fusion for **Top-4 products** + **Top-2 policies**) and exact `ProductID` lookup (`get_products_by_ids`).

2. **Live SQLite ERP Database & Stream Simulator (`erp.py`)**:
   - Uses built-in `sqlite3` in `WAL` mode (`erp_inventory.db`) with `inventory` (`(product_id, store_id)` across `BLR-01`, `BLR-02`, `BLR-03`) and append-only `erp_events` (`POS_SALE`, `BACKROOM_RESTOCK`, `BRANCH_TRANSFER`, `PROMO_UPDATE`, `MANUAL_OVERRIDE`).
   - Deterministically seeds all catalog SKUs on first run (~12% out-of-stock in `BLR-01` with stock in `BLR-02`/`BLR-03`, ~12% low-stock `1–5` units).
   - Runs a single daemon `ERPStreamSimulator` worker generating live retail events every `2–10` seconds (prioritizing recently queried `ProductID`s while honoring a 60s cooldown on manual demo overrides).

3. **Live ERP RAG Hydration (`assistant.py`, `main.py`)**:
   - `ask_assistant_stream(question, chat_history, store_id, staff_role)` matches any explicit numeric `ProductID`, retrieves Top-4 products + Top-2 policies, hydrates live branch stock, aisle/bay/bin location, promo, and nearby branch availability via `erp.get_live_inventory()`, and grounds Gemini (`gemini-3.5-flash-lite`, `temperature = 0.2`) to cite `[ProductID]`, bins, low-stock warnings, and in-stock substitutes.
   - `main.py` provides a text-only CLI fallback powered by `assistant.py`.

4. **Voice Input (`voice.py`) & Two-Tab Streamlit App (`app.py`, `launcher/`)**:
   - `WhisperTranscriber.transcribe(audio)` transcribes 16 kHz mono `float32` waveforms in memory using OpenAI Whisper `base` (FP32 on CPU/MPS, FP16 on CUDA; no `ffmpeg` required).
   - `app.py` provides **Tab 1 — AI Store Copilot** (streaming chat + `st.audio_input("Voice Query", sample_rate=16000)` + **Live ERP Records Used** expander) and **Tab 2 — Live ERP Inventory Dashboard** (`@st.fragment(run_every=...)` live KPIs, live event feed, low-stock quick restock, and demo sell-out/restock override controls).

## Project Structure

Download the Product Catalog dataset by Supratim Nag at:
https://www.kaggle.com/datasets/supratimnag06/shop-product-catalog

- `app.py` — Streamlit Copilot & Live ERP Dashboard (`uv run streamlit run app.py`).
- `erp.py` — SQLite WAL inventory schema, deterministic seeder, and `ERPStreamSimulator`.
- `assistant.py` — Exact `ProductID` lookup, live ERP hydration, and grounded Gemini chain.
- `vector.py` — Static catalog/policy Chroma + `rank-bm25` hybrid retriever and fingerprint validation.
- `voice.py` — In-memory WAV decoding, `WhisperTranscriber`, and voice command normalization.
- `rag.py` — Shared `config.toml` loader and base chain helpers.
- `main.py` — Text-only CLI fallback.
- `launcher/` — Windows setup, desktop shortcut installer, icon, and launcher (`create_desktop_shortcut.ps1`, `launch_app.bat`, `launcher.py`, `app_icon.ico`).
- `config.toml` — Central configuration (`[project_var]`).
- `.env` — Gemini API key (`GOOGLE_API_KEY` or `GEMINI_API_KEY`, gitignored).
- `archive/` & `data/policies/` — Store catalog (`shop-product-catalog.csv`) and policy markdown documents (directory structure tracked via `.gitkeep`; data files, `erp_inventory.db*`, and `Chroma_langchain_db/` gitignored).

## Setup & Usage

1. **Install `uv`, sync dependencies, and create the Desktop shortcut (Windows)**:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\launcher\create_desktop_shortcut.ps1
   ```

   *(Or run `uv sync` manually to install dependencies into `.venv`.)*

2. **Set your Gemini API key**:

   Create `.env` in the project root:

   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```

3. **Verify store data files**:

   Ensure `archive/shop-product-catalog.csv` is present, and place store policy `.md`/`.txt`/`.csv` files in `data/policies/`. `erp_inventory.db` is created and seeded automatically on first launch.

4. **Launch the Live Dashboard & Copilot**:

   - Double-tap **Retail Store AI Assistant** on your Desktop, or run:

     ```bash
     uv run streamlit run app.py
     ```

   - Use the **Sidebar** to switch Store ID (`BLR-01`, `BLR-02`, `BLR-03`), Staff Role (`Floor Associate`, `Store Manager`), Live Feed toggle/interval (`2–10s`), or clear chat history.
   - Use **Tab 1 (AI Store Copilot)** for typed or voice queries, and **Tab 2 (Live ERP Inventory Dashboard)** to watch live ERP events, restock low-stock alerts, or simulate a sell-out override and verify Tab 1 immediately reflects `0` stock with nearby branch stock and substitutes.

5. **Run the text-only CLI fallback (optional)**:

   ```bash
   uv run main.py
   ```
