# Retail Store AI Assistant (RAG Model)

A Retrieval-Augmented Generation (RAG) CLI assistant designed to help retail store employees quickly answer product-related questions using a product catalog.

## Overview

The assistant combines a local vector database (Chroma) with Hugging Face embeddings and Google Gemini via LangChain:

1. **Vector Store & Retrieval (`vector.py`)**:
   - Loads `embeddings_model` from `[project_var]` in `config.toml`.
   - Reads the product catalog from `archive/shop-product-catalog.csv`.
   - Embeds product names and descriptions using Hugging Face embeddings (`mixedbread-ai/mxbai-embed-large-v1` by default) via `HuggingFaceEmbeddings` and stores them in a persistent Chroma database at `./Chroma_langchain_db` (collection: `Product_Details`), along with metadata (`Price`, `Brand`, `ProductID`, `Colour`, `Gender`).
   - On subsequent runs, loads the existing database instead of re-indexing.
   - Exposes a retriever that returns the top 5 matching products (`k=5`) for a query.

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
- `vector.py` — Product catalog ingestion, Chroma vector store setup, and retriever configuration.
- `config.toml` — Embedding and Google Gemini model configuration (`[project_var]`).
- `.env` — Environment variables storing your Gemini API key (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).
- `pyproject.toml` & `uv.lock` — Project configuration, dependencies, and lockfile managed by `uv`.
- `.python-version` — Pinned Python version (`3.13`).
- `archive/shop-product-catalog.csv` — Source product catalog dataset.
- `Chroma_langchain_db/` — Local persistent Chroma database (created automatically on first run).

## Prerequisites

- **Python 3.13+** (specified in `.python-version` and `pyproject.toml`)
- **[uv](https://docs.astral.sh/uv/)** for environment and dependency management
- **Google Gemini API key** (stored in `.env`)

## Setup & Usage

1. **Install dependencies**:

   ```bash
   uv sync
   ```

2. **Set your Gemini API key**:

   Create a `.env` file in the project root and add your API key:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

3. **(Optional) Configure models**:

   Update `config.toml` if you want to change the Hugging Face embeddings model or Google Gemini model (speech recognition uses Whisper `base`):

   ```toml
   [project_var]

   embeddings_model = "mixedbread-ai/mxbai-embed-large-v1"
   google_model = "gemini-3.5-flash-lite"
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
