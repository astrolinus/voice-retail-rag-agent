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
   - Captures mono microphone audio at 16 kHz via `sounddevice` (with automatic fallback resampling if the microphone uses another sample rate).
   - Loads the configured OpenAI Whisper model (`whisper_model = "base"` by default) lazily on first voice use and transcribes in-memory waveforms without requiring `ffmpeg`.
   - Parses spoken or typed control commands (`quit`/`exit`, `clear history`, `help`) separately from natural-language product queries.

3. **Query & Response Loop (`main.py`)**:
   - Loads model settings from `config.toml` (`[project_var]`) and API credentials from `.env` via `load_dotenv()`.
   - Initializes the Google Gemini chat model (`gemini-3.5-flash-lite` by default) using `ChatGoogleGenerativeAI`, pairs it with a prompt template tailored for store employee assistance, and parses the output as plain text with `StrOutputParser`.
   - Runs a hybrid interactive terminal loop: type a text query directly, or press `Enter` (or type `/voice`) to record a voice command and press `Enter` again to stop and transcribe. Enter `q` (or say `quit`/`exit`) to quit.

## Project Structure

Download the Product Catalog dataset by Supratim Nag at:
https://www.kaggle.com/datasets/supratimnag06/shop-product-catalog

- `main.py` — Hybrid text/voice CLI loop and LangChain prompt/Gemini LLM chain.
- `voice.py` — Microphone recording (`sounddevice`), OpenAI Whisper transcription, and voice command parsing.
- `vector.py` — Product catalog ingestion, Chroma vector store setup, and retriever configuration.
- `config.toml` — Embedding, Google Gemini, and Whisper model configuration (`[project_var]`).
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

   Update `config.toml` if you want to change the Hugging Face embeddings model, Google Gemini model, or OpenAI Whisper model (and optional `whisper_language`):

   ```toml
   [project_var]

   embeddings_model = "mixedbread-ai/mxbai-embed-large-v1"
   google_model = "gemini-3.5-flash-lite"
   whisper_model = "base"
   # whisper_language = "en"  # Optional: omit for automatic language detection
   ```

4. **Run the assistant**:

   ```bash
   uv run main.py
   ```

   - **Text query**: Type your question and press `Enter`.
   - **Voice command**: Press `Enter` on an empty prompt (or type `/voice`), speak your query or command, then press `Enter` to stop recording and transcribe with Whisper.
   - **Commands**: Say or type `clear` / `clear history` to reset conversation context, `help` to list commands, or `quit` / `exit` (or type `q`) to exit.
