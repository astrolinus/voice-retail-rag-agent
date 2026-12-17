# Retail Store AI Assistant (RAG Model)

A Retrieval-Augmented Generation (RAG) CLI assistant designed to help retail store employees quickly answer product-related questions using a product catalog.

## Overview

The assistant combines a local vector database (Chroma) with local Ollama embeddings and Google Gemini via LangChain:

1. **Vector Store & Retrieval (`vector.py`)**:
   - Loads `embeddings_model` from `[project_var]` in `config.toml`.
   - Reads the product catalog from `archive/shop-product-catalog.csv`.
   - Embeds product names and descriptions using Ollama embeddings (`mxbai-embed-large:latest` by default) and stores them in a persistent Chroma database at `./Chroma_langchain_db` (collection: `Product_Details`), along with metadata (`Price`, `Brand`, `ProductID`, `Colour`).
   - On subsequent runs, loads the existing database instead of re-indexing.
   - Exposes a retriever that returns the top 5 matching products (`k=5`) for a query.

2. **Query & Response Loop (`main.py`)**:
   - Loads model settings from `config.toml` (`[project_var]`) and API credentials from `.env` via `load_dotenv()`.
   - Initializes the Google Gemini chat model (`gemini-3.5-flash-lite` by default) using `ChatGoogleGenerativeAI`, pairs it with a prompt template tailored for store employee assistance, and parses the output as plain text with `StrOutputParser`.
   - Runs an interactive terminal loop that takes user queries, fetches relevant product details via `retriever`, and prints the generated answer. Enter `q` to quit.

## Project Structure

Download the Product Catalog dataset by Supratim Nag at:
https://www.kaggle.com/datasets/supratimnag06/shop-product-catalog

- `main.py` — Interactive CLI loop and LangChain prompt/Gemini LLM chain.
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
- **[Ollama](https://ollama.com/)** installed and running locally with the configured embeddings model pulled:

```bash
ollama pull mxbai-embed-large:latest
```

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

   Update `config.toml` if you want to change the Ollama embeddings model or Google Gemini model:

   ```toml
   [project_var]

   embeddings_model = "mxbai-embed-large:latest"
   google_model = "gemini-3.5-flash-lite"
   ```

4. **Run the assistant**:

   ```bash
   uv run main.py
   ```

   Enter your question at the `Enter your query:` prompt, or type `q` to exit.
