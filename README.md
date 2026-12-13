# Retail Store AI Assistant (RAG Model)

A local Retrieval-Augmented Generation (RAG) CLI assistant designed to help retail store employees quickly answer product-related questions using a product catalog.

## Overview

The assistant combines a local vector database (Chroma) with local Ollama models via LangChain:

1. **Vector Store & Retrieval (`vector.py`)**:
   - Reads the product catalog from `archive/shop-product-catalog.csv`.
   - Embeds product names and descriptions using Ollama embeddings (`mxbai-embed-large:latest` by default) and stores them in a persistent Chroma database at `./Chroma_langchain_db` (collection: `Product_Details`), along with metadata (`Price`, `Brand`, `ProductID`, `Colour`).
   - On subsequent runs, loads the existing database instead of re-indexing.
   - Exposes a retriever that returns the top 5 matching products (`k=5`) for a query.

2. **Query & Response Loop (`main.py`)**:
   - Loads model settings from `config.toml`.
   - Initializes the local Ollama chat model (`llama3.2:latest` by default) and pairs it with a prompt template tailored for store employee assistance.
   - Runs an interactive terminal loop that takes user queries, fetches relevant product details via `retriever`, and prints the generated answer. Enter `q` to quit.

## Project Structure

Download the Product Catalog dataset by Supratim Nag at:
https://www.kaggle.com/datasets/supratimnag06/shop-product-catalog

- `main.py` — Interactive CLI loop and LangChain prompt/LLM chain.
- `vector.py` — Product catalog ingestion, Chroma vector store setup, and retriever configuration.
- `config.toml` — Ollama chat and embedding model configuration.
- `requirements.txt` — Python package dependencies.
- `archive/shop-product-catalog.csv` — Source product catalog dataset.
- `Chroma_langchain_db/` — Local persistent Chroma database (created automatically on first run).

## Prerequisites

- **Python 3.11+** (uses the built-in `tomllib` module)
- **[Ollama](https://ollama.com/)** installed and running locally with the configured models pulled:

```bash
ollama pull llama3.2:latest
ollama pull mxbai-embed-large:latest
```

## Setup & Usage

1. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Configure models**:

   Update `config.toml` if you want to use different Ollama models:

   ```toml
   [ollama]
   chat_model = "llama3.2:latest"
   embeddings_model = "mxbai-embed-large:latest"
   ```

3. **Run the assistant**:

   ```bash
   python main.py
   ```

   Enter your question at the `Enter your query:` prompt, or type `q` to exit.
