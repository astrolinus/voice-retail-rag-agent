from __future__ import annotations

import tomllib

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

SYSTEM_PROMPT = (
    "You are a retail store AI assistant that resolves the queries for the employees "
    "working in the store.\n\n"
    "Here are the relevant product, inventory, and policy details for the query: {product_info}"
)


def load_config(config_path: str = "config.toml") -> dict:
    """Load settings from config.toml."""
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def build_rag_chain(google_model: str, temperature: float | None = None):
    """Initialize Gemini and build the LangChain RAG chain."""
    load_dotenv()
    model_kwargs: dict[str, object] = {"model": google_model}
    if temperature is not None:
        model_kwargs["temperature"] = temperature
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )
    return prompt | ChatGoogleGenerativeAI(**model_kwargs) | StrOutputParser()


def get_retriever():
    """Return the Chroma catalog retriever."""
    from vector import retriever

    return retriever
