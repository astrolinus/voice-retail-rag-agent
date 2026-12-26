from __future__ import annotations

import hashlib

import streamlit as st
from google.genai.errors import ServerError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai.chat_models import GoogleAPIError

from rag import build_rag_chain, get_retriever, load_config
from voice import (
    CLEAR_COMMANDS,
    VoiceInputError,
    load_whisper_model,
    normalize_command,
    transcribe_wav_bytes,
)


@st.cache_resource(show_spinner="Loading catalog retriever and Gemini model...")
def load_rag_resources(embeddings_model: str, google_model: str):
    """Load and cache the Chroma retriever and Gemini RAG chain."""
    del embeddings_model
    return get_retriever(), build_rag_chain(google_model)


@st.cache_resource(show_spinner="Loading Whisper base model...")
def get_whisper_model():
    """Load and cache the Whisper base model."""
    return load_whisper_model()


def clear_chat() -> None:
    """Clear stored UI messages and LangChain history."""
    st.session_state.messages.clear()
    st.session_state.chat_history.clear()
    st.rerun()


def render_sources(documents: list) -> None:
    """Show retrieved catalog documents in an expander."""
    if not documents:
        return
    with st.expander(f"Matched catalog products ({len(documents)})"):
        for idx, doc in enumerate(documents, start=1):
            meta = getattr(doc, "metadata", {}) or {}
            header = " — ".join(
                str(v) for v in (meta.get("Brand"), meta.get("ProductID")) if v
            ) or f"Product {idx}"
            details = " | ".join(
                f"{k}: {meta[k]}" for k in ("Price", "Colour", "Gender") if meta.get(k) not in (None, "")
            )
            st.markdown(f"**{idx}. {header}**")
            if details:
                st.caption(details)
            st.write(getattr(doc, "page_content", ""))


def render_message(msg: dict) -> None:
    """Render a single chat message turn."""
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources") or [])


def read_user_input() -> str | None:
    """Read a new voice recording (via st.audio_input) or typed chat query."""
    audio_value = st.audio_input(
        "Speak a query or say 'clear'",
        sample_rate=16000,
        key="voice_audio_input",
    )
    typed_query = st.chat_input("Ask a question about store products...")

    if audio_value is not None:
        audio_bytes = audio_value.getvalue()
        audio_id = str(
            getattr(audio_value, "file_id", "")
            or hashlib.sha256(audio_bytes).hexdigest()
        )
        if audio_id != st.session_state.last_audio_id:
            st.session_state.last_audio_id = audio_id
            try:
                model = get_whisper_model()
                with st.spinner("Transcribing..."):
                    transcript = transcribe_wav_bytes(model, audio_bytes)
            except VoiceInputError as exc:
                st.error(f"Voice input error: {exc}")
            else:
                if transcript:
                    return transcript
                st.warning("No speech detected. Please try again.")

    if typed_query and typed_query.strip():
        return typed_query.strip()
    return None


def main() -> None:
    """Run the Streamlit RAG assistant."""
    st.set_page_config(page_title="Retail Store AI Assistant", layout="centered")
    for key, default in (("messages", []), ("chat_history", []), ("last_audio_id", None)):
        st.session_state.setdefault(key, default)

    project_variables = load_config()["project_var"]

    with st.sidebar:
        st.header("Settings")
        st.caption(f"LLM: `{project_variables['google_model']}`")
        st.caption(f"Embeddings: `{project_variables['embeddings_model']}`")
        st.caption("Whisper: `base`")
        if st.button("Clear chat", use_container_width=True):
            clear_chat()

    st.title("Retail Store AI Assistant")
    for message in st.session_state.messages:
        render_message(message)

    question = read_user_input()
    if not question:
        return

    if normalize_command(question) in CLEAR_COMMANDS:
        clear_chat()

    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.chat_message("assistant"):
        try:
            retriever, chain = load_rag_resources(
                project_variables["embeddings_model"],
                project_variables["google_model"],
            )
            with st.spinner("Searching catalog..."):
                documents = retriever.invoke(question)
            answer = st.write_stream(
                chain.stream(
                    {
                        "product_info": documents,
                        "chat_history": st.session_state.chat_history[-10:],
                        "question": question,
                    }
                )
            )
            answer_text = answer if isinstance(answer, str) else "".join(map(str, answer))
            render_sources(documents)

            if answer_text:
                st.session_state.chat_history.extend(
                    [HumanMessage(content=question), AIMessage(content=answer_text)]
                )
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer_text, "sources": documents}
                )
        except (GoogleAPIError, ServerError) as exc:
            st.error(
                f"Gemini server error ({exc.code}): Service temporarily unavailable. Please try again."
            )
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")


if __name__ == "__main__":
    main()
