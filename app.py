from __future__ import annotations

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
def load_rag_resources(
    embeddings_model: str, google_model: str, temperature: float | None = None
):
    """Load and cache the Chroma retriever and Gemini RAG chain."""
    del embeddings_model
    return get_retriever(), build_rag_chain(google_model, temperature=temperature)


@st.cache_resource(show_spinner="Loading Whisper base model...")
def get_whisper_model():
    """Load and cache the Whisper base model."""
    return load_whisper_model()


def clear_chat() -> None:
    """Clear stored UI messages, LangChain history, and reset audio input."""
    st.session_state.messages.clear()
    st.session_state.chat_history.clear()
    st.session_state.audio_counter += 1
    st.rerun()


def reset_voice_input(level: str | None = None, message: str | None = None) -> None:
    """Reset st.audio_input to a fresh microphone state on the next rerun."""
    if level and message:
        st.session_state.voice_notice = (level, message)
    st.session_state.audio_counter += 1
    st.rerun()


def render_sources(documents: list) -> None:
    """Show retrieved product and policy documents in an expander."""
    if not documents:
        return
    with st.expander(f"Matched sources ({len(documents)})"):
        for idx, doc in enumerate(documents, start=1):
            meta = getattr(doc, "metadata", {}) or {}
            if meta.get("doc_type") == "policy":
                header = f"Policy — {meta.get('source', idx)}"
                details = ""
            else:
                header = " — ".join(
                    str(v) for v in (meta.get("Brand"), meta.get("ProductID")) if v
                ) or f"Product {idx}"
                details = " | ".join(
                    f"{k}: {meta[k]}"
                    for k in ("Price", "Colour", "Gender", "Stock", "Warehouse")
                    if meta.get(k) not in (None, "")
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


def read_user_input() -> tuple[str | None, bool]:
    """Render pinned voice/text inputs and return (question, via_voice)."""
    with st.bottom:
        if notice := st.session_state.pop("voice_notice", None):
            level, message = notice
            getattr(st, level)(message)

        audio_value = st.audio_input(
            "Speak a query or say 'clear'",
            sample_rate=16000,
            key=f"voice_audio_input_{st.session_state.audio_counter}",
        )
        typed_query = st.chat_input("Ask a question about store products...")

        if audio_value is not None:
            transcript = ""
            try:
                model = get_whisper_model()
                with st.spinner("Transcribing..."):
                    transcript = transcribe_wav_bytes(model, audio_value.getvalue())
            except VoiceInputError as exc:
                reset_voice_input("error", f"Voice input error: {exc}")
                return None, False

            if not transcript:
                reset_voice_input(
                    "warning", "No speech detected. Please try again."
                )
                return None, False

            return transcript, True

    if typed_query and typed_query.strip():
        return typed_query.strip(), False
    return None, False


def main() -> None:
    """Run the Streamlit RAG assistant."""
    st.set_page_config(page_title="Retail Store AI Assistant", layout="centered")
    for key, default in (
        ("messages", []),
        ("chat_history", []),
        ("audio_counter", 0),
        ("voice_notice", None),
    ):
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

    question, via_voice = read_user_input()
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
                project_variables.get("temperature"),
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
            msg = f"Gemini server error ({exc.code}): Service temporarily unavailable. Please try again."
            if via_voice:
                reset_voice_input("error", msg)
                return
            st.error(msg)
        except Exception as exc:
            msg = f"Something went wrong: {exc}"
            if via_voice:
                reset_voice_input("error", msg)
                return
            st.error(msg)
        else:
            if via_voice:
                reset_voice_input()


if __name__ == "__main__":
    main()
