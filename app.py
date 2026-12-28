from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st
from google.genai.errors import ServerError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai.chat_models import GoogleAPIError

import erp
from assistant import ask_assistant_stream, build_assistant_chain
from rag import get_retriever, load_config
from voice import (
    CLEAR_COMMANDS,
    VoiceInputError,
    WhisperTranscriber,
    decode_wav_bytes,
    normalize_command,
)

STAFF_ROLES = ("Floor Associate", "Store Manager")


@st.cache_resource(show_spinner="Loading catalog retriever and Gemini assistant...")
def load_rag_resources(
    embeddings_model: str, google_model: str, temperature: float | None = None
):
    """Load and cache the Chroma+BM25 retriever and Gemini assistant chain."""
    del embeddings_model
    return get_retriever(), build_assistant_chain(google_model, temperature=temperature)


@st.cache_resource(show_spinner="Loading Whisper base model...")
def get_transcriber() -> WhisperTranscriber:
    """Load and cache a single WhisperTranscriber instance."""
    transcriber = WhisperTranscriber()
    transcriber.load_model()
    return transcriber


@st.cache_resource
def get_erp_simulator(db_path: str, catalog_path: str) -> erp.ERPStreamSimulator:
    """Start and cache one background ERPStreamSimulator daemon per server process."""
    simulator = erp.ERPStreamSimulator(
        db_path=db_path, catalog_path=catalog_path, interval_seconds=3.0
    )
    simulator.start()
    return simulator


def reset_voice_input(level: str | None = None, message: str | None = None) -> None:
    """Reset the voice input widget so a fresh microphone button appears after each turn."""
    if level and message:
        st.session_state.voice_notice = (level, message)
    st.session_state.audio_counter += 1
    st.rerun()


def render_live_records(records: list[dict[str, object]]) -> None:
    """Render hydrated live ERP records and policy excerpts in an expander."""
    if not records:
        return
    with st.expander("Live ERP Records Used"):
        for idx, rec in enumerate(records, start=1):
            if rec.get("record_type") == "policy":
                st.markdown(f"**{idx}. Policy — {rec.get('source', 'Policy')}**")
                st.write(rec.get("content", ""))
                continue

            status = rec.get("status", "UNKNOWN")
            badge = (
                "🔴"
                if status == "OUT OF STOCK"
                else ("🟡" if status == "LOW STOCK" else "🟢")
            )
            nearby = rec.get("nearby_branches") or {}
            nearby_str = (
                ", ".join(f"{branch}: {qty}" for branch, qty in nearby.items())
                or "None"
            )
            st.markdown(
                f"**{idx}. {badge} [ProductID: {rec.get('product_id')}] "
                f"{rec.get('product_name')} — {rec.get('brand')}**"
            )
            st.caption(
                f"Status: {status} | Floor: {rec.get('floor_stock')} | "
                f"Backroom: {rec.get('backroom_stock')} | Bin: {rec.get('aisle_bin')} | "
                f"Live Price: {rec.get('live_price')} | Promo: {rec.get('active_promo')}"
            )
            st.caption(
                f"Nearby Branches: {nearby_str} | Last ERP Sync: {rec.get('updated_at')}"
            )


def render_chat_history() -> None:
    """Display stored conversation turns and their hydrated ERP records."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("records"):
                render_live_records(msg["records"])


def read_copilot_input() -> tuple[str | None, bool]:
    """Render voice and text chat inputs and return (question, via_voice)."""
    if notice := st.session_state.pop("voice_notice", None):
        level, message = notice
        getattr(st, level)(message)

    audio_value = st.audio_input(
        "Voice Query",
        sample_rate=16000,
        key=f"voice_query_{st.session_state.audio_counter}",
    )
    typed_query = st.chat_input("Ask about products, stock, bin locations, or policies...")

    if audio_value is not None:
        wav_bytes = audio_value.getvalue()
        audio_hash = hashlib.sha256(wav_bytes).hexdigest()
        if audio_hash != st.session_state.last_audio_hash:
            st.session_state.last_audio_hash = audio_hash
            transcript = ""
            try:
                waveform = decode_wav_bytes(wav_bytes)
                transcriber = get_transcriber()
                with st.spinner("Transcribing voice query..."):
                    transcript = transcriber.transcribe(waveform)
            except VoiceInputError as exc:
                reset_voice_input("error", f"Voice input error: {exc}")
                return None, False

            if not transcript:
                reset_voice_input("warning", "No speech detected. Please try again.")
                return None, False

            return transcript, True

    if typed_query and typed_query.strip():
        return typed_query.strip(), False
    return None, False


def render_copilot_tab(
    *,
    project_variables: dict,
    store_id: str,
    staff_role: str,
    simulator: erp.ERPStreamSimulator,
    db_path: str,
) -> None:
    """Render Tab 1: AI Store Copilot with multi-turn chat, voice, and live ERP hydration."""
    st.caption(f"Active Store: **{store_id}** | Role: **{staff_role}**")
    render_chat_history()

    question, via_voice = read_copilot_input()
    if not question:
        return

    if normalize_command(question) in CLEAR_COMMANDS:
        st.session_state.messages.clear()
        st.session_state.chat_history.clear()
        if via_voice:
            reset_voice_input()
        st.rerun()
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            retriever, chain = load_rag_resources(
                project_variables["embeddings_model"],
                project_variables["google_model"],
                project_variables.get("temperature"),
            )
            with st.spinner("Retrieving catalog & hydrating live ERP inventory..."):
                records, stream = ask_assistant_stream(
                    question,
                    st.session_state.chat_history,
                    store_id=store_id,
                    staff_role=staff_role,
                    retriever=retriever,
                    chain=chain,
                    simulator=simulator,
                    db_path=db_path,
                )
            answer = st.write_stream(stream)
            answer_text = (
                answer if isinstance(answer, str) else "".join(map(str, answer))
            )
            render_live_records(records)

            if answer_text:
                st.session_state.chat_history.extend(
                    [HumanMessage(content=question), AIMessage(content=answer_text)]
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "records": records,
                    }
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


def render_dashboard_body(
    store_id: str, db_path: str, live_active: bool, refresh_seconds: int
) -> None:
    """Fragment body for Tab 2: Live KPIs, event stream, low-stock alerts, and demo overrides."""
    state_label = (
        f"Live Feed Active — refreshing every {refresh_seconds}s"
        if live_active
        else "Live Feed Paused"
    )
    st.caption(f"Store: **{store_id}** | {state_label}")

    kpis = erp.get_store_kpis(store_id, db_path=db_path)
    prev = st.session_state.prev_kpis.get(store_id)

    def _delta(key: str) -> int | None:
        if prev is None:
            return None
        diff = kpis[key] - prev[key]
        return diff if diff != 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("In Stock", kpis["in_stock_count"], delta=_delta("in_stock_count"))
    c2.metric(
        "Low Stock Alerts",
        kpis["low_stock_count"],
        delta=_delta("low_stock_count"),
        delta_color="inverse",
    )
    c3.metric(
        "Out of Stock",
        kpis["out_of_stock_count"],
        delta=_delta("out_of_stock_count"),
        delta_color="inverse",
    )
    c4.metric(
        "Live Events / Min",
        kpis["events_last_60s"],
        delta=_delta("events_last_60s"),
    )
    st.session_state.prev_kpis[store_id] = kpis

    st.divider()
    st.subheader("Demo ERP Override Control")
    catalog_items = erp.get_store_catalog_items(store_id, db_path=db_path)
    if catalog_items:
        item_map = {str(item["product_id"]): item for item in catalog_items}
        options = list(item_map.keys())
        col_sel, col_b1, col_b2 = st.columns([3, 2, 1.5])
        selected_pid = col_sel.selectbox(
            "Select ProductID",
            options=options,
            format_func=lambda pid: (
                f"{pid} — {item_map[pid]['product_name']} "
                f"(Floor: {item_map[pid]['floor_stock']}, "
                f"Backroom: {item_map[pid]['backroom_stock']})"
            ),
            key=f"demo_pid_{store_id}",
        )
        chosen = item_map[selected_pid]
        if col_b1.button(
            "Set Stock to 0 (Simulate Sell-Out)",
            width="stretch",
            key=f"sellout_{store_id}",
        ):
            erp.manual_update_stock(
                selected_pid,
                store_id,
                floor_stock=0,
                backroom_stock=0,
                note="Demo sell-out override",
                db_path=db_path,
            )
            st.rerun(scope="fragment")
        if col_b2.button(
            "Restock +15",
            width="stretch",
            key=f"restock15_{store_id}",
        ):
            erp.manual_update_stock(
                selected_pid,
                store_id,
                floor_stock=int(chosen["floor_stock"]) + 15,
                backroom_stock=int(chosen["backroom_stock"]),
                note="Demo restock +15",
                db_path=db_path,
            )
            st.rerun(scope="fragment")

    st.divider()
    col_events, col_alerts = st.columns([1.3, 1.0])

    with col_events:
        st.subheader("Live Flowing ERP Event Feed")
        current_only = st.checkbox(
            "Filter feed to selected store only",
            value=False,
            key="event_feed_filter_store",
        )
        events = erp.get_recent_events(
            store_id=store_id if current_only else None,
            limit=30,
            db_path=db_path,
        )
        if events:
            df_events = pd.DataFrame(events)[
                [
                    "timestamp",
                    "store_id",
                    "product_id",
                    "product_name",
                    "event_type",
                    "delta",
                    "floor_after",
                    "backroom_after",
                    "note",
                ]
            ]
            st.dataframe(df_events, width="stretch", hide_index=True)
        else:
            st.info("Waiting for first live ERP events...")

    with col_alerts:
        st.subheader(f"Low-Stock Alert Queue ({store_id})")
        low_items = erp.get_low_stock_items(store_id, limit=25, db_path=db_path)
        if not low_items:
            st.success("All items above low-stock threshold.")
        else:
            for item in low_items[:12]:
                pid = str(item["product_id"])
                total = int(item["total_stock"])
                badge = "🔴 OUT" if total == 0 else f"🟡 {total} left"
                row_c1, row_c2 = st.columns([3, 1.2])
                row_c1.markdown(
                    f"**[{pid}] {item['product_name']}**  \n"
                    f"`{badge}` · Floor: {item['floor_stock']} · "
                    f"Backroom: {item['backroom_stock']} · {item['aisle_bin']}"
                )
                if row_c2.button(
                    "Restock +10",
                    key=f"quick_restock_{store_id}_{pid}",
                    width="stretch",
                ):
                    erp.manual_update_stock(
                        pid,
                        store_id,
                        floor_stock=int(item["floor_stock"]) + 10,
                        backroom_stock=int(item["backroom_stock"]),
                        note="Quick alert queue restock +10",
                        db_path=db_path,
                    )
                    st.rerun(scope="fragment")


def main() -> None:
    """Run the Streamlit Retail Store AI Copilot and Live ERP Dashboard."""
    st.set_page_config(page_title="Retail Store AI Assistant", layout="wide")

    for key, default in (
        ("messages", []),
        ("chat_history", []),
        ("audio_counter", 0),
        ("last_audio_hash", None),
        ("voice_notice", None),
        ("prev_kpis", {}),
    ):
        st.session_state.setdefault(key, default)

    project_variables = load_config()["project_var"]
    db_path = project_variables.get("erp_db_path", erp.DEFAULT_DB_PATH)
    catalog_path = project_variables.get(
        "catalog_path", erp.DEFAULT_CATALOG_PATH
    )
    simulator = get_erp_simulator(db_path, catalog_path)

    with st.sidebar:
        st.header("Store & Live ERP Controls")
        store_id = st.selectbox("Store ID", options=list(erp.STORES), key="store_id")
        staff_role = st.selectbox(
            "Staff Role", options=list(STAFF_ROLES), key="staff_role"
        )
        st.divider()
        live_active = st.toggle(
            "Live Feed Active", value=True, key="live_feed_active"
        )
        refresh_seconds = st.slider(
            "Refresh interval (seconds)",
            min_value=2,
            max_value=10,
            value=3,
            key="refresh_seconds",
        )
        simulator.set_enabled(live_active)
        simulator.set_interval(refresh_seconds)

        st.divider()
        if st.button("Clear Chat History", width="stretch"):
            st.session_state.messages.clear()
            st.session_state.chat_history.clear()
            st.session_state.audio_counter += 1
            st.rerun()

        st.caption(f"LLM: `{project_variables['google_model']}`")
        st.caption(f"Embeddings: `{project_variables['embeddings_model']}`")
        st.caption("Whisper: `base`")

    st.title("Retail Store AI Assistant & Live ERP")

    tab_copilot, tab_dashboard = st.tabs(
        ["AI Store Copilot", "Live ERP Inventory Dashboard"]
    )

    with tab_copilot:
        render_copilot_tab(
            project_variables=project_variables,
            store_id=store_id,
            staff_role=staff_role,
            simulator=simulator,
            db_path=db_path,
        )

    with tab_dashboard:
        run_every = refresh_seconds if live_active else None
        dashboard_fragment = st.fragment(run_every=run_every)(render_dashboard_body)
        dashboard_fragment(store_id, db_path, live_active, refresh_seconds)


if __name__ == "__main__":
    main()
