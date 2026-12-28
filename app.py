from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import queue
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google.genai.errors import ServerError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai.chat_models import GoogleAPIError
from pydantic import BaseModel, Field

import erp
from assistant import ask_assistant_stream, build_assistant_chain
from rag import get_retriever, load_config
from voice import VoiceInputError, WhisperTranscriber, decode_wav_bytes

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
STAFF_ROLES = ("Floor Associate", "Store Manager")


class StreamSettingsRequest(BaseModel):
    live_active: bool
    interval_seconds: float = Field(ge=2.0, le=10.0)


class OverrideRequest(BaseModel):
    product_id: str
    store_id: str
    floor_stock: int = Field(ge=0)
    backroom_stock: int = Field(ge=0)
    note: str = "Manual ERP override"


class QuickRestockRequest(BaseModel):
    product_id: str
    store_id: str
    add_floor: int = Field(ge=1, le=500)
    note: str = "Quick restock"


class TransferRequest(BaseModel):
    product_id: str
    store_id: str
    qty: int = Field(default=4, ge=1, le=100)


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    history: list[ChatTurn] = Field(default_factory=list)
    store_id: str = "BLR-01"
    staff_role: str = "Floor Associate"


class AppResources:
    """Thread-safe container for cached RAG, Whisper, and ERP runtime resources."""

    def __init__(self) -> None:
        self.project_variables = load_config()["project_var"]
        self.db_path = self.project_variables.get("erp_db_path", erp.DEFAULT_DB_PATH)
        self.catalog_path = self.project_variables.get(
            "catalog_path", erp.DEFAULT_CATALOG_PATH
        )
        self.simulator = erp.ERPStreamSimulator(
            db_path=self.db_path,
            catalog_path=self.catalog_path,
            interval_seconds=3.0,
        )
        self._rag_lock = threading.Lock()
        self._retriever = None
        self._chain = None
        self._whisper_lock = threading.Lock()
        self._transcriber: WhisperTranscriber | None = None

    def get_rag(self):
        with self._rag_lock:
            if self._retriever is None:
                self._retriever = get_retriever()
            if self._chain is None:
                self._chain = build_assistant_chain(
                    self.project_variables["google_model"],
                    temperature=self.project_variables.get("temperature"),
                )
            return self._retriever, self._chain

    def warmup_rag_async(self) -> None:
        def _warm() -> None:
            try:
                self.get_rag()
            except Exception:
                pass

        threading.Thread(target=_warm, name="RAGWarmup", daemon=True).start()

    def get_transcriber(self) -> WhisperTranscriber:
        with self._whisper_lock:
            if self._transcriber is None:
                transcriber = WhisperTranscriber()
                transcriber.load_model()
                self._transcriber = transcriber
            return self._transcriber


resources = AppResources()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    erp.ensure_erp_db(resources.db_path, resources.catalog_path)
    resources.simulator.start()
    resources.warmup_rag_async()
    try:
        yield
    finally:
        resources.simulator.stop()


app = FastAPI(title="Retail Store AI Assistant", lifespan=lifespan)

if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
async def index():
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend assets not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/config")
async def get_config():
    return {
        "stores": list(erp.STORES),
        "roles": list(STAFF_ROLES),
        "stream": {
            "live_active": resources.simulator.is_enabled(),
            "interval_seconds": resources.simulator.get_interval(),
        },
    }


@app.get("/api/erp/snapshot")
async def erp_snapshot(store_id: str = "BLR-01", store_only: bool = False):
    if store_id not in erp.STORES:
        raise HTTPException(status_code=400, detail=f"Unknown store_id '{store_id}'.")
    return {
        "store_id": store_id,
        "kpis": erp.get_store_kpis(store_id, db_path=resources.db_path),
        "events": erp.get_recent_events(
            store_id=store_id if store_only else None,
            limit=30,
            db_path=resources.db_path,
        ),
        "low_stock": erp.get_low_stock_items(
            store_id, limit=25, db_path=resources.db_path
        ),
        "live_active": resources.simulator.is_enabled(),
        "interval_seconds": resources.simulator.get_interval(),
    }


@app.get("/api/erp/catalog")
async def erp_catalog(store_id: str = "BLR-01"):
    if store_id not in erp.STORES:
        raise HTTPException(status_code=400, detail=f"Unknown store_id '{store_id}'.")
    return {
        "store_id": store_id,
        "items": erp.get_cross_branch_catalog(store_id, db_path=resources.db_path),
    }


@app.post("/api/erp/stream-settings")
async def update_stream_settings(payload: StreamSettingsRequest):
    resources.simulator.set_enabled(payload.live_active)
    resources.simulator.set_interval(payload.interval_seconds)
    return {
        "live_active": resources.simulator.is_enabled(),
        "interval_seconds": resources.simulator.get_interval(),
    }


@app.post("/api/erp/override")
async def manual_override(payload: OverrideRequest):
    if payload.store_id not in erp.STORES:
        raise HTTPException(status_code=400, detail="Invalid store_id.")
    try:
        record = erp.manual_update_stock(
            payload.product_id,
            payload.store_id,
            payload.floor_stock,
            payload.backroom_stock,
            note=payload.note,
            db_path=resources.db_path,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"record": record}


@app.post("/api/erp/restock-quick")
async def quick_restock(payload: QuickRestockRequest):
    if payload.store_id not in erp.STORES:
        raise HTTPException(status_code=400, detail="Invalid store_id.")
    current = erp.get_live_inventory(
        [payload.product_id], payload.store_id, db_path=resources.db_path
    ).get(payload.product_id.strip())
    if current is None:
        raise HTTPException(status_code=404, detail="Product not found.")
    record = erp.manual_update_stock(
        payload.product_id,
        payload.store_id,
        floor_stock=int(current["floor_stock"]) + payload.add_floor,
        backroom_stock=int(current["backroom_stock"]),
        note=payload.note,
        db_path=resources.db_path,
    )
    return {"record": record}


@app.post("/api/erp/transfer")
async def transfer_stock(payload: TransferRequest):
    if payload.store_id not in erp.STORES:
        raise HTTPException(status_code=400, detail="Invalid store_id.")
    try:
        record = erp.transfer_from_nearby(
            payload.product_id,
            payload.store_id,
            qty=payload.qty,
            db_path=resources.db_path,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"record": record}


@app.post("/api/voice/transcribe")
async def transcribe_voice(request: Request):
    wav_bytes = await request.body()
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="Empty audio payload.")

    def _run() -> str:
        waveform = decode_wav_bytes(wav_bytes)
        transcriber = resources.get_transcriber()
        return transcriber.transcribe(waveform)

    try:
        transcript = await asyncio.to_thread(_run)
    except VoiceInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"transcript": transcript}


def _sse_event(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat/stream")
async def chat_stream(payload: ChatRequest):
    if payload.store_id not in erp.STORES:
        raise HTTPException(status_code=400, detail="Invalid store_id.")
    if payload.staff_role not in STAFF_ROLES:
        raise HTTPException(status_code=400, detail="Invalid staff_role.")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    lc_history = [
        HumanMessage(content=t.content)
        if t.role == "user"
        else AIMessage(content=t.content)
        for t in payload.history[-10:]
    ]

    out_queue: queue.Queue[tuple[str, object] | None] = queue.Queue()

    def _worker() -> None:
        try:
            retriever, chain = resources.get_rag()
            records, stream = ask_assistant_stream(
                question,
                lc_history,
                store_id=payload.store_id,
                staff_role=payload.staff_role,
                retriever=retriever,
                chain=chain,
                simulator=resources.simulator,
                db_path=resources.db_path,
            )
            out_queue.put(("records", records))
            for chunk in stream:
                if chunk:
                    out_queue.put(("token", {"delta": str(chunk)}))
            out_queue.put(("done", {}))
        except (GoogleAPIError, ServerError) as exc:
            out_queue.put(
                (
                    "error",
                    {
                        "message": f"Gemini server error ({exc.code}): Service temporarily unavailable. Please try again."
                    },
                )
            )
        except Exception as exc:
            out_queue.put(("error", {"message": f"Something went wrong: {exc}"}))
        finally:
            out_queue.put(None)

    threading.Thread(target=_worker, name="ChatStreamWorker", daemon=True).start()

    async def event_generator():
        while True:
            item = await asyncio.to_thread(out_queue.get)
            if item is None:
                break
            event_name, data = item
            yield _sse_event(event_name, data)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="localhost", port=8501, reload=False)
