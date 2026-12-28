from __future__ import annotations

import re

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

import erp
from rag import load_config

SYSTEM_PROMPT = (
    "You are an AI retail store copilot assisting a {staff_role} at branch store {store_id}.\n\n"
    "Strictly follow these operational grounding rules:\n"
    "1. Answer ONLY from the retrieved catalog records, store policy excerpts, and live ERP inventory below. "
    "Never invent stock counts, bin locations, promotions, or prices.\n"
    "2. Whenever referencing a product, ALWAYS cite [ProductID: <id>] and its exact Location (Aisle / Bay / Bin).\n"
    "3. Explicitly highlight a **LOW STOCK** warning whenever an item's total stock is at or below its low-stock threshold.\n"
    "4. Whenever an item is **OUT OF STOCK** at {store_id}, immediately report stock availability at nearby branches "
    "(e.g., BLR-01 / BLR-02 / BLR-03) AND suggest 1-2 in-stock substitutes from the other retrieved product candidates.\n"
    "5. Tailor recommendations to the staff role: give Floor Associates quick customer-facing answers (location, price, promos, alternatives), "
    "and give Store Managers operational details (floor vs. backroom split, transfer/restock actions) as well.\n\n"
    "Live Retrieved Context:\n{erp_context}"
)


def build_assistant_chain(google_model: str, temperature: float | None = None):
    """Build the grounded LangChain + Gemini chat chain."""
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


def extract_product_ids(question: str) -> list[str]:
    """Extract candidate numeric ProductIDs mentioned directly in the query."""
    seen: list[str] = []
    for match in re.findall(r"\b\d{3,}\b", question):
        if match not in seen:
            seen.append(match)
    return seen


def _merge_exact_products(
    exact_docs: list[Document], retrieved_docs: list[Document]
) -> tuple[list[Document], list[Document]]:
    """Prepend exact ProductID matches without duplicates and separate policies."""
    product_docs: list[Document] = []
    policy_docs: list[Document] = []
    seen_pids: set[str] = set()

    for doc in exact_docs:
        pid = str((doc.metadata or {}).get("ProductID", "")).strip()
        if pid and pid not in seen_pids:
            seen_pids.add(pid)
            product_docs.append(doc)

    for doc in retrieved_docs:
        meta = doc.metadata or {}
        if meta.get("doc_type") == "policy":
            policy_docs.append(doc)
            continue
        pid = str(meta.get("ProductID", "")).strip()
        if pid and pid in seen_pids:
            continue
        if pid:
            seen_pids.add(pid)
        product_docs.append(doc)

    return product_docs, policy_docs


def hydrate_documents(
    product_docs: list[Document],
    policy_docs: list[Document],
    store_id: str,
    db_path: str = erp.DEFAULT_DB_PATH,
) -> tuple[list[dict[str, object]], str]:
    """Hydrate retrieved products with live SQLite ERP data and format prompt context."""
    product_ids = [
        str((doc.metadata or {}).get("ProductID", "")).strip()
        for doc in product_docs
        if (doc.metadata or {}).get("ProductID") not in (None, "")
    ]
    live_map = erp.get_live_inventory(product_ids, store_id, db_path=db_path)

    hydrated_records: list[dict[str, object]] = []
    context_blocks: list[str] = []

    for doc in product_docs:
        meta = doc.metadata or {}
        pid = str(meta.get("ProductID", "")).strip()
        live = live_map.get(pid)

        if live:
            nearby_str = ", ".join(
                f"{branch}: {qty}" for branch, qty in live["nearby_branches"].items()
            )
            record: dict[str, object] = {
                "record_type": "product",
                "product_id": pid,
                "product_name": live["product_name"],
                "brand": live["brand"],
                "colour": meta.get("Colour", live["category_color"]),
                "gender": meta.get("Gender", ""),
                "description": doc.page_content,
                "store_id": store_id,
                "live_price": live["live_price"],
                "active_promo": live["active_promo"] or "None",
                "aisle_bin": live["aisle_bin"],
                "floor_stock": live["floor_stock"],
                "backroom_stock": live["backroom_stock"],
                "total_stock": live["total_stock"],
                "low_stock_threshold": live["low_stock_threshold"],
                "status": live["status"],
                "low_stock": live["low_stock"],
                "out_of_stock": live["out_of_stock"],
                "nearby_branches": live["nearby_branches"],
                "updated_at": live["updated_at"],
            }
            block = (
                f"[ProductID: {pid}]\n"
                f"ProductName: {record['product_name']}\n"
                f"Brand: {record['brand']} | Colour: {record['colour']} | Gender: {record['gender']}\n"
                f"Description: {record['description']}\n"
                f"Live Price: {record['live_price']}\n"
                f"Active Promo: {record['active_promo']}\n"
                f"Location (Aisle/Bay/Bin): {record['aisle_bin']}\n"
                f"Current Store Stock ({store_id}): Floor {record['floor_stock']} + Backroom {record['backroom_stock']} = {record['total_stock']} units (Threshold: {record['low_stock_threshold']}) | Status: {record['status']}\n"
                f"Nearby Branch Stock: {nearby_str or 'None'}\n"
                f"Last ERP Sync Timestamp: {record['updated_at']}"
            )
        else:
            record = {
                "record_type": "product",
                "product_id": pid,
                "product_name": meta.get("ProductName", ""),
                "brand": meta.get("Brand", ""),
                "colour": meta.get("Colour", ""),
                "gender": meta.get("Gender", ""),
                "description": doc.page_content,
                "store_id": store_id,
                "live_price": meta.get("Price", ""),
                "active_promo": "Unknown",
                "aisle_bin": "Unknown",
                "floor_stock": 0,
                "backroom_stock": 0,
                "total_stock": 0,
                "low_stock_threshold": erp.LOW_STOCK_THRESHOLD,
                "status": "ERP RECORD MISSING",
                "low_stock": False,
                "out_of_stock": True,
                "nearby_branches": {},
                "updated_at": "",
            }
            block = (
                f"[ProductID: {pid}]\n"
                f"ProductName: {record['product_name']}\n"
                f"Brand: {record['brand']}\n"
                f"Description: {record['description']}\n"
                f"Current Store Stock ({store_id}): Status: ERP RECORD MISSING"
            )

        hydrated_records.append(record)
        context_blocks.append(block)

    for doc in policy_docs:
        meta = doc.metadata or {}
        source = str(meta.get("source", "store_policy"))
        hydrated_records.append(
            {
                "record_type": "policy",
                "source": source,
                "content": doc.page_content,
            }
        )
        context_blocks.append(f"[Store Policy: {source}]\n{doc.page_content}")

    return hydrated_records, "\n\n---\n\n".join(context_blocks)


def _lookup_exact_products(mentioned_ids: list[str], active_retriever) -> list[Document]:
    """Return exact catalog Documents matching mentioned_ids from active_retriever."""
    if not mentioned_ids or not hasattr(active_retriever, "product_index"):
        return []
    by_id = {
        str((doc.metadata or {}).get("ProductID", "")).strip(): doc
        for doc in active_retriever.product_index.documents
    }
    return [by_id[k] for k in (str(p).strip() for p in mentioned_ids) if k in by_id]


def ask_assistant_stream(
    question: str,
    chat_history: list,
    store_id: str = "BLR-01",
    staff_role: str = "Floor Associate",
    *,
    retriever=None,
    chain=None,
    simulator=None,
    db_path: str | None = None,
):
    """Retrieve catalog/policies, hydrate live ERP stock, and return (records, stream)."""
    if retriever is None:
        import vector

        active_retriever = vector.retriever
    else:
        active_retriever = retriever

    project_variables = load_config()["project_var"]
    active_chain = chain or build_assistant_chain(
        project_variables["google_model"],
        temperature=project_variables.get("temperature"),
    )
    active_db_path = db_path or project_variables.get("erp_db_path", erp.DEFAULT_DB_PATH)

    mentioned_ids = extract_product_ids(question)
    exact_docs = _lookup_exact_products(mentioned_ids, active_retriever)
    retrieved_docs = active_retriever.invoke(question)
    product_docs, policy_docs = _merge_exact_products(exact_docs, retrieved_docs)

    if simulator is not None and product_docs:
        queried_ids = [
            str((d.metadata or {}).get("ProductID", "")).strip()
            for d in product_docs
            if (d.metadata or {}).get("ProductID") not in (None, "")
        ]
        simulator.prioritize_products(queried_ids)

    hydrated_records, erp_context = hydrate_documents(
        product_docs, policy_docs, store_id, db_path=active_db_path
    )

    stream = active_chain.stream(
        {
            "store_id": store_id,
            "staff_role": staff_role,
            "erp_context": erp_context,
            "chat_history": chat_history[-10:],
            "question": question,
        }
    )
    return hydrated_records, stream
