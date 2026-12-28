from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from rag import load_config

DB_LOCATION = "./Chroma_langchain_db"
PRODUCT_COLLECTION = "Product_Details"
POLICY_COLLECTION = "Store_Policies"
SCHEMA_VERSION = "v2"
POLICY_EXTENSIONS = {".txt", ".md", ".csv"}


def _tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens for BM25 scoring."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _doc_key(doc: Document) -> str:
    """Return a stable identifier for deduplicating documents in RRF."""
    if doc.id:
        return str(doc.id)
    meta_items = tuple(sorted((doc.metadata or {}).items()))
    return f"{doc.page_content}|{meta_items}"


def _doc_bm25_text(doc: Document) -> str:
    """Combine document content and metadata values for lexical search."""
    meta_values = " ".join(
        str(v) for v in (doc.metadata or {}).values() if v not in (None, "")
    )
    return f"{doc.page_content} {meta_values}".strip()


def _collect_policy_files(policies_dir: str | None) -> list[Path]:
    """Return sorted policy corpus files if policies_dir exists."""
    if not policies_dir:
        return []
    root = Path(policies_dir)
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in POLICY_EXTENSIONS
    )


def compute_corpus_fingerprint(
    embeddings_model: str,
    corpus_files: list[Path],
    extra: dict[str, object] | None = None,
) -> str:
    """Hash embedding model name, corpus file contents, and schema version."""
    hasher = hashlib.sha256()
    header = {
        "schema_version": SCHEMA_VERSION,
        "embeddings_model": embeddings_model,
        "extra": extra or {},
    }
    hasher.update(json.dumps(header, sort_keys=True).encode("utf-8"))

    for path in sorted(corpus_files, key=lambda p: p.as_posix()):
        hasher.update(path.as_posix().encode("utf-8"))
        if path.is_file():
            hasher.update(b"\x01")
            hasher.update(path.read_bytes())
        else:
            hasher.update(b"\x00")

    return hasher.hexdigest()


def _load_erp_records(erp_path: str | None) -> tuple[dict[str, dict], list[dict]]:
    """Load optional ERP inventory data keyed by ProductID plus unkeyed rows."""
    if not erp_path:
        return {}, []
    path = Path(erp_path)
    if not path.is_file():
        return {}, []

    try:
        if path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            df = pd.DataFrame(raw if isinstance(raw, list) else [raw])
        else:
            df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, json.JSONDecodeError):
        return {}, []
    df = df.fillna("")

    by_product_id: dict[str, dict] = {}
    standalone: list[dict] = []
    for _, row in df.iterrows():
        record = {str(k): v for k, v in row.items() if v != ""}
        pid = str(record.get("ProductID", "")).strip()
        if pid:
            by_product_id[pid] = record
        elif record:
            standalone.append(record)
    return by_product_id, standalone


def load_product_documents(
    catalog_path: str, erp_path: str | None = None
) -> tuple[list[Document], list[str]]:
    """Read catalog CSV (and optional ERP inventory) into LangChain Documents."""
    df = pd.read_csv(catalog_path).fillna("")
    erp_by_id, erp_extra = _load_erp_records(erp_path)

    documents: list[Document] = []
    doc_ids: list[str] = []

    for i, row in df.iterrows():
        pid = str(row["ProductID"]).strip()
        metadata = {
            "doc_type": "product",
            "Price": row["Price"],
            "Brand": row["ProductBrand"],
            "ProductID": row["ProductID"],
            "Colour": row["PrimaryColor"],
            "Gender": row["Gender"],
        }
        text_parts = [f"{row['ProductName']} {row['Description']}".strip()]

        if pid in erp_by_id:
            erp_fields = {k: v for k, v in erp_by_id[pid].items() if k != "ProductID"}
            metadata.update(erp_fields)
            if erp_fields:
                text_parts.append(
                    " ".join(f"{k}: {v}" for k, v in erp_fields.items())
                )

        doc_id = f"product:{i}"
        documents.append(
            Document(page_content=" | ".join(text_parts), metadata=metadata, id=doc_id)
        )
        doc_ids.append(doc_id)

    for j, record in enumerate(erp_extra):
        doc_id = f"erp:{j}"
        content = " ".join(f"{k}: {v}" for k, v in record.items())
        documents.append(
            Document(
                page_content=content,
                metadata={"doc_type": "product", **record},
                id=doc_id,
            )
        )
        doc_ids.append(doc_id)

    return documents, doc_ids


def _chunk_text(text: str, max_chars: int = 800) -> list[str]:
    """Split text on paragraph boundaries up to max_chars per chunk."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > max_chars:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


def load_policy_documents(
    policies_dir: str | None,
) -> tuple[list[Document], list[str]]:
    """Load optional policy files (.txt, .md, .csv) into LangChain Documents."""
    files = _collect_policy_files(policies_dir)
    if not files:
        return [], []

    root = Path(policies_dir)  # type: ignore[arg-type]
    documents: list[Document] = []
    doc_ids: list[str] = []

    for path in files:
        rel_path = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(path).fillna("")
            except pd.errors.EmptyDataError:
                continue
            for idx, row in df.iterrows():
                content = " | ".join(f"{k}: {v}" for k, v in row.items() if v != "")
                if not content:
                    continue
                doc_id = f"policy:{rel_path}:{idx}"
                documents.append(
                    Document(
                        page_content=content,
                        metadata={"doc_type": "policy", "source": rel_path},
                        id=doc_id,
                    )
                )
                doc_ids.append(doc_id)
        else:
            text = path.read_text(encoding="utf-8")
            for idx, chunk in enumerate(_chunk_text(text)):
                doc_id = f"policy:{rel_path}:{idx}"
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={"doc_type": "policy", "source": rel_path},
                        id=doc_id,
                    )
                )
                doc_ids.append(doc_id)

    return documents, doc_ids


def sync_collection(
    collection_name: str,
    db_location: str,
    embeddings,
    fingerprint: str,
    load_docs_fn,
    expect_docs: bool = True,
) -> tuple[Chroma, list[Document]]:
    """Load a Chroma collection or rebuild it when config/corpus fingerprints differ."""
    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=db_location,
        embedding_function=embeddings,
    )
    stored_fp = (vector_store._collection.metadata or {}).get("fingerprint")
    count = vector_store._collection.count()

    if stored_fp != fingerprint or (expect_docs and count == 0):
        docs, doc_ids = load_docs_fn()
        vector_store.reset_collection()
        if docs:
            vector_store.add_documents(documents=docs, ids=doc_ids)
        vector_store._collection.modify(metadata={"fingerprint": fingerprint})
        return vector_store, docs

    if count == 0:
        return vector_store, []

    stored = vector_store.get(include=["documents", "metadatas"])
    cached_docs = [
        Document(id=doc_id, page_content=content, metadata=meta or {})
        for doc_id, content, meta in zip(
            stored["ids"], stored["documents"], stored["metadatas"]
        )
    ]
    return vector_store, cached_docs


class HybridCollectionIndex:
    """Combines Chroma dense search with BM25 lexical search via Reciprocal Rank Fusion."""

    def __init__(self, vector_store: Chroma, documents: list[Document]) -> None:
        self.vector_store = vector_store
        self.documents = documents
        self.doc_by_id = {_doc_key(doc): doc for doc in documents}
        tokenized = [_tokenize(_doc_bm25_text(doc)) for doc in documents]
        self.bm25 = BM25Okapi(tokenized) if any(tokenized) else None

    def search(self, query: str, k: int) -> list[Document]:
        """Retrieve top-k documents using dense + BM25 RRF ranking."""
        if k <= 0 or not self.documents:
            return []

        candidate_k = min(max(k * 3, 10), len(self.documents))
        dense_docs = self.vector_store.similarity_search(query, k=candidate_k)

        bm25_docs: list[Document] = []
        if self.bm25 is not None:
            tokens = _tokenize(query)
            if tokens:
                scores = self.bm25.get_scores(tokens)
                ranked_idx = sorted(
                    (i for i, score in enumerate(scores) if score > 0),
                    key=lambda i: scores[i],
                    reverse=True,
                )[:candidate_k]
                bm25_docs = [self.documents[i] for i in ranked_idx]

        rrf_scores: dict[str, float] = {}
        for ranked_list in (dense_docs, bm25_docs):
            for rank, doc in enumerate(ranked_list, start=1):
                key = _doc_key(doc)
                self.doc_by_id.setdefault(key, doc)
                rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank)

        top_keys = sorted(rrf_scores, key=lambda key: rrf_scores[key], reverse=True)[:k]
        return [self.doc_by_id[key] for key in top_keys]


class DualHybridRetriever(BaseRetriever):
    """Retriever returning Top-k product records plus Top-k store policy chunks."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    product_index: HybridCollectionIndex
    policy_index: HybridCollectionIndex | None = None
    product_k: int = 4
    policy_k: int = 2

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        del run_manager
        results = self.product_index.search(query, self.product_k)
        if self.policy_index is not None and self.policy_k > 0:
            results.extend(self.policy_index.search(query, self.policy_k))
        return results


def ensure_data_structure(
    catalog_path: str,
    policies_dir: str | None = None,
    erp_path: str | None = None,
) -> None:
    """Ensure expected archive/ and data/ folders (and starter ERP CSV) exist."""
    catalog = Path(catalog_path)
    catalog.parent.mkdir(parents=True, exist_ok=True)

    if policies_dir:
        Path(policies_dir).mkdir(parents=True, exist_ok=True)

    if erp_path:
        erp = Path(erp_path)
        erp.parent.mkdir(parents=True, exist_ok=True)
        if not erp.exists() and erp.suffix.lower() == ".csv":
            erp.write_text("ProductID,Stock,Warehouse\n", encoding="utf-8")

    if not catalog.is_file():
        raise FileNotFoundError(
            f"Product catalog not found at '{catalog_path}'. "
            "Place shop-product-catalog.csv there before starting the assistant."
        )

    if policies_dir and not _collect_policy_files(policies_dir):
        print(
            f"Note: No policy documents (.md, .txt, .csv) found in '{policies_dir}'. "
            "Continuing with product catalog only."
        )


def build_retriever(
    project_variables: dict,
    embeddings=None,
    db_location: str = DB_LOCATION,
) -> DualHybridRetriever:
    """Build fingerprint-checked Chroma + BM25 hybrid retrievers for products and policies."""
    embeddings_model = project_variables["embeddings_model"]
    catalog_path = project_variables.get("catalog_path", "archive/shop-product-catalog.csv")
    erp_path = project_variables.get("erp_path")
    policies_dir = project_variables.get("policies_dir")
    product_k = int(project_variables.get("product_top_k", 4))
    policy_k = int(project_variables.get("policy_top_k", 2))

    ensure_data_structure(catalog_path, policies_dir, erp_path)

    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name=embeddings_model)

    product_files = [Path(catalog_path)]
    if erp_path and Path(erp_path).is_file():
        product_files.append(Path(erp_path))
    product_fp = compute_corpus_fingerprint(
        embeddings_model,
        product_files,
        extra={
            "collection": PRODUCT_COLLECTION,
            "catalog_path": catalog_path,
            "erp_path": erp_path or "",
        },
    )
    product_store, indexed_products = sync_collection(
        PRODUCT_COLLECTION,
        db_location,
        embeddings,
        product_fp,
        lambda: load_product_documents(catalog_path, erp_path),
        expect_docs=True,
    )
    product_index = HybridCollectionIndex(product_store, indexed_products)

    policy_files = _collect_policy_files(policies_dir)
    policy_fp = compute_corpus_fingerprint(
        embeddings_model,
        policy_files,
        extra={"collection": POLICY_COLLECTION, "policies_dir": policies_dir or ""},
    )
    policy_store, indexed_policies = sync_collection(
        POLICY_COLLECTION,
        db_location,
        embeddings,
        policy_fp,
        lambda: load_policy_documents(policies_dir),
        expect_docs=bool(policy_files),
    )
    policy_index = (
        HybridCollectionIndex(policy_store, indexed_policies)
        if indexed_policies
        else None
    )

    return DualHybridRetriever(
        product_index=product_index,
        policy_index=policy_index,
        product_k=product_k,
        policy_k=policy_k,
    )


config = load_config()
project_variables = config["project_var"]
retriever = build_retriever(project_variables)
