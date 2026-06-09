"""Query Playground page – interactive knowledge-base search.

Lets users type a query and see retrieved chunks with scores,
sources, and pipeline-stage breakdown.  Dense retrieval failures
are handled gracefully with a BM25-only fallback.

Layout:
1. Query input + collection + top_k + Search button
2. Pipeline stage summary (dense hits / sparse hits / fused / rerank)
3. Results list with scores, sources, chunk IDs, expandable text
4. Timing and trace info
"""

from __future__ import annotations

import logging
import time
from typing import Any

import streamlit as st

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _list_collections() -> list[str]:
    """Return available ChromaDB collection names, or ['default'] on failure."""
    try:
        from src.core.settings import load_settings, resolve_path

        settings = load_settings()
        persist_dir = str(resolve_path(settings.vector_store.persist_directory))
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        names = [c.name if hasattr(c, "name") else str(c) for c in client.list_collections()]
        return names if names else ["default"]
    except Exception:
        return ["default"]


def _run_search(
    query: str,
    collection: str,
    top_k: int,
) -> dict[str, Any]:
    """Execute hybrid search with graceful Dense→Sparse fallback.

    Returns a dict with keys:
        results, dense_hits, sparse_hits, fused_hits, rerank_hits,
        elapsed_ms, error (if any), fallback_note (if any).
    """
    from src.core.settings import load_settings, resolve_path

    settings = load_settings()
    t0 = time.perf_counter()
    result: dict[str, Any] = {
        "results": [],
        "dense_hits": 0,
        "sparse_hits": 0,
        "fused_hits": 0,
        "rerank_hits": 0,
        "elapsed_ms": 0,
        "error": None,
        "fallback_note": None,
    }

    # ── Build sparse retriever (BM25, always available) ──────────
    try:
        from src.core.query_engine.sparse_retriever import (
            create_sparse_retriever,
        )
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        vector_store = VectorStoreFactory.create(settings, collection_name=collection)
        bm25_indexer = BM25Indexer(
            index_dir=str(resolve_path(f"data/db/bm25/{collection}"))
        )
        sparse_retriever = create_sparse_retriever(
            settings=settings,
            bm25_indexer=bm25_indexer,
            vector_store=vector_store,
        )
        sparse_retriever.default_collection = collection
    except Exception as exc:
        result["error"] = f"Failed to initialize BM25 retriever: {exc}"
        result["elapsed_ms"] = (time.perf_counter() - t0) * 1000
        return result

    # ── Try building dense retriever ─────────────────────────────
    dense_retriever = None
    try:
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.libs.embedding.embedding_factory import EmbeddingFactory

        embedding_client = EmbeddingFactory.create(settings)
        dense_retriever = create_dense_retriever(
            settings=settings,
            embedding_client=embedding_client,
            vector_store=vector_store,
        )
    except Exception as exc:
        logger.warning("Dense retriever unavailable: %s", exc)
        result["fallback_note"] = (
            "Dense retrieval failed, falling back to sparse-only results. "
            "Check your Embedding API configuration (OPENAI_API_KEY, etc.)."
        )

    # ── Build query processor ────────────────────────────────────
    from src.core.query_engine.query_processor import QueryProcessor

    query_processor = QueryProcessor()
    query_processor.process(query)  # tokenize / preprocess (side-effect on internal state)

    # ── Dense retrieval (best-effort) ────────────────────────────
    dense_results: list = []
    if dense_retriever is not None:
        try:
            dense_results = dense_retriever.retrieve(query, top_k=top_k * 2)
            result["dense_hits"] = len(dense_results)
        except Exception as exc:
            logger.warning("Dense retrieval error: %s", exc)
            if result["fallback_note"] is None:
                result["fallback_note"] = (
                    "Dense retrieval failed, falling back to sparse-only results."
                )

    # ── Sparse retrieval ─────────────────────────────────────────
    sparse_results: list = []
    try:
        sparse_results = sparse_retriever.retrieve(query, top_k=top_k * 2)
        result["sparse_hits"] = len(sparse_results)
    except Exception as exc:
        logger.warning("Sparse retrieval error: %s", exc)

    # ── Fusion (RRF) or single-source ────────────────────────────
    if dense_results and sparse_results:
        from src.core.query_engine.fusion import RRFFusion

        fusion = RRFFusion(k=settings.retrieval.rrf_k)
        fused = fusion.fuse([dense_results, sparse_results], top_k=top_k)
        result["results"] = fused
        result["fused_hits"] = len(fused)
    elif sparse_results:
        result["results"] = sparse_results[:top_k]
        if dense_retriever is not None and not dense_results:
            # Dense was built but returned nothing — not an error, just empty
            pass
    elif dense_results:
        result["results"] = dense_results[:top_k]

    # ── Rerank (optional, best-effort) ───────────────────────────
    if result["results"] and settings.rerank.enabled:
        try:
            from src.core.query_engine.reranker import create_core_reranker

            reranker = create_core_reranker(settings=settings)
            if reranker.is_enabled:
                rerank_result = reranker.rerank(
                    query=query, results=result["results"], top_k=min(top_k, len(result["results"]))
                )
                result["results"] = rerank_result.results
                result["rerank_hits"] = len(rerank_result.results)
        except Exception as exc:
            logger.warning("Rerank failed: %s", exc)

    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return result


def _render_chunk_card(chunk: Any, idx: int) -> None:
    """Render a single retrieval result as a card."""
    # Handle both dataclass and dict
    if hasattr(chunk, "chunk_id"):
        chunk_id = chunk.chunk_id
        score = getattr(chunk, "score", 0)
        text = getattr(chunk, "text", "")
        source = getattr(chunk, "source", "") or getattr(chunk, "source_file", "")
        title = getattr(chunk, "title", "")
    elif isinstance(chunk, dict):
        chunk_id = chunk.get("chunk_id", str(idx))
        score = chunk.get("score", 0)
        text = chunk.get("text", "")
        source = chunk.get("source", "") or chunk.get("source_file", "")
        title = chunk.get("title", "")
    else:
        chunk_id = str(idx)
        score = 0
        text = str(chunk)
        source = ""
        title = ""

    # Score colour
    if score >= 0.8:
        bar = "🟢"
    elif score >= 0.5:
        bar = "🟡"
    else:
        bar = "🔴"

    header = f"{bar} **#{idx + 1}** — Score: `{score:.4f}`"
    if title:
        header += f" — {title}"

    with st.expander(header, expanded=(idx == 0)):
        c1, c2 = st.columns([1, 2])
        with c1:
            st.caption(f"Chunk ID: `{chunk_id}`")
            if source:
                st.caption(f"Source: `{source}`")
        with c2:
            st.caption(f"Score: `{score:.4f}`")
        if text:
            st.text_area(
                f"playground_chunk_{idx}",
                value=text,
                height=max(80, min(len(text) // 2, 300)),
                disabled=True,
                label_visibility="collapsed",
            )


# ---------------------------------------------------------------------------
# page render
# ---------------------------------------------------------------------------


def render() -> None:
    """Render the Query Playground page."""
    st.header("💬 Query Playground")
    st.markdown(
        "Ask a question against the knowledge base. "
        "Results come from **hybrid search** (Dense + Sparse + RRF fusion) "
        "with graceful fallback if the embedding API is unavailable."
    )

    # ── Input row ─────────────────────────────────────────────────
    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        query = st.text_input(
            "Query",
            value="",
            key="pq_query",
            placeholder="e.g. What is RAG? How does hybrid search work?",
        )
    with c2:
        collections = _list_collections()
        collection = st.selectbox(
            "Collection",
            options=collections,
            index=0,
            key="pq_collection",
        )
    with c3:
        top_k = st.number_input(
            "Top-K",
            min_value=1,
            max_value=20,
            value=3,
            key="pq_topk",
        )

    search_clicked = st.button(
        "🔍 Search",
        type="primary",
        key="pq_search_btn",
        disabled=not query.strip(),
    )

    if not query.strip() and not search_clicked:
        st.info(
            "Enter a query above and click **Search** to explore the knowledge base. "
            "Make sure you have ingested documents first (use **Ingestion Manager**)."
        )
        return

    # ── Execute search ────────────────────────────────────────────
    if not search_clicked:
        return

    with st.spinner("Searching…"):
        result = _run_search(query=query.strip(), collection=collection, top_k=int(top_k))

    # ── Error (complete failure) ──────────────────────────────────
    if result["error"] and not result["results"]:
        st.error(f"❌ Search failed: {result['error']}")
        return

    # ── Fallback warning ──────────────────────────────────────────
    if result.get("fallback_note"):
        st.warning(f"⚠️ {result['fallback_note']}")

    # ── Pipeline summary ──────────────────────────────────────────
    st.subheader("📊 Pipeline Summary")

    rc1, rc2, rc3, rc4, rc5 = st.columns(5)
    with rc1:
        st.metric("Dense Hits", result["dense_hits"])
    with rc2:
        st.metric("Sparse Hits", result["sparse_hits"])
    with rc3:
        st.metric("Fused / Used", result["fused_hits"] or len(result["results"]))
    with rc4:
        st.metric("After Rerank", result["rerank_hits"] if result["rerank_hits"] else "—")
    with rc5:
        st.metric("Time (ms)", result["elapsed_ms"])

    st.divider()

    # ── Results ───────────────────────────────────────────────────
    results: list = result["results"]
    if not results:
        st.warning(
            "No results found. Please ingest documents first or check collection name. "
            "Go to **Ingestion Manager** to upload and index documents."
        )
        return

    st.subheader(f"📋 Results ({len(results)})")

    for i, chunk in enumerate(results):
        _render_chunk_card(chunk, i)

    st.caption(
        f"Query completed in **{result['elapsed_ms']}** ms · "
        f"Dense: {result['dense_hits']} · Sparse: {result['sparse_hits']}"
    )
