"""Simple RAG Agent — minimal intent routing + knowledge-base tool calling.

This is a deliberately minimal agent (NO ReAct, NO multi-turn memory,
NO multi-agent, NO LangChain/CrewAI/AutoGen).  It demonstrates how an
agent decides whether to call the knowledge-base query tool and returns
a grounded answer with citations.

Flow:
    1. Intent check — is the question about the knowledge base / RAG topics?
    2. If yes  → call the retrieval function (HybridSearch with BM25 fallback)
    3. If no   → simple chit-chat reply, no tool call
    4. Build an AgentResponse with answer + citations + fallback flag
    5. If no results → "No reliable evidence found", never fabricate

The retrieval function is injectable so tests can mock it without any
real OpenAI / Azure / ChromaDB calls.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------

# Keywords that indicate a knowledge-base / RAG-related question.
# Matched case-insensitively as whole words or substrings where natural.
_KNOWLEDGE_KEYWORDS = (
    "rag", "retrieval", "retrieve", "mcp", "model context protocol",
    "bm25", "dense retrieval", "sparse", "embedding", "embeddings",
    "rrf", "fusion", "rerank", "reranking", "reranker",
    "knowledge base", "knowledge hub", "vector store", "chunk", "chunks",
    "hybrid search", "ingest", "ingestion", "chroma", "evaluation",
    "hitrate", "mrr", "ndcg", "faithfulness",
    "document", "documents", "knowledgebase",
    # Chinese
    "知识库", "检索", "向量", "文档", "重排", "召回",
)

# Chit-chat / greeting patterns that should NOT trigger a tool call.
_CHITCHAT_PATTERNS = (
    r"^\s*(hi|hello|hey|yo|howdy)\b",
    r"how are you",
    r"what'?s up",
    r"good (morning|afternoon|evening)",
    r"thanks?\b",
    r"thank you",
    r"bye\b",
    r"^\s*(你好|您好|谢谢|再见)",
)


def is_knowledge_query(question: str) -> bool:
    """Return True if *question* should trigger a knowledge-base lookup.

    Heuristic:
    - Pure greeting / chit-chat → False
    - Contains any knowledge keyword → True
    - Otherwise (a substantive question) → True, so we err toward grounding

    Args:
        question: The user's raw question.

    Returns:
        True if the agent should call the retrieval tool.
    """
    if not question or not question.strip():
        return False

    q = question.strip().lower()

    # Explicit chit-chat → no tool call (unless it also has a knowledge keyword)
    has_keyword = any(kw in q for kw in _KNOWLEDGE_KEYWORDS)
    if not has_keyword:
        for pat in _CHITCHAT_PATTERNS:
            if re.search(pat, q):
                return False

    if has_keyword:
        return True

    # Substantive question (ends with ? or is long enough) → ground it
    if q.endswith("?") or q.endswith("？") or len(q.split()) >= 4:
        return True

    return False


# ---------------------------------------------------------------------------
# Response type
# ---------------------------------------------------------------------------


@dataclass
class AgentResponse:
    """Structured agent response.

    Attributes:
        answer: A human-readable answer or answer-like summary.
        used_tool: Whether the knowledge-base query tool was called.
        used_bm25_fallback: Whether dense retrieval failed and BM25-only
            results were used.
        citations: List of citation dicts (source, document_id, chunk_id, score).
        chunks: List of retrieved chunk dicts (chunk_id, text, score, source).
        has_results: Whether any evidence was retrieved.
    """

    answer: str
    used_tool: bool = False
    used_bm25_fallback: bool = False
    citations: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    has_results: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serialisable dict."""
        return {
            "answer": self.answer,
            "used_tool": self.used_tool,
            "used_bm25_fallback": self.used_bm25_fallback,
            "citations": self.citations,
            "chunks": self.chunks,
            "has_results": self.has_results,
        }


# Message shown when no evidence is found — the agent must NOT fabricate.
NO_EVIDENCE_MESSAGE = "No reliable evidence found in the knowledge base."


# ---------------------------------------------------------------------------
# Retrieval result normalisation
# ---------------------------------------------------------------------------


def _normalize_chunk(item: Any, idx: int) -> dict[str, Any]:
    """Normalise a retrieval result (dataclass or dict) into a plain dict."""
    if hasattr(item, "chunk_id"):
        meta = getattr(item, "metadata", {}) or {}
        return {
            "chunk_id": item.chunk_id,
            "score": float(getattr(item, "score", 0.0)),
            "text": getattr(item, "text", ""),
            "source": meta.get("source_path") or meta.get("source") or "",
            "document_id": meta.get("doc_id") or meta.get("document_id") or "",
            "title": meta.get("title", ""),
        }
    if isinstance(item, dict):
        meta = item.get("metadata", {}) or {}
        return {
            "chunk_id": item.get("chunk_id", str(idx)),
            "score": float(item.get("score", 0.0)),
            "text": item.get("text", ""),
            "source": item.get("source")
            or meta.get("source_path")
            or meta.get("source")
            or "",
            "document_id": item.get("document_id")
            or meta.get("doc_id")
            or meta.get("document_id")
            or "",
            "title": item.get("title") or meta.get("title", ""),
        }
    return {
        "chunk_id": str(idx),
        "score": 0.0,
        "text": str(item),
        "source": "",
        "document_id": "",
        "title": "",
    }


# ---------------------------------------------------------------------------
# Default retrieval function (lazy import — only used when not injected)
# ---------------------------------------------------------------------------


def default_retrieve(
    query: str,
    collection: str = "default",
    top_k: int = 3,
) -> dict[str, Any]:
    """Default retrieval using the project's query pipeline (BM25 fallback).

    Returns a dict: {results: list, used_bm25_fallback: bool}.
    Heavy imports are done lazily so importing the agent module stays cheap
    and tests can inject a mock instead.
    """
    from src.core.query_engine.dense_retriever import create_dense_retriever
    from src.core.query_engine.hybrid_search import create_hybrid_search
    from src.core.query_engine.query_processor import QueryProcessor
    from src.core.query_engine.sparse_retriever import create_sparse_retriever
    from src.core.settings import load_settings, resolve_path
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    settings = load_settings()

    vector_store = VectorStoreFactory.create(settings, collection_name=collection)
    embedding_client = EmbeddingFactory.create(settings)
    dense_retriever = create_dense_retriever(
        settings=settings,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )
    bm25_indexer = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
    sparse_retriever = create_sparse_retriever(
        settings=settings,
        bm25_indexer=bm25_indexer,
        vector_store=vector_store,
    )
    sparse_retriever.default_collection = collection
    query_processor = QueryProcessor()
    hybrid_search = create_hybrid_search(
        settings=settings,
        query_processor=query_processor,
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
    )

    # HybridSearch handles query processing, parallel dense+sparse retrieval,
    # RRF fusion, AND graceful dense→sparse fallback internally.
    search_result = hybrid_search.search(query=query, top_k=top_k)

    if isinstance(search_result, list):
        results = search_result
        used_fallback = False
    else:
        results = search_result.results
        used_fallback = bool(getattr(search_result, "used_fallback", False))

    return {"results": results, "used_bm25_fallback": used_fallback}


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------


class SimpleRagAgent:
    """Minimal RAG agent: intent routing + knowledge-base tool calling.

    Args:
        retrieve_fn: A callable ``(query, collection, top_k) -> dict`` returning
            ``{"results": [...], "used_bm25_fallback": bool}``.  Defaults to
            :func:`default_retrieve`.  Inject a mock in tests.
        collection: Default collection to query.
        top_k: Default number of chunks to retrieve.
    """

    def __init__(
        self,
        retrieve_fn: Callable[..., dict[str, Any]] | None = None,
        collection: str = "default",
        top_k: int = 3,
    ) -> None:
        self.retrieve_fn = retrieve_fn or default_retrieve
        self.collection = collection
        self.top_k = top_k

    def answer(self, question: str) -> AgentResponse:
        """Answer a user question, calling the KB tool only when relevant.

        Args:
            question: The user's question.

        Returns:
            An :class:`AgentResponse`.
        """
        # ── Intent routing ───────────────────────────────────────────
        if not is_knowledge_query(question):
            return AgentResponse(
                answer=self._chitchat_reply(question),
                used_tool=False,
                has_results=False,
            )

        # ── Tool call: retrieve from knowledge base ──────────────────
        try:
            result = self.retrieve_fn(
                question, collection=self.collection, top_k=self.top_k
            )
        except Exception as exc:
            return AgentResponse(
                answer=f"Knowledge base query failed: {exc}",
                used_tool=True,
                has_results=False,
            )

        raw_results = result.get("results", []) if isinstance(result, dict) else []
        used_fallback = (
            bool(result.get("used_bm25_fallback", False))
            if isinstance(result, dict)
            else False
        )

        chunks = [_normalize_chunk(r, i) for i, r in enumerate(raw_results)]

        # ── No results → do NOT fabricate ────────────────────────────
        if not chunks:
            return AgentResponse(
                answer=NO_EVIDENCE_MESSAGE,
                used_tool=True,
                used_bm25_fallback=used_fallback,
                has_results=False,
            )

        # ── Build grounded answer-like summary + citations ───────────
        citations = [
            {
                "source": c["source"],
                "document_id": c["document_id"],
                "chunk_id": c["chunk_id"],
                "score": c["score"],
            }
            for c in chunks
        ]
        answer = self._summarize(question, chunks, used_fallback)

        return AgentResponse(
            answer=answer,
            used_tool=True,
            used_bm25_fallback=used_fallback,
            citations=citations,
            chunks=chunks,
            has_results=True,
        )

    # ── helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _chitchat_reply(question: str) -> str:
        """Return a simple non-tool reply for chit-chat."""
        return (
            "Hi! I'm a knowledge-base assistant for the MCP-RAG-AGENT-SERVER "
            "project. Ask me about RAG, MCP, BM25, hybrid search, or the "
            "project docs and I'll look it up for you."
        )

    @staticmethod
    def _summarize(
        question: str,
        chunks: list[dict[str, Any]],
        used_fallback: bool,
    ) -> str:
        """Build an extractive answer-like summary from retrieved chunks.

        This is intentionally extractive (no LLM call): it stitches the top
        chunk snippets so the demo works without any API key.
        """
        top = chunks[0]
        snippet = top["text"].strip().replace("\n", " ")
        if len(snippet) > 400:
            snippet = snippet[:400].rstrip() + "…"

        prefix = ""
        if used_fallback:
            prefix = "(BM25-only fallback — dense retrieval unavailable) "

        return (
            f"{prefix}Based on {len(chunks)} retrieved passage(s), the most "
            f"relevant evidence is:\n\n{snippet}"
        )
