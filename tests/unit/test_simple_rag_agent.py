"""Unit tests for the Simple RAG Agent.

All tests use a mocked retrieval function — no real OpenAI / Azure /
ChromaDB calls.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.agent.simple_rag_agent import (
    NO_EVIDENCE_MESSAGE,
    AgentResponse,
    SimpleRagAgent,
    is_knowledge_query,
)

# ---------------------------------------------------------------------------
# Mock retrieval helpers
# ---------------------------------------------------------------------------


def _make_results(n: int, used_fallback: bool = False) -> dict[str, Any]:
    """Build a mock retrieval result dict with *n* chunks."""
    results = [
        {
            "chunk_id": f"chunk_{i}",
            "score": 0.9 - i * 0.1,
            "text": f"This is passage {i} about RAG and retrieval.",
            "metadata": {
                "source_path": "demo_rag.md",
                "doc_id": "doc_demo",
                "title": "Demo",
            },
        }
        for i in range(n)
    ]
    return {"results": results, "used_bm25_fallback": used_fallback}


def _empty_retrieve(query: str, collection: str = "default", top_k: int = 3) -> dict[str, Any]:
    return {"results": [], "used_bm25_fallback": False}


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------


class TestIntentDetection:
    """Tests for is_knowledge_query."""

    @pytest.mark.parametrize(
        "question",
        [
            "What is RAG?",
            "How does BM25 work?",
            "Explain MCP",
            "What is dense retrieval?",
            "Tell me about RRF fusion",
            "What is reranking?",
            "知识库是怎么检索的？",
        ],
    )
    def test_knowledge_questions_trigger_tool(self, question: str) -> None:
        """Knowledge-related questions should return True."""
        assert is_knowledge_query(question) is True

    @pytest.mark.parametrize(
        "question",
        [
            "hello",
            "hi there",
            "how are you?",
            "thanks!",
            "good morning",
            "你好",
            "谢谢",
        ],
    )
    def test_chitchat_does_not_trigger_tool(self, question: str) -> None:
        """Chit-chat should return False."""
        assert is_knowledge_query(question) is False

    def test_empty_question_returns_false(self) -> None:
        """Empty/whitespace question returns False."""
        assert is_knowledge_query("") is False
        assert is_knowledge_query("   ") is False


# ---------------------------------------------------------------------------
# Tool calling behaviour
# ---------------------------------------------------------------------------


class TestToolCalling:
    """Tests for whether the agent calls the retrieval tool."""

    def test_knowledge_question_calls_tool(self) -> None:
        """A knowledge question should invoke the retrieval function."""
        calls = []

        def mock_retrieve(query: str, collection: str = "default", top_k: int = 3) -> dict:
            calls.append(query)
            return _make_results(2)

        agent = SimpleRagAgent(retrieve_fn=mock_retrieve)
        response = agent.answer("What is RAG?")

        assert len(calls) == 1
        assert response.used_tool is True

    def test_chitchat_does_not_call_tool(self) -> None:
        """Chit-chat should NOT invoke the retrieval function."""
        calls = []

        def mock_retrieve(query: str, collection: str = "default", top_k: int = 3) -> dict:
            calls.append(query)
            return _make_results(2)

        agent = SimpleRagAgent(retrieve_fn=mock_retrieve)
        response = agent.answer("hello")

        assert len(calls) == 0
        assert response.used_tool is False


# ---------------------------------------------------------------------------
# Results & citations
# ---------------------------------------------------------------------------


class TestResults:
    """Tests for retrieved results and citations."""

    def test_returns_source_and_chunk(self) -> None:
        """When results exist, citations include source and chunk_id."""
        agent = SimpleRagAgent(retrieve_fn=lambda *a, **k: _make_results(3))
        response = agent.answer("What is RAG?")

        assert response.has_results is True
        assert len(response.citations) == 3
        first = response.citations[0]
        assert first["chunk_id"] == "chunk_0"
        assert first["source"] == "demo_rag.md"
        assert first["document_id"] == "doc_demo"
        assert first["score"] == pytest.approx(0.9)

    def test_chunks_included_in_response(self) -> None:
        """Retrieved chunk text is present in the response."""
        agent = SimpleRagAgent(retrieve_fn=lambda *a, **k: _make_results(2))
        response = agent.answer("What is BM25?")

        assert len(response.chunks) == 2
        assert "passage 0" in response.chunks[0]["text"]

    def test_answer_is_grounded_in_chunks(self) -> None:
        """The answer summary should quote retrieved evidence."""
        agent = SimpleRagAgent(retrieve_fn=lambda *a, **k: _make_results(1))
        response = agent.answer("What is RAG?")

        assert "passage 0" in response.answer


# ---------------------------------------------------------------------------
# No fabrication
# ---------------------------------------------------------------------------


class TestNoFabrication:
    """Tests that the agent does not fabricate answers."""

    def test_no_results_returns_no_evidence_message(self) -> None:
        """Empty retrieval → fixed 'no evidence' message, no fabrication."""
        agent = SimpleRagAgent(retrieve_fn=_empty_retrieve)
        response = agent.answer("What is RAG?")

        assert response.has_results is False
        assert response.answer == NO_EVIDENCE_MESSAGE
        assert response.citations == []
        assert response.chunks == []

    def test_no_results_still_marks_tool_used(self) -> None:
        """Even with no results, used_tool is True (the tool WAS called)."""
        agent = SimpleRagAgent(retrieve_fn=_empty_retrieve)
        response = agent.answer("What is RAG?")

        assert response.used_tool is True


# ---------------------------------------------------------------------------
# BM25 fallback
# ---------------------------------------------------------------------------


class TestBM25Fallback:
    """Tests for dense-fail / sparse-success fallback."""

    def test_fallback_flag_propagated(self) -> None:
        """used_bm25_fallback=True is surfaced in the response."""
        agent = SimpleRagAgent(
            retrieve_fn=lambda *a, **k: _make_results(2, used_fallback=True)
        )
        response = agent.answer("What is RAG?")

        assert response.used_bm25_fallback is True
        assert response.has_results is True

    def test_fallback_answer_notes_degradation(self) -> None:
        """Fallback answer mentions BM25-only mode."""
        agent = SimpleRagAgent(
            retrieve_fn=lambda *a, **k: _make_results(1, used_fallback=True)
        )
        response = agent.answer("What is RAG?")

        assert "BM25" in response.answer

    def test_no_fallback_when_dense_works(self) -> None:
        """No fallback flag when dense retrieval succeeds."""
        agent = SimpleRagAgent(
            retrieve_fn=lambda *a, **k: _make_results(2, used_fallback=False)
        )
        response = agent.answer("What is RAG?")

        assert response.used_bm25_fallback is False


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Tests for retrieval errors."""

    def test_retrieval_exception_is_handled(self) -> None:
        """If the retrieval function raises, the agent returns gracefully."""

        def failing_retrieve(query: str, collection: str = "default", top_k: int = 3) -> dict:
            raise RuntimeError("vector store down")

        agent = SimpleRagAgent(retrieve_fn=failing_retrieve)
        response = agent.answer("What is RAG?")

        assert response.has_results is False
        assert response.used_tool is True
        assert "failed" in response.answer.lower()


# ---------------------------------------------------------------------------
# AgentResponse serialisation
# ---------------------------------------------------------------------------


class TestAgentResponse:
    """Tests for AgentResponse dataclass."""

    def test_to_dict(self) -> None:
        """to_dict returns all fields."""
        resp = AgentResponse(answer="hi", used_tool=False)
        d = resp.to_dict()
        assert d["answer"] == "hi"
        assert d["used_tool"] is False
        assert "citations" in d
        assert "chunks" in d
