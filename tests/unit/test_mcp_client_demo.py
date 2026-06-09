"""Unit tests for the MCP Client E2E demo.

These tests are fully mock-based: they build synthetic ``CallToolResult``
objects (mirroring what the real MCP Server returns) and inject a fake MCP
session.  NO subprocess is spawned and NO real OpenAI / Azure / ChromaDB
calls are made.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from mcp import types

from examples.mcp_client_demo import (
    TOOL_NAME,
    build_demo_result,
    call_query_tool,
    extract_text_blocks,
    format_report,
    parse_references,
)
from src.agent.simple_rag_agent import NO_EVIDENCE_MESSAGE

# ---------------------------------------------------------------------------
# Helpers that mirror the server's response shape
# ---------------------------------------------------------------------------


def _references_block(citations: list[dict], metadata: dict) -> str:
    """Recreate the '**References (JSON):**' block the server appends."""
    structured = {
        "citations": citations,
        "metadata": metadata,
        "has_images": False,
        "image_count": 0,
    }
    return (
        "\n---\n**References (JSON):**\n```json\n"
        + json.dumps(structured, ensure_ascii=False, indent=2)
        + "\n```"
    )


def _make_call_result(
    n: int,
    used_bm25_fallback: bool = False,
    is_error: bool = False,
) -> types.CallToolResult:
    """Build a CallToolResult with *n* results, like query_knowledge_hub."""
    citations = [
        {
            "index": i + 1,
            "chunk_id": f"chunk_{i}",
            "source": "demo_rag.md",
            "score": round(0.9 - i * 0.1, 4),
            "text_snippet": f"Passage {i} about RAG and retrieval.",
        }
        for i in range(n)
    ]
    metadata = {
        "query": "What is RAG?",
        "result_count": n,
        "collection": "default",
        "used_bm25_fallback": used_bm25_fallback,
    }
    summary = f"## 检索结果\n\n针对查询找到 {n} 条相关结果"
    content = [
        types.TextContent(type="text", text=summary),
        types.TextContent(type="text", text=_references_block(citations, metadata)),
    ]
    return types.CallToolResult(content=content, isError=is_error)


def _make_empty_result() -> types.CallToolResult:
    """Build an empty CallToolResult (no documents found)."""
    metadata = {"query": "What is RAG?", "result_count": 0, "collection": "default",
                "used_bm25_fallback": False}
    content = [
        types.TextContent(type="text", text="## 未找到相关结果"),
        types.TextContent(type="text", text=_references_block([], metadata)),
    ]
    return types.CallToolResult(content=content, isError=False)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


class TestParsing:
    def test_extract_text_blocks(self) -> None:
        result = _make_call_result(2)
        blocks = extract_text_blocks(result)
        assert len(blocks) == 2
        assert "检索结果" in blocks[0]

    def test_parse_references_extracts_citations(self) -> None:
        result = _make_call_result(3)
        refs = parse_references(extract_text_blocks(result))
        assert len(refs["citations"]) == 3
        assert refs["citations"][0]["chunk_id"] == "chunk_0"
        assert refs["metadata"]["result_count"] == 3

    def test_parse_references_missing_block(self) -> None:
        refs = parse_references(["just some text, no json here"])
        assert refs["citations"] == []
        assert refs["metadata"] == {}


# ---------------------------------------------------------------------------
# build_demo_result
# ---------------------------------------------------------------------------


class TestBuildDemoResult:
    def test_results_present(self) -> None:
        result = build_demo_result("What is RAG?", _make_call_result(2), [TOOL_NAME])
        assert result["tool"] == TOOL_NAME
        assert result["query"] == "What is RAG?"
        assert result["has_results"] is True
        assert len(result["citations"]) == 2
        first = result["citations"][0]
        assert first["source"] == "demo_rag.md"
        assert first["chunk_id"] == "chunk_0"
        assert first["score"] == pytest.approx(0.9)
        # answer is grounded in the server summary, not fabricated
        assert "检索结果" in result["answer"]

    def test_bm25_fallback_flag_surfaced(self) -> None:
        result = build_demo_result(
            "What is RAG?", _make_call_result(2, used_bm25_fallback=True), [TOOL_NAME]
        )
        assert result["used_bm25_fallback"] is True
        assert result["has_results"] is True

    def test_no_fallback_when_dense_works(self) -> None:
        result = build_demo_result(
            "What is RAG?", _make_call_result(2, used_bm25_fallback=False), [TOOL_NAME]
        )
        assert result["used_bm25_fallback"] is False

    def test_empty_returns_no_evidence_message(self) -> None:
        result = build_demo_result("What is RAG?", _make_empty_result(), [TOOL_NAME])
        assert result["has_results"] is False
        assert result["answer"] == NO_EVIDENCE_MESSAGE
        assert result["citations"] == []

    def test_error_result_has_no_results(self) -> None:
        result = build_demo_result(
            "What is RAG?", _make_call_result(2, is_error=True), [TOOL_NAME]
        )
        assert result["is_error"] is True
        assert result["has_results"] is False
        assert result["answer"] == NO_EVIDENCE_MESSAGE


# ---------------------------------------------------------------------------
# format_report
# ---------------------------------------------------------------------------


class TestFormatReport:
    def test_report_contains_required_fields(self) -> None:
        result = build_demo_result("What is RAG?", _make_call_result(1), [TOOL_NAME])
        report = format_report(result)
        assert TOOL_NAME in report
        assert "What is RAG?" in report
        assert "bm25_fallback" in report
        assert "chunk_0" in report
        assert "score=" in report

    def test_empty_report_shows_no_evidence(self) -> None:
        result = build_demo_result("What is RAG?", _make_empty_result(), [TOOL_NAME])
        report = format_report(result)
        assert NO_EVIDENCE_MESSAGE in report
        assert "no evidence retrieved" in report


# ---------------------------------------------------------------------------
# Async tool call with a fake session (no subprocess, no network)
# ---------------------------------------------------------------------------


class _FakeSession:
    """Minimal async stand-in for mcp.ClientSession."""

    def __init__(self, call_result: Any) -> None:
        self._call_result = call_result
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name: str, arguments: dict, **kwargs: Any) -> Any:
        self.calls.append((name, arguments))
        return self._call_result


class TestCallQueryTool:
    @pytest.mark.anyio
    async def test_calls_tool_with_correct_args(self) -> None:
        session = _FakeSession(_make_call_result(2))
        result = await call_query_tool(session, "What is RAG?", "default", 3)

        assert len(session.calls) == 1
        name, args = session.calls[0]
        assert name == TOOL_NAME
        assert args == {"query": "What is RAG?", "top_k": 3, "collection": "default"}
        # The returned raw result is parseable end-to-end
        demo = build_demo_result("What is RAG?", result, [TOOL_NAME])
        assert demo["has_results"] is True

    @pytest.fixture
    def anyio_backend(self) -> str:
        return "asyncio"
