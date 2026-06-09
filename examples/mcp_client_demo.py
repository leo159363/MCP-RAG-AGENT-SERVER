#!/usr/bin/env python
"""Minimal MCP Client E2E demo.

Launches the project's MCP Server (``python main.py``) as a subprocess and
talks to it over the **stdio JSON-RPC** transport using the official MCP
Python SDK.  It then calls the ``query_knowledge_hub`` tool and prints the
retrieved evidence — proving the full path:

    MCP Client  ──stdio JSON-RPC──▶  MCP Server  ──▶  RAG Query Pipeline

This is a deliberately minimal demo (NO ReAct, NO multi-agent, NO Docker,
NO GraphRAG).  It does NOT require a real OpenAI / Azure key — when dense
retrieval is unavailable the server gracefully falls back to BM25-only and
this demo reports that via ``used_bm25_fallback``.

Usage::

    # 1. Ingest the demo document first
    python scripts/ingest.py --path tests/fixtures/sample_documents/demo_rag.md \\
        --collection default --force

    # 2. Run the E2E demo
    python examples/mcp_client_demo.py --query "What is RAG?"

The parsing / formatting helpers below are pure functions so they can be
unit-tested with a mocked tool result (see tests/unit/test_mcp_client_demo.py).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

# Ensure project root is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.agent.simple_rag_agent import NO_EVIDENCE_MESSAGE  # noqa: E402

# The MCP tool we exercise end-to-end.
TOOL_NAME = "query_knowledge_hub"

# Matches the fenced JSON block the server appends as machine-readable references.
_JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


# ---------------------------------------------------------------------------
# Pure parsing helpers (unit-testable without a subprocess)
# ---------------------------------------------------------------------------


def extract_text_blocks(call_result: Any) -> list[str]:
    """Return the text of every TextContent block in a CallToolResult."""
    blocks: list[str] = []
    for block in getattr(call_result, "content", []) or []:
        # TextContent has type == "text" and a .text attribute
        if getattr(block, "type", None) == "text" or hasattr(block, "text"):
            text = getattr(block, "text", None)
            if isinstance(text, str):
                blocks.append(text)
    return blocks


def parse_references(text_blocks: list[str]) -> dict[str, Any]:
    """Extract the structured references JSON the server appends.

    Returns a dict with ``citations`` (list) and ``metadata`` (dict).
    Returns empty containers if no references block is present.
    """
    for text in text_blocks:
        if "References (JSON)" not in text:
            continue
        match = _JSON_BLOCK_RE.search(text)
        if not match:
            continue
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return {
                "citations": data.get("citations", []) or [],
                "metadata": data.get("metadata", {}) or {},
            }
    return {"citations": [], "metadata": {}}


def build_demo_result(query: str, call_result: Any, available_tools: list[str]) -> dict[str, Any]:
    """Turn a raw CallToolResult into a flat, printable demo result dict."""
    is_error = bool(getattr(call_result, "isError", False))
    text_blocks = extract_text_blocks(call_result)
    refs = parse_references(text_blocks)
    citations_raw = refs["citations"]
    metadata = refs["metadata"]

    # The first (non-references) text block is the human-readable summary.
    summary = ""
    for text in text_blocks:
        if "References (JSON)" not in text:
            summary = text.strip()
            break

    used_bm25_fallback = bool(metadata.get("used_bm25_fallback", False))
    result_count = metadata.get("result_count")
    has_results = (not is_error) and bool(citations_raw) and (result_count != 0)

    # Normalise citations to the fields the demo reports.
    citations = [
        {
            "source": c.get("source", ""),
            "chunk_id": c.get("chunk_id", ""),
            "score": float(c.get("score", 0.0)),
        }
        for c in citations_raw
    ]

    if has_results:
        answer = summary
    else:
        # Never fabricate — fixed message when there is no evidence.
        answer = NO_EVIDENCE_MESSAGE

    return {
        "tool": TOOL_NAME,
        "query": query,
        "available_tools": available_tools,
        "answer": answer,
        "summary": summary,
        "citations": citations,
        "used_bm25_fallback": used_bm25_fallback,
        "has_results": has_results,
        "is_error": is_error,
    }


def format_report(result: dict[str, Any]) -> str:
    """Format a demo result dict into the printable report."""
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("MCP Client -> Server -> RAG  (stdio JSON-RPC E2E)")
    lines.append("=" * 60)
    lines.append(f"[tool]   {result['tool']}")
    lines.append(f"[query]  {result['query']}")
    if result.get("available_tools"):
        lines.append(f"[server tools] {', '.join(result['available_tools'])}")
    lines.append(f"[bm25_fallback] {result['used_bm25_fallback']}")
    lines.append("")
    lines.append("[answer / summary]")
    lines.append(result["answer"])

    if result["has_results"]:
        lines.append("")
        lines.append(f"[citations] ({len(result['citations'])})")
        for i, cite in enumerate(result["citations"], 1):
            src = cite.get("source") or "—"
            lines.append(
                f"  #{i}  score={cite['score']:.4f}  "
                f"chunk_id={cite['chunk_id']}  source={src}"
            )
    else:
        lines.append("")
        lines.append("[citations] none — no evidence retrieved")
    lines.append("=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Async MCP round-trip
# ---------------------------------------------------------------------------


async def call_query_tool(
    session: Any,
    query: str,
    collection: str,
    top_k: int,
    timeout_seconds: int = 120,
) -> Any:
    """Call the query_knowledge_hub tool over an open MCP session.

    Kept separate from transport setup so tests can inject a fake session.
    """
    return await session.call_tool(
        TOOL_NAME,
        {"query": query, "top_k": top_k, "collection": collection},
        read_timeout_seconds=timedelta(seconds=timeout_seconds),
    )


async def run_demo(query: str, collection: str, top_k: int) -> dict[str, Any]:
    """Spawn the MCP server over stdio, call the tool, return a demo result."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["main.py"],
        cwd=str(_REPO_ROOT),
        env=os.environ.copy(),
    )

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tools_result = await session.list_tools()
            available_tools = [t.name for t in tools_result.tools]
            if TOOL_NAME not in available_tools:
                raise RuntimeError(
                    f"Server does not expose '{TOOL_NAME}'. "
                    f"Available: {available_tools}"
                )

            call_result = await call_query_tool(session, query, collection, top_k)
            return build_demo_result(query, call_result, available_tools)


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal MCP Client E2E demo")
    parser.add_argument("--query", required=True, help="The user question.")
    parser.add_argument("--collection", default="default", help="Collection to query.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks.")
    args = parser.parse_args()

    # UTF-8 stdout on Windows (the server emits Chinese markdown).
    # Done here (not at import) so importing this module for tests does not
    # swap sys.stdout out from under pytest's capture.
    if sys.platform == "win32":
        import io

        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

    import anyio

    result = anyio.run(run_demo, args.query, args.collection, args.top_k)
    print(format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
