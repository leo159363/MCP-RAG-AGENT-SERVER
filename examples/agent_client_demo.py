#!/usr/bin/env python
"""Simple RAG Agent Client Demo.

Demonstrates how an agent decides whether to query the knowledge base and
returns a grounded answer with citations.  Uses the real query pipeline
(BM25 fallback when no embedding API is configured).

Usage::

    # Query the knowledge base (requires ingested data, e.g. demo_rag.md)
    python examples/agent_client_demo.py --query "What is RAG?"

    # Chit-chat (no tool call)
    python examples/agent_client_demo.py --query "hello"

Before running, ingest the demo document::

    python scripts/ingest.py --path tests/fixtures/sample_documents/demo_rag.md \\
        --collection default --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

# UTF-8 stdout on Windows
if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from src.agent.simple_rag_agent import SimpleRagAgent  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple RAG Agent Client Demo")
    parser.add_argument("--query", required=True, help="The user question.")
    parser.add_argument("--collection", default="default", help="Collection to query.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks.")
    args = parser.parse_args()

    agent = SimpleRagAgent(collection=args.collection, top_k=args.top_k)

    print("=" * 60)
    print(f"USER: {args.query}")
    print("=" * 60)

    response = agent.answer(args.query)

    # ── Routing info ─────────────────────────────────────────────────
    print(f"\n[intent]  used_tool={response.used_tool}", end="")
    if response.used_tool:
        print(f"  bm25_fallback={response.used_bm25_fallback}", end="")
    print()

    # ── Answer ───────────────────────────────────────────────────────
    print("\n[answer]")
    print(response.answer)

    # ── Citations ────────────────────────────────────────────────────
    if response.has_results:
        print(f"\n[citations] ({len(response.citations)})")
        for i, cite in enumerate(response.citations, 1):
            src = cite.get("source") or cite.get("document_id") or "—"
            print(
                f"  #{i}  score={cite['score']:.4f}  "
                f"chunk_id={cite['chunk_id']}  source={src}"
            )
    elif response.used_tool:
        print("\n[citations] none — no evidence retrieved")

    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
