"""
Retrieval evaluation script.

Reads a golden QA dataset (JSONL) and computes standard information-retrieval
metrics: HitRate@k, MRR, and NDCG@k.

Usage::

    python scripts/evaluate_retrieval.py \\
        --golden datasets/golden_qa.sample.jsonl \\
        --output reports/evaluation_report.md

The script operates entirely on sample data — no real LLM, Embedding, or
VectorStore calls are made.  For production use, replace the
``_mock_retrieve`` function with real hybrid-search calls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class GoldenQA:
    """A single golden QA entry."""

    query_id: str
    query: str
    relevant_chunk_ids: list[str]


@dataclass
class EvalResult:
    """Aggregated evaluation metrics."""

    num_queries: int
    hit_rate_1: float
    hit_rate_5: float
    mrr: float
    ndcg_5: float


# ---------------------------------------------------------------------------
# Pure metric functions (testable without any I/O)
# ---------------------------------------------------------------------------


def _dcg(relevance: Sequence[float], k: int) -> float:
    """Discounted Cumulative Gain at rank *k*.

    Args:
        relevance: Relevance scores in rank order (1.0 = relevant, 0.0 = not).
        k: Cut-off rank.

    Returns:
        DCG@k value.
    """
    score = 0.0
    for i, rel in enumerate(relevance[:k]):
        position = i + 1  # 1-indexed
        score += (2**rel - 1) / math.log2(position + 1)
    return score


def _idcg(num_relevant: int, k: int) -> float:
    """Ideal DCG — all relevant documents ranked first."""
    ideal = [1.0] * min(num_relevant, k) + [0.0] * max(0, k - num_relevant)
    return _dcg(ideal, k)


def compute_hit_rate(
    all_retrieved: Sequence[Sequence[str]],
    all_relevant: Sequence[Sequence[str]],
    k: int,
) -> float:
    """HitRate@k — fraction of queries with ≥1 relevant chunk in top-k.

    Args:
        all_retrieved: Per-query lists of retrieved chunk IDs (in rank order).
        all_relevant: Per-query lists of relevant chunk IDs.
        k: Cut-off rank.

    Returns:
        Hit-rate in [0, 1].
    """
    if not all_retrieved:
        return 0.0
    hits = 0
    for retrieved, relevant in zip(all_retrieved, all_relevant):
        top_k = set(retrieved[:k])
        if top_k & set(relevant):
            hits += 1
    return hits / len(all_retrieved)


def compute_mrr(
    all_retrieved: Sequence[Sequence[str]],
    all_relevant: Sequence[Sequence[str]],
) -> float:
    """Mean Reciprocal Rank.

    RR = 1 / rank_of_first_relevant (or 0 if none found).

    Args:
        all_retrieved: Per-query lists of retrieved chunk IDs.
        all_relevant: Per-query lists of relevant chunk IDs.

    Returns:
        MRR in [0, 1].
    """
    if not all_retrieved:
        return 0.0
    reciprocal_ranks: list[float] = []
    for retrieved, relevant in zip(all_retrieved, all_relevant):
        rel_set = set(relevant)
        rr = 0.0
        for rank, chunk_id in enumerate(retrieved, start=1):
            if chunk_id in rel_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def compute_ndcg(
    all_retrieved: Sequence[Sequence[str]],
    all_relevant: Sequence[Sequence[str]],
    k: int,
) -> float:
    """Normalized DCG@k averaged across queries.

    Relevance is binary: 1.0 if chunk_id ∈ relevant, else 0.0.

    Args:
        all_retrieved: Per-query lists of retrieved chunk IDs.
        all_relevant: Per-query lists of relevant chunk IDs.
        k: Cut-off rank.

    Returns:
        Mean NDCG@k in [0, 1].
    """
    if not all_retrieved:
        return 0.0
    ndcg_scores: list[float] = []
    for retrieved, relevant in zip(all_retrieved, all_relevant):
        rel_set = set(relevant)
        relevance = [1.0 if c in rel_set else 0.0 for c in retrieved]
        dcg_val = _dcg(relevance, k)
        idcg_val = _idcg(len(relevant), k)
        ndcg = dcg_val / idcg_val if idcg_val > 0 else 0.0
        ndcg_scores.append(ndcg)
    return sum(ndcg_scores) / len(ndcg_scores)


def evaluate(
    golden_qas: Sequence[GoldenQA],
    all_retrieved: Sequence[Sequence[str]],
) -> EvalResult:
    """Compute all metrics for a set of queries.

    Args:
        golden_qas: Golden QA entries.
        all_retrieved: Per-query retrieved chunk IDs (same order as *golden_qas*).

    Returns:
        ``EvalResult`` with aggregated metrics.
    """
    all_relevant = [qa.relevant_chunk_ids for qa in golden_qas]
    return EvalResult(
        num_queries=len(golden_qas),
        hit_rate_1=compute_hit_rate(all_retrieved, all_relevant, k=1),
        hit_rate_5=compute_hit_rate(all_retrieved, all_relevant, k=5),
        mrr=compute_mrr(all_retrieved, all_relevant),
        ndcg_5=compute_ndcg(all_retrieved, all_relevant, k=5),
    )


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_golden_qa(path: Path) -> list[GoldenQA]:
    """Load golden QA entries from a JSONL file.

    Each line must be a JSON object with:
    ``query_id``, ``query``, ``relevant_chunk_ids``.
    """
    entries: list[GoldenQA] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            entries.append(
                GoldenQA(
                    query_id=obj["query_id"],
                    query=obj["query"],
                    relevant_chunk_ids=obj["relevant_chunk_ids"],
                )
            )
    return entries


def _mock_retrieve(query: str, top_k: int = 5) -> list[str]:
    """Mock retrieval — replace with real hybrid search in production.

    Returns deterministic chunk IDs for demonstration purposes.
    """
    # Deterministic mock: hash the query to pick from a pool of chunk IDs
    pool = [f"c{i:02d}_{letter}" for i in range(1, 6) for letter in "abcde"]
    seed = sum(ord(c) for c in query)
    start = seed % (len(pool) - top_k)
    return pool[start : start + top_k]


def generate_report(result: EvalResult) -> str:
    """Render an evaluation report in Markdown."""
    return f"""# RAG Retrieval Evaluation Report

> Auto-generated by `scripts/evaluate_retrieval.py`

## Summary

| Metric    | Value    |
|-----------|----------|
| Queries   | {result.num_queries} |
| HitRate@1 | {result.hit_rate_1:.4f} |
| HitRate@5 | {result.hit_rate_5:.4f} |
| MRR       | {result.mrr:.4f} |
| NDCG@5    | {result.ndcg_5:.4f} |

## Notes

- Metrics computed on **sample / mock** retrieval results.
- For production use, replace the ``_mock_retrieve`` function with real
  ``HybridSearch`` calls and a properly annotated golden QA set.
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path("datasets/golden_qa.sample.jsonl"),
        help="Path to golden QA JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/evaluation_report.md"),
        help="Path to output Markdown report.",
    )
    args = parser.parse_args()

    if not args.golden.exists():
        print(f"Golden QA file not found: {args.golden}", file=sys.stderr)
        return 1

    golden_qas = load_golden_qa(args.golden)
    all_retrieved = [_mock_retrieve(qa.query) for qa in golden_qas]
    result = evaluate(golden_qas, all_retrieved)

    report = generate_report(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
