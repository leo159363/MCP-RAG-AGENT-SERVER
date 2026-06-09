"""Unit tests for retrieval evaluation metrics.

Tests the pure metric functions from ``scripts.evaluate_retrieval``.
No real LLM, Embedding, or VectorStore calls.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

# Ensure scripts/ is importable
_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

from evaluate_retrieval import (  # noqa: E402  # type: ignore[import-not-found,unused-ignore]
    GoldenQA,
    _dcg,
    _idcg,
    compute_hit_rate,
    compute_mrr,
    compute_ndcg,
    evaluate,
)

# ---------------------------------------------------------------------------
# DCG / IDCG
# ---------------------------------------------------------------------------


class TestDCG:
    """Tests for _dcg and _idcg helper functions."""

    def test_dcg_all_relevant(self) -> None:
        """DCG with all relevant documents."""
        relevance = [1.0, 1.0, 1.0]
        score = _dcg(relevance, k=3)
        expected = (1 / math.log2(2)) + (1 / math.log2(3)) + (1 / math.log2(4))
        assert score == pytest.approx(expected)

    def test_dcg_none_relevant(self) -> None:
        """DCG with no relevant documents."""
        score = _dcg([0.0, 0.0, 0.0], k=3)
        assert score == 0.0

    def test_dcg_k_smaller_than_list(self) -> None:
        """DCG with k smaller than list length."""
        relevance = [1.0, 0.0, 1.0]
        score = _dcg(relevance, k=1)
        # Only first position: (2^1 - 1) / log2(2) = 1 / 1 = 1.0
        assert score == pytest.approx(1.0)

    def test_dcg_k_larger_than_list(self) -> None:
        """DCG with k larger than list length — pads with zero relevance."""
        score = _dcg([1.0], k=3)
        # Only one relevant at position 1, then implicit zeros
        assert score == pytest.approx(1.0 / math.log2(2))

    def test_idcg_basic(self) -> None:
        """IDCG with 2 relevant out of k=5."""
        score = _idcg(num_relevant=2, k=5)
        # Ideal ranking: [1, 1, 0, 0, 0]
        expected = (1 / math.log2(2)) + (1 / math.log2(3))
        assert score == pytest.approx(expected)

    def test_idcg_more_relevant_than_k(self) -> None:
        """IDCG when num_relevant > k."""
        score = _idcg(num_relevant=5, k=2)
        # First 2 positions are 1.0
        expected = (1 / math.log2(2)) + (1 / math.log2(3))
        assert score == pytest.approx(expected)


# ---------------------------------------------------------------------------
# HitRate
# ---------------------------------------------------------------------------


class TestHitRate:
    """Tests for compute_hit_rate."""

    def test_hit_rate_perfect(self) -> None:
        """HitRate = 1.0 when all queries get a hit."""
        retrieved = [["a", "b"], ["c", "d"]]
        relevant = [["a"], ["c"]]
        assert compute_hit_rate(retrieved, relevant, k=1) == 1.0

    def test_hit_rate_zero(self) -> None:
        """HitRate = 0.0 when no query gets a hit."""
        retrieved = [["a", "b"], ["c", "d"]]
        relevant = [["x"], ["y"]]
        assert compute_hit_rate(retrieved, relevant, k=5) == 0.0

    def test_hit_rate_partial(self) -> None:
        """HitRate = 0.5 when half the queries hit."""
        retrieved = [["a", "b"], ["c", "d"]]
        relevant = [["a"], ["x"]]
        assert compute_hit_rate(retrieved, relevant, k=1) == 0.5

    def test_hit_rate_k5_finds_later_results(self) -> None:
        """HitRate@5 should catch results that HitRate@1 misses."""
        retrieved = [["x", "y", "z", "w", "a"]]
        relevant = [["a"]]
        assert compute_hit_rate(retrieved, relevant, k=1) == 0.0
        assert compute_hit_rate(retrieved, relevant, k=5) == 1.0

    def test_hit_rate_empty(self) -> None:
        """Empty input returns 0.0."""
        assert compute_hit_rate([], [], k=5) == 0.0


# ---------------------------------------------------------------------------
# MRR
# ---------------------------------------------------------------------------


class TestMRR:
    """Tests for compute_mrr."""

    def test_mrr_first_position(self) -> None:
        """RR = 1.0 when first result is relevant."""
        retrieved = [["a", "b", "c"]]
        relevant = [["a"]]
        assert compute_mrr(retrieved, relevant) == 1.0

    def test_mrr_third_position(self) -> None:
        """RR = 1/3 when third result is relevant."""
        retrieved = [["x", "y", "a"]]
        relevant = [["a"]]
        assert compute_mrr(retrieved, relevant) == pytest.approx(1.0 / 3)

    def test_mrr_not_found(self) -> None:
        """RR = 0.0 when no relevant result is found."""
        retrieved = [["x", "y", "z"]]
        relevant = [["a"]]
        assert compute_mrr(retrieved, relevant) == 0.0

    def test_mrr_mean_across_queries(self) -> None:
        """MRR averages across multiple queries."""
        retrieved = [["a"], ["x", "b"]]
        relevant = [["a"], ["b"]]
        # Q1: RR=1.0, Q2: RR=1/2 → MRR = (1.0 + 0.5)/2 = 0.75
        assert compute_mrr(retrieved, relevant) == 0.75

    def test_mrr_empty(self) -> None:
        """Empty input returns 0.0."""
        assert compute_mrr([], []) == 0.0


# ---------------------------------------------------------------------------
# NDCG
# ---------------------------------------------------------------------------


class TestNDCG:
    """Tests for compute_ndcg."""

    def test_ndcg_perfect(self) -> None:
        """NDCG = 1.0 when all relevant ranked first."""
        retrieved = [["a", "b", "c"]]
        relevant = [["a", "b"]]
        assert compute_ndcg(retrieved, relevant, k=3) == pytest.approx(1.0)

    def test_ndcg_suboptimal(self) -> None:
        """NDCG < 1.0 when relevant documents are ranked lower."""
        retrieved = [["x", "a", "b"]]
        relevant = [["a", "b"]]
        ndcg = compute_ndcg(retrieved, relevant, k=3)
        assert 0.0 < ndcg < 1.0

    def test_ndcg_zero(self) -> None:
        """NDCG = 0.0 when no relevant found."""
        retrieved = [["x", "y", "z"]]
        relevant = [["a"]]
        assert compute_ndcg(retrieved, relevant, k=3) == 0.0

    def test_ndcg_empty(self) -> None:
        """Empty input returns 0.0."""
        assert compute_ndcg([], [], k=5) == 0.0


# ---------------------------------------------------------------------------
# evaluate() — integration of all metrics
# ---------------------------------------------------------------------------


class TestEvaluate:
    """Integration tests for the top-level evaluate() function."""

    def test_evaluate_returns_all_metrics(self) -> None:
        """evaluate() returns a result with all four metrics populated."""
        golden = [
            GoldenQA(query_id="q1", query="test", relevant_chunk_ids=["a", "b"]),
            GoldenQA(query_id="q2", query="test", relevant_chunk_ids=["c"]),
        ]
        retrieved = [["a", "x", "y"], ["z", "c"]]
        result = evaluate(golden, retrieved)

        assert result.num_queries == 2
        assert 0.0 <= result.hit_rate_1 <= 1.0
        assert 0.0 <= result.hit_rate_5 <= 1.0
        assert 0.0 <= result.mrr <= 1.0
        assert 0.0 <= result.ndcg_5 <= 1.0

    def test_evaluate_perfect_scenario(self) -> None:
        """All metrics = 1.0 when retrieval is perfect."""
        golden = [
            GoldenQA(query_id="q1", query="test", relevant_chunk_ids=["a"]),
            GoldenQA(query_id="q2", query="test", relevant_chunk_ids=["b"]),
        ]
        retrieved = [["a"], ["b"]]
        result = evaluate(golden, retrieved)

        assert result.hit_rate_1 == 1.0
        assert result.hit_rate_5 == 1.0
        assert result.mrr == 1.0
        assert result.ndcg_5 == 1.0
