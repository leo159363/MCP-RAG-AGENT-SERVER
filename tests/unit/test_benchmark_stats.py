"""Unit tests for benchmark latency statistics.

Tests the pure ``compute_latency_stats`` function from
``scripts.benchmark_query``.  No real timing or external calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure scripts/ is importable
_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

from benchmark_query import (  # noqa: E402  # type: ignore[import-not-found,unused-ignore]
    LatencyStats,
    compute_latency_stats,
)

# ---------------------------------------------------------------------------
# compute_latency_stats
# ---------------------------------------------------------------------------


class TestComputeLatencyStats:
    """Tests for compute_latency_stats."""

    def test_single_value(self) -> None:
        """Single measurement: all stats equal that value."""
        stats = compute_latency_stats([42.0])
        assert stats.count == 1
        assert stats.min_ms == 42.0
        assert stats.mean_ms == 42.0
        assert stats.p50_ms == 42.0
        assert stats.p95_ms == 42.0
        assert stats.p99_ms == 42.0
        assert stats.max_ms == 42.0

    def test_two_values(self) -> None:
        """Two measurements: basic sanity."""
        stats = compute_latency_stats([10.0, 20.0])
        assert stats.count == 2
        assert stats.min_ms == 10.0
        assert stats.max_ms == 20.0
        assert stats.mean_ms == 15.0

    def test_p50_is_median(self) -> None:
        """P50 should equal the median."""
        stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
        assert stats.p50_ms == 30.0

    def test_p95_near_end(self) -> None:
        """P95 of 100 sorted values should be near the 95th."""
        latencies = list(range(1, 101))  # 1..100
        stats = compute_latency_stats(latencies)
        assert 94.0 <= stats.p95_ms <= 96.0

    def test_p99_near_end(self) -> None:
        """P99 of 100 sorted values should be near the 99th."""
        latencies = list(range(1, 101))
        stats = compute_latency_stats(latencies)
        assert 98.0 <= stats.p99_ms <= 99.5

    def test_identical_values(self) -> None:
        """All values identical: min == max == mean."""
        stats = compute_latency_stats([7.5, 7.5, 7.5, 7.5])
        assert stats.min_ms == 7.5
        assert stats.max_ms == 7.5
        assert stats.mean_ms == 7.5
        assert stats.p50_ms == 7.5

    def test_values_rounded_to_3_decimals(self) -> None:
        """Output values should be rounded to 3 decimal places."""
        stats = compute_latency_stats([1.23456, 2.34567, 3.45678])
        # After rounding to 3 decimals
        for val in [stats.min_ms, stats.mean_ms, stats.max_ms]:
            # Check that the value equals itself when rounded to 3 places
            assert val == round(val, 3)

    def test_count_matches_input_length(self) -> None:
        """count field matches len(input)."""
        for n in [1, 5, 10, 100]:
            stats = compute_latency_stats([1.0] * n)
            assert stats.count == n

    def test_empty_raises(self) -> None:
        """Empty input raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            compute_latency_stats([])


# ---------------------------------------------------------------------------
# LatencyStats dataclass
# ---------------------------------------------------------------------------


class TestLatencyStatsDataclass:
    """Tests for the LatencyStats dataclass."""

    def test_fields_are_float(self) -> None:
        """All numeric fields are floats."""
        stats = LatencyStats(
            count=10,
            min_ms=5.0,
            mean_ms=10.0,
            p50_ms=9.0,
            p95_ms=18.0,
            p99_ms=19.5,
            max_ms=20.0,
        )
        assert isinstance(stats.min_ms, float)
        assert isinstance(stats.mean_ms, float)
        assert isinstance(stats.p50_ms, float)
        assert isinstance(stats.p95_ms, float)
        assert isinstance(stats.p99_ms, float)
        assert isinstance(stats.max_ms, float)

    def test_count_is_int(self) -> None:
        """count field is an int."""
        stats = LatencyStats(
            count=10,
            min_ms=5.0,
            mean_ms=10.0,
            p50_ms=9.0,
            p95_ms=18.0,
            p99_ms=19.5,
            max_ms=20.0,
        )
        assert isinstance(stats.count, int)
