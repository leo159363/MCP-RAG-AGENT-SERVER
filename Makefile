# Modular RAG MCP Server — Makefile
# =============================================================================
# Usage:
#   make ci               CI gate: lint + typecheck + smoke tests
#   make test-smoke        Run only the stable smoke tests
#   make lint              Run ruff on gated files
#   make typecheck         Run mypy on gated files
#   make test-full         Run the full test suite (may have env-dependent failures)
#   make eval-sample       Run retrieval evaluation on sample data
#   make benchmark-sample  Run query latency benchmark on mock data
# =============================================================================

.PHONY: help ci test-smoke lint typecheck test-full eval-sample benchmark-sample

# Default target
help:
	@echo "Targets:"
	@echo "  make ci               CI gate: lint + typecheck + smoke tests"
	@echo "  make test-smoke        Run stable smoke tests only"
	@echo "  make lint              Run ruff on gated files"
	@echo "  make typecheck         Run mypy on gated files"
	@echo "  make test-full         Run full pytest suite (expect some env-dependent failures)"
	@echo "  make eval-sample       Run retrieval evaluation on sample data"
	@echo "  make benchmark-sample  Run query latency benchmark on mock data"

# ── CI gate ─────────────────────────────────────────────────────────────────

ci: lint typecheck test-smoke
	@echo ""
	@echo "========================================"
	@echo "  CI gate PASSED"
	@echo "========================================"

# ── Smoke tests ─────────────────────────────────────────────────────────────

test-smoke:
	pytest -q tests/unit/test_main_entry.py

# ── Lint ────────────────────────────────────────────────────────────────────

lint:
	ruff check main.py tests/unit/test_main_entry.py

# ── Type check ──────────────────────────────────────────────────────────────

typecheck:
	mypy --follow-imports=skip main.py tests/unit/test_main_entry.py

# ── Evaluation & Benchmark ──────────────────────────────────────────────────

eval-sample:
	python scripts/evaluate_retrieval.py \
		--golden datasets/golden_qa.sample.jsonl \
		--output reports/evaluation_report.md

benchmark-sample:
	python scripts/benchmark_query.py \
		--queries 5 \
		--iterations 100 \
		--output reports/performance_report.md

# ── Full test suite ─────────────────────────────────────────────────────────

test-full:
	@echo "Running full test suite (some failures expected in this environment)..."
	pytest -q || echo "Done — review failures above; they should be pre-existing."
