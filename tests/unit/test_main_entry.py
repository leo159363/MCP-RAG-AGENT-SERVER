"""Unit tests for main.py entry point.

These tests use mocks to avoid launching a real MCP server.
Patches are applied on the **source** modules (:mod:`src.core.settings`,
:mod:`src.mcp_server.server`, :mod:`src.observability.logger`) so that when
``main`` is freshly imported the patched objects are already in place.
"""

from __future__ import annotations

import sys
from io import StringIO
from unittest import mock

import pytest

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fresh_main():
    """Remove *main* from sys.modules and import it afresh."""
    sys.modules.pop("main", None)
    import main  # type: ignore[import-not-found,unused-ignore]

    return main


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_logger() -> mock.MagicMock:
    """Return a mock logger with a working ``exception`` method."""
    return mock.MagicMock()


@pytest.fixture
def mock_settings() -> mock.MagicMock:
    """Return a mock Settings dataclass-like object."""
    s = mock.MagicMock()
    s.observability.log_level = "INFO"
    return s


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


class TestMainEntrySuccess:
    """Happy path: config loads, server starts, server returns 0."""

    def test_loads_settings_and_starts_server(
        self, mock_settings: mock.MagicMock
    ) -> None:
        """main() calls load_settings, get_logger, and run_stdio_server."""
        with mock.patch(
            "src.core.settings.load_settings", return_value=mock_settings
        ), mock.patch("src.mcp_server.server.run_stdio_server", return_value=0), mock.patch(
            "src.observability.logger.get_logger", return_value=mock.MagicMock()
        ):
            main = _fresh_main()
            exit_code = main.main()
            assert exit_code == 0

    def test_run_stdio_server_is_called(self, mock_settings: mock.MagicMock) -> None:
        """run_stdio_server is invoked exactly once on success."""
        with mock.patch(
            "src.core.settings.load_settings", return_value=mock_settings
        ), mock.patch(
            "src.mcp_server.server.run_stdio_server", return_value=0
        ) as mock_run, mock.patch(
            "src.observability.logger.get_logger", return_value=mock.MagicMock()
        ):
            main = _fresh_main()
            main.main()
            mock_run.assert_called_once()


# ---------------------------------------------------------------------------
# Config error  →  exit code 1
# ---------------------------------------------------------------------------


class TestMainEntryConfigError:
    """Config error path: load_settings raises SettingsError → exit 1."""

    def test_returns_1_on_config_error(self) -> None:
        """When load_settings raises SettingsError, main() returns 1."""
        from src.core.settings import SettingsError

        with mock.patch(
            "src.core.settings.load_settings", side_effect=SettingsError("bad yaml")
        ), mock.patch("src.mcp_server.server.run_stdio_server") as mock_run, mock.patch(
            "src.observability.logger.get_logger"
        ) as mock_log:
            main = _fresh_main()
            exit_code = main.main()
            assert exit_code == 1
            mock_log.assert_not_called()
            mock_run.assert_not_called()

    def test_config_error_prints_to_stderr(self) -> None:
        """Config error message goes to stderr, never stdout."""
        from src.core.settings import SettingsError

        with mock.patch(
            "src.core.settings.load_settings", side_effect=SettingsError("bad config")
        ), mock.patch("src.mcp_server.server.run_stdio_server"), mock.patch(
            "src.observability.logger.get_logger"
        ):
            main = _fresh_main()

            captured_stdout = StringIO()
            captured_stderr = StringIO()
            with mock.patch("sys.stdout", captured_stdout), mock.patch(
                "sys.stderr", captured_stderr
            ):
                main.main()

            assert captured_stdout.getvalue() == ""
            assert "bad config" in captured_stderr.getvalue()


# ---------------------------------------------------------------------------
# Server exception  →  exit code 2
# ---------------------------------------------------------------------------


class TestMainEntryServerError:
    """Server error path: run_stdio_server raises exception → exit 2."""

    def test_returns_2_on_server_exception(self, mock_settings: mock.MagicMock) -> None:
        """When run_stdio_server raises RuntimeError, main() returns 2."""
        with mock.patch(
            "src.core.settings.load_settings", return_value=mock_settings
        ), mock.patch(
            "src.mcp_server.server.run_stdio_server",
            side_effect=RuntimeError("boom"),
        ), mock.patch(
            "src.observability.logger.get_logger", return_value=mock.MagicMock()
        ) as mock_log:
            main = _fresh_main()
            exit_code = main.main()
            assert exit_code == 2
            mock_log.return_value.exception.assert_called_once()

    def test_server_error_prints_to_stderr(self, mock_settings: mock.MagicMock) -> None:
        """Server error message goes to stderr, never stdout."""
        with mock.patch(
            "src.core.settings.load_settings", return_value=mock_settings
        ), mock.patch(
            "src.mcp_server.server.run_stdio_server",
            side_effect=RuntimeError("boom"),
        ), mock.patch(
            "src.observability.logger.get_logger", return_value=mock.MagicMock()
        ):
            main = _fresh_main()

            captured_stdout = StringIO()
            captured_stderr = StringIO()
            with mock.patch("sys.stdout", captured_stdout), mock.patch(
                "sys.stderr", captured_stderr
            ):
                main.main()

            assert captured_stdout.getvalue() == ""
            assert "Server error" in captured_stderr.getvalue() or "boom" in captured_stderr.getvalue()


# ---------------------------------------------------------------------------
# stdout cleanliness
# ---------------------------------------------------------------------------


class TestStdoutCleanliness:
    """stdout must stay clean — no ordinary log messages on the protocol stream."""

    def test_stdout_is_clean_on_success(self, mock_settings: mock.MagicMock) -> None:
        """No output on stdout during a successful run."""
        with mock.patch(
            "src.core.settings.load_settings", return_value=mock_settings
        ), mock.patch("src.mcp_server.server.run_stdio_server", return_value=0), mock.patch(
            "src.observability.logger.get_logger", return_value=mock.MagicMock()
        ):
            main = _fresh_main()

            captured_stdout = StringIO()
            with mock.patch("sys.stdout", captured_stdout):
                main.main()

            assert captured_stdout.getvalue() == ""

    def test_stdout_is_clean_on_config_error(self) -> None:
        """No output on stdout during a config error."""
        from src.core.settings import SettingsError

        with mock.patch(
            "src.core.settings.load_settings", side_effect=SettingsError("bad")
        ), mock.patch("src.mcp_server.server.run_stdio_server"), mock.patch(
            "src.observability.logger.get_logger"
        ):
            main = _fresh_main()

            captured_stdout = StringIO()
            with mock.patch("sys.stdout", captured_stdout):
                main.main()

            assert captured_stdout.getvalue() == ""

    def test_stdout_is_clean_on_server_error(self, mock_settings: mock.MagicMock) -> None:
        """No output on stdout during a server error."""
        with mock.patch(
            "src.core.settings.load_settings", return_value=mock_settings
        ), mock.patch(
            "src.mcp_server.server.run_stdio_server",
            side_effect=RuntimeError("boom"),
        ), mock.patch(
            "src.observability.logger.get_logger", return_value=mock.MagicMock()
        ):
            main = _fresh_main()

            captured_stdout = StringIO()
            with mock.patch("sys.stdout", captured_stdout):
                main.main()

            assert captured_stdout.getvalue() == ""
