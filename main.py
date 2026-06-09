"""
Modular RAG MCP Server - Main Entry Point

This is the entry point for the MCP Server. It initializes the configuration,
sets up logging (all logs go to stderr to keep stdout clean for MCP protocol),
and starts the MCP server via stdio transport.

Usage::

    python main.py
    # or, via installed console script:
    mcp-server
"""

import sys
from pathlib import Path

from src.core.settings import SettingsError, load_settings
from src.mcp_server.server import run_stdio_server
from src.observability.logger import get_logger


def main() -> int:
    """Main entry point for the MCP Server.

    Returns:
        Exit code:
        - 0: Server ran and shut down cleanly.
        - 1: Configuration could not be loaded (config file missing or invalid).
        - 2: Server failed to start (unhandled exception during startup).
    """
    settings_path = Path("config/settings.yaml")
    try:
        settings = load_settings(settings_path)
    except SettingsError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    logger = get_logger(log_level=settings.observability.log_level)
    logger.info("Settings loaded successfully.")
    logger.info("Starting MCP server (stdio transport).")

    try:
        exit_code: int = run_stdio_server()
        return exit_code
    except Exception as exc:
        logger.exception("Server startup failed: %s", exc)
        print(f"Server error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
