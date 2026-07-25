"""Project-local launcher for the CSSlib MCP server."""

from pathlib import Path
import sys


PROJECT_SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(PROJECT_SRC))

from csslib.agent.mcp_server import main  # noqa: E402


if __name__ == "__main__":
    main()
