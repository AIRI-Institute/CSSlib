"""MCP stdio server exposing the CSSlib agent operations."""

from __future__ import annotations

from typing import Any

from csslib.agent.models import CSSGenerationRequest, CalculationRequest, DatasetRequest
from csslib.agent.tools import (
    build_dataset as build_dataset_impl,
    estimate_css_space as estimate_css_space_impl,
    generate_css as generate_css_impl,
    inspect_cif as inspect_cif_impl,
    plan_calculation as plan_calculation_impl,
    run_calculation as run_calculation_impl,
)


def create_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError('Install the agent extra with: pip install -e ".[agent]"') from exc

    server = FastMCP(
        "CSSlib Agent",
        instructions=(
            "Inspect and estimate before CSS generation. Never infer missing scientific parameters. "
            "Never request or accept passwords/private-key passphrases in chat; use SSH agent or the "
            "documented CSSLIB_* environment variables."
        ),
    )

    @server.tool()
    def inspect_cif(cif_path: str) -> dict[str, Any]:
        """Read a CIF summary without generating structures or writing files."""
        return inspect_cif_impl(cif_path)

    @server.tool()
    def estimate_css_space(request: CSSGenerationRequest) -> dict[str, Any]:
        """Validate all CSS parameters and estimate configurations/storage before generation."""
        return estimate_css_space_impl(request)

    @server.tool()
    def generate_css(
        request: CSSGenerationRequest,
        estimate_id: str,
        confirmed_large_space: bool = False,
    ) -> dict[str, Any]:
        """Generate CSS from an unchanged estimate; large spaces require explicit user confirmation."""
        return generate_css_impl(request, estimate_id, confirmed_large_space)

    @server.tool()
    def build_dataset(request: DatasetRequest) -> dict[str, Any]:
        """Filter/sample a CSS dataset and optionally append it to an existing dataset."""
        return build_dataset_impl(request)

    @server.tool()
    def plan_calculation(request: CalculationRequest) -> dict[str, Any]:
        """Validate a local/remote calculation without connecting or launching it."""
        return plan_calculation_impl(request)

    @server.tool()
    def run_calculation(
        request: CalculationRequest,
        plan_id: str,
        user_confirmed: bool,
    ) -> dict[str, Any]:
        """Launch a matching calculation plan after explicit user confirmation."""
        return run_calculation_impl(request, plan_id, user_confirmed)

    return server


def main() -> None:
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
