"""MCP stdio server exposing the CSSlib agent operations."""

from __future__ import annotations

from typing import Any

from csslib.agent.models import (
    CSSGenerationRequest,
    CalculationRequest,
    DatasetRequest,
    StructureDownloadRequest,
)
from csslib.agent.tools import (
    build_dataset as build_dataset_impl,
    cancel_calculation as cancel_calculation_impl,
    download_structure as download_structure_impl,
    estimate_css_space as estimate_css_space_impl,
    generate_css as generate_css_impl,
    inspect_cif as inspect_cif_impl,
    plan_calculation as plan_calculation_impl,
    preflight_calculation as preflight_calculation_impl,
    resume_calculation as resume_calculation_impl,
    run_calculation as run_calculation_impl,
    status_calculation as status_calculation_impl,
)


def create_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError('Install the agent extra with: pip install -e ".[agent]"') from exc

    server = FastMCP(
        "CSSlib Agent",
        instructions=(
            "Download only by provider identifier, then inspect and estimate before CSS generation. "
            "Never infer missing scientific parameters, oxidation states, charge targets or allowed compositions. "
            "Run calculation preflight before launch and use status/cancel/resume for its lifecycle. "
            "Never request or accept passwords/private-key passphrases in chat; use SSH agent or the "
            "documented MP_API_KEY/CSSLIB_* environment variables outside chat."
        ),
    )

    @server.tool()
    def download_structure(request: StructureDownloadRequest) -> dict[str, Any]:
        """Download one MP/AFLOW structure with a content-addressed cache and provenance sidecar."""
        return download_structure_impl(request)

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
    def preflight_calculation(request: CalculationRequest, plan_id: str) -> dict[str, Any]:
        """Check live disk, quota, executable and scheduler availability without launching a job."""
        return preflight_calculation_impl(request, plan_id)

    @server.tool()
    def run_calculation(
        request: CalculationRequest,
        plan_id: str,
        preflight_id: str,
        user_confirmed: bool,
    ) -> dict[str, Any]:
        """Launch a matching calculation plan after explicit user confirmation."""
        return run_calculation_impl(request, plan_id, preflight_id, user_confirmed)

    @server.tool()
    def status_calculation(plan_id: str, refresh: bool = True) -> dict[str, Any]:
        """Read progress, per-state counts, active jobs and persisted state path."""
        return status_calculation_impl(plan_id, refresh)

    @server.tool()
    def cancel_calculation(
        plan_id: str,
        user_confirmed: bool,
        indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Cancel selected/all unfinished calculations after explicit confirmation."""
        return cancel_calculation_impl(plan_id, user_confirmed, indices)

    @server.tool()
    def resume_calculation(
        plan_id: str,
        preflight_id: str,
        user_confirmed: bool,
        indices: list[int] | None = None,
        retry_failed: bool = False,
    ) -> dict[str, Any]:
        """Resume cancelled jobs after a fresh preflight and explicit confirmation."""
        return resume_calculation_impl(
            plan_id,
            preflight_id,
            user_confirmed,
            indices,
            retry_failed,
        )

    return server


def main() -> None:
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
