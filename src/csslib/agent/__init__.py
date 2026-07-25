"""Safe, structured entry points intended for agent tool calls."""

from csslib.agent.models import (
    CSSGenerationRequest,
    CalculationRequest,
    DatasetRequest,
    StructureDownloadRequest,
    SubstitutionRequest,
)
from csslib.agent.tools import (
    build_dataset,
    cancel_calculation,
    download_structure,
    estimate_css_space,
    generate_css,
    inspect_cif,
    plan_calculation,
    preflight_calculation,
    resume_calculation,
    run_calculation,
    status_calculation,
)

__all__ = [
    "CSSGenerationRequest",
    "CalculationRequest",
    "DatasetRequest",
    "StructureDownloadRequest",
    "SubstitutionRequest",
    "build_dataset",
    "cancel_calculation",
    "download_structure",
    "estimate_css_space",
    "generate_css",
    "inspect_cif",
    "plan_calculation",
    "preflight_calculation",
    "resume_calculation",
    "run_calculation",
    "status_calculation",
]
