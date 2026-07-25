"""Safe, structured entry points intended for agent tool calls."""

from csslib.agent.models import (
    CSSGenerationRequest,
    CalculationRequest,
    DatasetRequest,
    SubstitutionRequest,
)
from csslib.agent.tools import (
    build_dataset,
    estimate_css_space,
    generate_css,
    inspect_cif,
    plan_calculation,
    run_calculation,
)

__all__ = [
    "CSSGenerationRequest",
    "CalculationRequest",
    "DatasetRequest",
    "SubstitutionRequest",
    "build_dataset",
    "estimate_css_space",
    "generate_css",
    "inspect_cif",
    "plan_calculation",
    "run_calculation",
]
