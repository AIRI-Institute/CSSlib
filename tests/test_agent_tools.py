from __future__ import annotations

import tempfile
import unittest
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

# Keep these focused unit tests independent from optional/heavy runtime
# imports performed by csslib.__init__. Integration tests use the installed
# package and real pymatgen structures.
if importlib.util.find_spec("pymatgen") is None and "csslib" not in sys.modules:
    package = types.ModuleType("csslib")
    package.__path__ = [str(_SRC / "csslib")]
    sys.modules["csslib"] = package

from csslib.agent.models import CSSGenerationRequest, RemoteTarget
from csslib.agent.mcp_server import create_server
from csslib.agent.tools import ToolSafetyError, estimate_css_space, generate_css
from csslib.config import Config, Substitution

_CMD_SPEC = importlib.util.spec_from_file_location(
    "csslib_cmd_for_test", _SRC / "csslib" / "tools" / "calculations" / "cmd.py"
)
assert _CMD_SPEC is not None and _CMD_SPEC.loader is not None
_CMD_MODULE = importlib.util.module_from_spec(_CMD_SPEC)
sys.modules[_CMD_SPEC.name] = _CMD_MODULE
_CMD_SPEC.loader.exec_module(_CMD_MODULE)
MPI = _CMD_MODULE.MPI


class _Specie:
    def __init__(self, symbol: str):
        self.symbol = symbol


class _Site:
    def __init__(self, symbol: str):
        self.specie = _Specie(symbol)


class _Composition:
    reduced_formula = "A2B"


class _Structure:
    is_ordered = True
    composition = _Composition()

    def __init__(self):
        self.sites = [_Site("A"), _Site("A"), _Site("B")]

    def __len__(self):
        return len(self.sites)


def _request(workdir: Path, cif_path: Path, substitutions: list[dict] | None = None) -> dict:
    return {
        "workdir": str(workdir),
        "cif_path": str(cif_path),
        "result_name": "test-space",
        "supercell": "2x1x1",
        "substitutions": substitutions or [
            {
                "source_species": "A",
                "target_species": "C",
                "min_percent": 0,
                "max_percent": 50,
                "step_percent": 25,
                "percentage_basis": "source_species",
            }
        ],
        "fictive_atoms": [],
        "symmetry_tolerance": 0.7,
        "num_workers": 2,
    }


class AgentEstimateTests(unittest.TestCase):
    def test_source_percentage_grid_and_exact_raw_count(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                result = estimate_css_space(_request(workdir, cif_path))

        detail = result["substitutions"][0]
        self.assertEqual(detail["allowed_atom_counts"], [0, 1, 2])
        self.assertEqual(result["composition_vectors"], "3")
        self.assertEqual(result["raw_configurations_before_symmetry"], "11")

    def test_multiple_targets_share_source_capacity(self):
        substitutions = [
            {
                "source_species": "A",
                "target_species": target,
                "min_percent": 0,
                "max_percent": 50,
                "step_percent": 50,
                "percentage_basis": "source_species",
            }
            for target in ("C", "D")
        ]
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                result = estimate_css_space(_request(workdir, cif_path, substitutions))

        self.assertEqual(result["composition_vectors"], "4")
        self.assertEqual(result["raw_configurations_before_symmetry"], "19")

    def test_generate_rejects_stale_estimate_before_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request = _request(workdir, cif_path)
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                with self.assertRaisesRegex(ToolSafetyError, "stale"):
                    generate_css(request, estimate_id="wrong")
            self.assertFalse((workdir / ".csslib-agent").exists())


class AgentValidationTests(unittest.TestCase):
    def test_existing_example_configs_remain_valid(self):
        examples = Path(__file__).parent / "data"
        for path in examples.glob("*/config_*.json"):
            with self.subTest(path=path.name):
                Config.model_validate_json(path.read_bytes())

    def test_generation_request_requires_scientific_fields(self):
        with self.assertRaises(ValidationError):
            CSSGenerationRequest.model_validate({"cif_path": "x.cif"})

    def test_remote_schema_accepts_env_reference_not_secret(self):
        target = RemoteTarget(
            server="cluster.example",
            username="user",
            auth_mode="password_env",
            password_env="CSSLIB_SSH_PASSWORD",
        )
        self.assertNotIn("password", target.model_dump())
        self.assertEqual(target.password_env, "CSSLIB_SSH_PASSWORD")

    def test_internal_atom_grid_is_sorted_and_unique(self):
        substitution = Substitution(
            specie_to_substitute="A",
            substitute_with="B",
            substitution_low_limit=0,
            substitution_high_limit=0.5,
            substitution_allowed_natoms=[2, 0, 2, 1],
        )
        self.assertEqual(substitution.substitution_allowed_natoms, [0, 1, 2])

    def test_mpi_command_contains_binary_when_cores_are_set(self):
        command = MPI(prefix="mpirun", cores_number=8, binary="vasp_std")
        self.assertEqual(command.get_cmd(), "mpirun -np 8 vasp_std")

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "MCP agent extra is not installed")
    def test_mcp_registers_tools_without_direct_secret_fields(self):
        server = create_server()
        tools = server._tool_manager._tools
        self.assertEqual(
            set(tools),
            {
                "inspect_cif",
                "estimate_css_space",
                "generate_css",
                "build_dataset",
                "plan_calculation",
                "run_calculation",
            },
        )

        property_names: set[str] = set()

        def collect_properties(value):
            if isinstance(value, dict):
                properties = value.get("properties")
                if isinstance(properties, dict):
                    property_names.update(properties)
                for child in value.values():
                    collect_properties(child)
            elif isinstance(value, list):
                for child in value:
                    collect_properties(child)

        for tool in tools.values():
            collect_properties(tool.parameters)
        self.assertTrue({"password", "passphrase", "pkey"}.isdisjoint(property_names))


if __name__ == "__main__":
    unittest.main()
