from __future__ import annotations

import tempfile
import unittest
import importlib.util
import hashlib
import itertools
import json
import sys
import time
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

from csslib.agent.models import CSSGenerationRequest, CalculationRequest, CommandRequest, RemoteTarget
from csslib.agent.mcp_server import create_server
from csslib.agent.tools import (
    ToolSafetyError,
    _estimate_payload,
    _enumerate_constrained_count_vectors,
    cancel_calculation,
    estimate_css_space,
    generate_css,
    resume_calculation,
    status_calculation,
)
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
        "constraint_mode": "none",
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

    def test_multiple_source_species_keep_all_atom_grids(self):
        substitutions = [
            {
                "source_species": "A",
                "target_species": "C",
                "min_percent": 0,
                "max_percent": 50,
                "step_percent": 50,
                "percentage_basis": "source_species",
            },
            {
                "source_species": "B",
                "target_species": "D",
                "min_percent": 0,
                "max_percent": 50,
                "step_percent": 50,
                "percentage_basis": "source_species",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request = CSSGenerationRequest.model_validate(_request(workdir, cif_path, substitutions))
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                result, internal = _estimate_payload(request)

        self.assertEqual(internal["allowed"], [[0, 2], [0, 1]])
        self.assertEqual(result["composition_vectors"], "4")
        self.assertEqual(result["raw_configurations_before_symmetry"], "21")

    def test_constraints_span_multiple_source_species(self):
        substitutions = [
            {
                "source_species": "A",
                "target_species": "C",
                "min_percent": 50,
                "max_percent": 50,
                "step_percent": 50,
                "percentage_basis": "source_species",
            },
            {
                "source_species": "B",
                "target_species": "D",
                "min_percent": 50,
                "max_percent": 50,
                "step_percent": 50,
                "percentage_basis": "source_species",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request = _request(workdir, cif_path, substitutions)
            request.update(
                {
                    "constraint_mode": "enforce",
                    "allowed_final_compositions": [{"A": 2, "B": 1, "C": 2, "D": 1}],
                }
            )
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                result = estimate_css_space(request)

        self.assertEqual(result["composition_vectors"], "1")
        self.assertEqual(result["raw_configurations_before_symmetry"], "12")

    def test_constrained_vector_limit_aborts_before_materializing_full_product(self):
        substitutions = [
            {
                "source_species": "A",
                "target_species": target,
                "min_percent": 0,
                "max_percent": 100,
                "step_percent": 25,
                "percentage_basis": "source_species",
            }
            for target in ("C", "D")
        ]
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request_data = _request(workdir, cif_path, substitutions)
            request_data.update(
                {
                    "constraint_mode": "enforce",
                    "allowed_final_compositions": [{"A": 4}],
                }
            )
            request = CSSGenerationRequest.model_validate(request_data)

        def guarded_product(*iterables):
            for index, value in enumerate(itertools.product(*iterables)):
                if index >= 6:
                    raise AssertionError("enumerator consumed beyond the configured materialization cap")
                yield value

        with patch("csslib.agent.tools.MAX_CONSTRAINED_COMPOSITION_VECTORS", 5):
            with patch("csslib.agent.tools.product", side_effect=guarded_product):
                with self.assertRaisesRegex(ToolSafetyError, "more than 5"):
                    _enumerate_constrained_count_vectors(
                        request,
                        [[0, 1, 2, 3], [0, 1, 2, 3]],
                        {"A": 100},
                    )

    def test_huge_supercell_is_rejected_before_combinatorics(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request = _request(workdir, cif_path)
            request["supercell"] = "1000001x1x1"
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                with patch("csslib.agent.tools.math.comb") as combination:
                    with self.assertRaisesRegex(ToolSafetyError, "safe exact planning is capped"):
                        estimate_css_space(request)
            combination.assert_not_called()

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

    def test_generate_requires_supercell_before_writing_agent_config(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request = _request(workdir, cif_path)
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                estimate = estimate_css_space(request)
                with patch("csslib.agent.tools.shutil.which", return_value=None):
                    with self.assertRaisesRegex(ToolSafetyError, "Supercell executable"):
                        generate_css(request, estimate_id=estimate["estimate_id"])
            self.assertFalse((workdir / ".csslib-agent").exists())

    def test_matching_acquisition_provenance_is_linked_to_estimate(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            cif_hash = hashlib.sha256(cif_path.read_bytes()).hexdigest()
            sidecar = cif_path.with_name(cif_path.name + ".provenance.json")
            sidecar.write_text(
                json.dumps(
                    {
                        "provider": "aflow",
                        "requested_identifier": "aflow:0000000000000001",
                        "resolved_identifier": "aflow:0000000000000001",
                        "retrieved_at": "2026-07-26T00:00:00+00:00",
                        "structure": {"cif_sha256": cif_hash},
                    }
                ),
                encoding="utf-8",
            )
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                result = estimate_css_space(_request(workdir, cif_path))

        self.assertEqual(result["acquisition_provenance"]["provider"], "aflow")
        self.assertEqual(result["acquisition_provenance"]["path"], str(sidecar.resolve()))

    def test_charge_balance_filters_compositions_and_raw_count(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request = _request(workdir, cif_path)
            request.update(
                {
                    "constraint_mode": "enforce",
                    "oxidation_states": {"A": 1, "B": 0, "C": -1},
                    "target_net_charge": 0,
                }
            )
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                result = estimate_css_space(request)

        self.assertEqual(result["composition_vectors"], "1")
        self.assertEqual(result["raw_configurations_before_symmetry"], "6")
        self.assertEqual(result["scientific_constraints"]["rejected_by_charge"], 2)

    def test_allowed_final_composition_is_exact_and_excludes_fictive_atoms(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request = _request(workdir, cif_path)
            request.update(
                {
                    "constraint_mode": "enforce",
                    "fictive_atoms": ["B"],
                    "allowed_final_compositions": [{"A": 3, "C": 1}],
                }
            )
            with patch("csslib.agent.tools._load_structure", return_value=_Structure()):
                result = estimate_css_space(request)

        self.assertEqual(result["composition_vectors"], "1")
        self.assertEqual(result["raw_configurations_before_symmetry"], "4")
        self.assertEqual(
            result["scientific_constraints"]["fictive_atoms_excluded_from_charge_and_composition"],
            ["B"],
        )


class AgentValidationTests(unittest.TestCase):
    def test_existing_example_configs_remain_valid(self):
        examples = Path(__file__).parent / "data"
        for path in examples.glob("*/config_*.json"):
            with self.subTest(path=path.name):
                Config.model_validate_json(path.read_bytes())

    def test_generation_request_requires_scientific_fields(self):
        with self.assertRaises(ValidationError):
            CSSGenerationRequest.model_validate({"cif_path": "x.cif"})

    def test_generation_request_requires_explicit_constraint_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            cif_path = workdir / "input.cif"
            cif_path.write_text("fake", encoding="utf-8")
            request = _request(workdir, cif_path)
            request.pop("constraint_mode")
            with self.assertRaisesRegex(ValidationError, "constraint_mode"):
                CSSGenerationRequest.model_validate(request)

    def test_remote_schema_accepts_env_reference_not_secret(self):
        target = RemoteTarget(
            server="cluster.example",
            username="user",
            auth_mode="password_env",
            password_env="CSSLIB_SSH_PASSWORD",
        )
        self.assertNotIn("password", target.model_dump())
        self.assertEqual(target.password_env, "CSSLIB_SSH_PASSWORD")

    def test_remote_auth_mode_cannot_silently_use_a_key_file(self):
        with self.assertRaisesRegex(ValidationError, "only valid with key_file"):
            RemoteTarget(
                server="cluster.example",
                username="user",
                auth_mode="ssh_agent",
                key_filename="private-key",
            )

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

    def test_command_binary_rejects_shell_globs_and_backslashes(self):
        for binary in ("vasp*", "pw?.x", "vasp[12]", "bin\\vasp", "~/vasp", "vasp#old"):
            with self.subTest(binary=binary):
                with self.assertRaisesRegex(ValidationError, "literal executable"):
                    CommandRequest(
                        launcher="mpi",
                        prefix="mpirun",
                        binary=binary,
                        cores_number=1,
                    )

    def test_potcar_map_cannot_escape_snapshotted_directory(self):
        with self.assertRaisesRegex(ValidationError, "inside potcar_dir"):
            CalculationRequest(
                engine="vasp",
                dataset_path="dataset.pkl.gz",
                execution_path="work",
                local_result_path="results",
                input_paths=["INCAR"],
                command={
                    "launcher": "mpi",
                    "binary": "vasp_std",
                    "cores_number": 1,
                },
                max_workers=1,
                target_mode="local",
                assemble_potcar=True,
                potcar_dir="potcars",
                potcar_map={"Pb": "../outside/POTCAR"},
            )

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "MCP agent extra is not installed")
    def test_mcp_registers_tools_without_direct_secret_fields(self):
        server = create_server()
        tools = server._tool_manager._tools
        self.assertEqual(
            set(tools),
            {
                "download_structure",
                "inspect_cif",
                "estimate_css_space",
                "generate_css",
                "build_dataset",
                "plan_calculation",
                "preflight_calculation",
                "run_calculation",
                "status_calculation",
                "cancel_calculation",
                "resume_calculation",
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


class _FakeCalculator:
    def __init__(self):
        self.cancelled = None
        self.resumed = None

    def status(self, refresh=True):
        return {"state": "CANCELLED", "refresh": refresh}

    def cancel(self, indices=None):
        self.cancelled = indices
        return {"state": "CANCELLED", "cancelled_indices": indices or [0]}

    def resume(self, **kwargs):
        self.resumed = kwargs


class AgentCalculationLifecycleTests(unittest.TestCase):
    def test_status_and_cancel_require_registered_plan_and_confirmation(self):
        calculator = _FakeCalculator()
        with patch.dict("csslib.agent.tools._ACTIVE_CALCULATORS", {"plan": calculator}, clear=True):
            self.assertEqual(status_calculation("plan", refresh=False)["state"], "CANCELLED")
            with self.assertRaisesRegex(ToolSafetyError, "confirmation"):
                cancel_calculation("plan", user_confirmed=False)
            result = cancel_calculation("plan", user_confirmed=True, indices=[0])
        self.assertEqual(result["cancelled_indices"], [0])
        self.assertEqual(calculator.cancelled, [0])

    def test_resume_requires_a_fresh_unconsumed_preflight(self):
        calculator = _FakeCalculator()
        preflights = {
            "fresh": {
                "plan_id": "plan",
                "ready": True,
                "created_monotonic": time.monotonic(),
                "request": None,
                "plan": None,
                "internal": None,
            }
        }
        with patch.dict("csslib.agent.tools._ACTIVE_CALCULATORS", {"plan": calculator}, clear=True):
            with patch.dict("csslib.agent.tools._PREFLIGHTS", preflights, clear=True):
                with patch(
                    "csslib.agent.tools._calculation_preflight",
                    return_value={"ready": True, "fatal_errors": []},
                ):
                    result = resume_calculation(
                        "plan",
                        "fresh",
                        user_confirmed=True,
                        indices=[0],
                        retry_failed=True,
                    )
                    with self.assertRaisesRegex(ToolSafetyError, "already used"):
                        resume_calculation("plan", "fresh", user_confirmed=True)
        self.assertEqual(result["state"], "CANCELLED")
        self.assertEqual(calculator.resumed["indices"], [0])


if __name__ == "__main__":
    unittest.main()
