from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))
if importlib.util.find_spec("pymatgen") is None and "csslib" not in sys.modules:
    package = types.ModuleType("csslib")
    package.__path__ = [str(_SRC / "csslib")]
    sys.modules["csslib"] = package

from csslib.agent.models import CalculationRequest
from csslib.agent.tools import (
    ToolSafetyError,
    _calculation_plan,
    _dataset_snapshot,
    _local_disk_check,
    _local_executable_checks,
    _required_executables,
    _remote_quota_check,
    preflight_calculation,
)


def _request() -> CalculationRequest:
    return CalculationRequest(
        engine="vasp",
        dataset_path="dataset.pkl.gz",
        execution_path="calculations",
        local_result_path="results",
        input_paths=["inputs"],
        command={
            "launcher": "mpi",
            "prefix": "mpirun",
            "binary": "vasp_std",
            "cores_number": 4,
        },
        max_workers=2,
        target_mode="local",
    )


class AgentPreflightTests(unittest.TestCase):
    def test_stale_plan_is_rejected_before_live_probes(self):
        with patch(
            "csslib.agent.tools._calculation_plan",
            return_value=({"plan_id": "current"}, {}),
        ):
            with patch("csslib.agent.tools._calculation_preflight") as probe:
                with self.assertRaisesRegex(ToolSafetyError, "stale"):
                    preflight_calculation(_request(), "old")
        probe.assert_not_called()

    def test_successful_preflight_issues_a_registered_id(self):
        result = {"ready": True, "checked_at": "2026-07-26T00:00:00+00:00", "checks": []}
        with patch(
            "csslib.agent.tools._calculation_plan",
            return_value=({"plan_id": "plan"}, {}),
        ):
            with patch("csslib.agent.tools._calculation_preflight", return_value=result.copy()):
                with patch.dict("csslib.agent.tools._PREFLIGHTS", {}, clear=True):
                    output = preflight_calculation(_request(), "plan")
                    self.assertTrue(output["preflight_id"])
                    from csslib.agent import tools

                    self.assertTrue(tools._PREFLIGHTS[output["preflight_id"]]["ready"])

    def test_local_disk_reserve_and_exact_executables_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("csslib.agent.tools.shutil.disk_usage") as disk_usage:
                disk_usage.return_value = types.SimpleNamespace(free=512)
                check = _local_disk_check("disk", directory, minimum_bytes=1024)
        self.assertEqual(check["status"], "failed")

        with patch("csslib.agent.tools.shutil.which", return_value=None):
            checks = _local_executable_checks(_request())
        self.assertEqual({item["name"] for item in checks}, {"executable:mpirun", "executable:vasp_std"})
        self.assertTrue(all(item["status"] == "failed" for item in checks))

    def test_slurm_preflight_includes_lifecycle_inspection_commands(self):
        payload = _request().model_dump(mode="json")
        payload["command"] = {
            "launcher": "slurm",
            "prefix": "sbatch",
            "mpi_prefix": "mpirun",
            "binary": "vasp_std",
            "partition": "debug",
            "nodes": 1,
            "ntasks": 1,
            "cpu_per_task": 1,
            "time_limit": "00:05:00",
        }
        request = CalculationRequest.model_validate(payload)
        required = set(_required_executables(request))
        self.assertTrue({"sbatch", "squeue", "sacct", "sacctmgr", "scontrol", "sinfo", "scancel"} <= required)

    def test_quota_unknown_warns_but_explicit_exhaustion_fails(self):
        with patch("csslib.agent.tools._remote_exec", return_value=("", "", 1)):
            unknown = _remote_quota_check(object(), minimum_bytes=1024)
        self.assertEqual(unknown["status"], "unknown")

        responses = [
            ("/usr/bin/quota", "", 0),
            ("/dev/home 200 250 200 0 0 0", "", 0),
        ]
        with patch("csslib.agent.tools._remote_exec", side_effect=responses):
            exhausted = _remote_quota_check(object(), minimum_bytes=1)
        self.assertEqual(exhausted["status"], "failed")
        self.assertEqual(exhausted["available_bytes"], 0)

    def test_plan_fingerprint_hashes_input_content_not_only_path_or_mtime(self):
        dataset = Path(__file__).parent / "calculated.pkl.gz"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_file = root / "INCAR"
            input_file.write_text("AAA", encoding="utf-8")
            request = _request().model_copy(
                update={
                    "dataset_path": str(dataset),
                    "input_paths": [str(input_file)],
                    "execution_path": str(root / "work"),
                    "local_result_path": str(root / "results"),
                }
            )
            first, _ = _calculation_plan(request)
            timestamp = input_file.stat().st_mtime_ns
            input_file.write_text("BBB", encoding="utf-8")
            os.utime(input_file, ns=(timestamp, timestamp))
            second, _ = _calculation_plan(request)

        self.assertNotEqual(first["plan_id"], second["plan_id"])
        self.assertNotEqual(
            first["input_snapshots"][0]["sha256"],
            second["input_snapshots"][0]["sha256"],
        )

    def test_dataset_snapshot_hash_detects_same_size_same_mtime_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.pkl.gz"
            path.write_bytes(b"abcdef")
            first = _dataset_snapshot(path)
            timestamp = path.stat().st_mtime_ns
            path.write_bytes(b"abcdeg")
            os.utime(path, ns=(timestamp, timestamp))
            second = _dataset_snapshot(path)

        self.assertEqual(first["size"], second["size"])
        self.assertNotEqual(first["sha256"], second["sha256"])


if __name__ == "__main__":
    unittest.main()
