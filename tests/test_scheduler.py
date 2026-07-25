import importlib.util
import sys
import types
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

if importlib.util.find_spec("pymatgen") is None and "csslib" not in sys.modules:
    package = types.ModuleType("csslib")
    package.__path__ = [str(_SRC / "csslib")]
    sys.modules["csslib"] = package
    tools_package = types.ModuleType("csslib.tools")
    tools_package.__path__ = [str(_SRC / "csslib" / "tools")]
    sys.modules["csslib.tools"] = tools_package
    calculations_package = types.ModuleType("csslib.tools.calculations")
    calculations_package.__path__ = [str(_SRC / "csslib" / "tools" / "calculations")]
    sys.modules["csslib.tools.calculations"] = calculations_package

from csslib.tools.calculations.cmd import SLURM
from csslib.tools.calculations.scheduler import Scheduler


class SchedulerQuotaTests(TestCase):
    def setUp(self):
        command = SLURM(
            partition="small",
            binary="vasp_std",
            ntasks=1,
            cpu_per_task=1,
        )
        self.scheduler = Scheduler(
            cmd=command,
            structures_number=20,
            max_workers={"local": 20},
            use_local=True,
        )

    def _check_slurm(self) -> int:
        return self.scheduler._Scheduler__check_slurm("local")

    def test_max_submit_one_is_respected(self):
        limits = {
            "small": {
                "MaxNodes": None,
                "MaxCPUs": None,
                "MaxSubmit": 1,
            }
        }
        with (
            patch.object(
                self.scheduler,
                "_Scheduler__get_slurm_limits",
                return_value=(limits, False),
            ),
            patch.object(
                self.scheduler,
                "_Scheduler__get_slurm_partition_resources",
                return_value=(64, 8),
            ),
            patch.object(
                self.scheduler,
                "_Scheduler__get_active_slurm_jobs",
                return_value=0,
            ),
        ):
            self.assertEqual(self._check_slurm(), 1)

    def test_exhausted_submit_quota_stays_zero(self):
        limits = {
            "small": {
                "MaxNodes": None,
                "MaxCPUs": None,
                "MaxSubmit": 1,
            }
        }
        with (
            patch.object(
                self.scheduler,
                "_Scheduler__get_slurm_limits",
                return_value=(limits, False),
            ),
            patch.object(
                self.scheduler,
                "_Scheduler__get_slurm_partition_resources",
                return_value=(64, 8),
            ),
            patch.object(
                self.scheduler,
                "_Scheduler__get_active_slurm_jobs",
                return_value=1,
            ),
        ):
            self.assertEqual(self._check_slurm(), 0)

    def test_known_zero_resources_without_accounting_stays_zero(self):
        with (
            patch.object(
                self.scheduler,
                "_Scheduler__get_slurm_limits",
                return_value=({}, True),
            ),
            patch.object(
                self.scheduler,
                "_Scheduler__get_slurm_partition_resources",
                return_value=(0, None),
            ),
        ):
            self.assertEqual(self._check_slurm(), 0)

    def test_unknown_resources_without_accounting_uses_fallback(self):
        with (
            patch.object(
                self.scheduler,
                "_Scheduler__get_slurm_limits",
                return_value=({}, True),
            ),
            patch.object(
                self.scheduler,
                "_Scheduler__get_slurm_partition_resources",
                return_value=(None, None),
            ),
        ):
            self.assertEqual(
                self._check_slurm(),
                Scheduler.SLURM_ACCOUNTING_NONE_MAX_SUBMIT,
            )


if __name__ == "__main__":
    import unittest

    unittest.main()
