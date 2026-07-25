from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

import pandas as pd

from csslib.exceptions import CalculatorError
from csslib.tools.calculations.calculator import Calculator
from csslib.tools.calculations.cmd import MPI
from csslib.tools.calculations.worker import JobInspection, JobState, Worker, _BaseWorker


class _MemoryDataLoader:
    def __init__(self, base_path: str, rows: int = 1):
        self.base_path = base_path
        self._frame = pd.DataFrame({"cif_data": ["data_test\n"] * rows})

    def get_df(self):
        return self._frame

    def __len__(self):
        return len(self._frame)

    def __iter__(self):
        return self._frame.itertuples(index=True, name="CSSData")

    def __getitem__(self, key):
        return self._frame[key]

    def __setitem__(self, key, value):
        self._frame[key] = value

    def __getattr__(self, name):
        return getattr(self._frame, name)


class _FixedScheduler:
    def __call__(self):
        return {"local": 1}

    def load_connections(self, connections):
        return None


class _ZeroScheduler(_FixedScheduler):
    def __call__(self):
        return {"local": 0}


class _FakeWorker:
    def __init__(self, command):
        self._cmd = command
        self.state = JobState.RUNNING
        self.started = False
        self.cancelled = False

    def start(self):
        self.started = True
        return {
            "server_ip": "local",
            "username": None,
            "jobid": 123,
            "local_path": "result",
            "remote_path": "work",
        }

    def inspect(self):
        return JobInspection(self.state)

    def cancel(self):
        self.cancelled = True
        self.state = JobState.CANCELLED
        return True

    def finalize(self, verify_completion=False):
        return self.start(), {"energy": -1.0}

    def can_migrate_pending(self):
        return False


class _BlockingInspectWorker(_FakeWorker):
    def __init__(self, command):
        super().__init__(command)
        self.inspect_started = threading.Event()
        self.allow_inspect = threading.Event()

    def inspect(self):
        self.inspect_started.set()
        if not self.allow_inspect.wait(timeout=2):
            raise TimeoutError("test did not release inspect")
        return super().inspect()


class _CancelFailWorker(_FakeWorker):
    def cancel(self):
        return False


class _RestartProbeWorker(_BaseWorker):
    def __init__(self, work_path: str, *, force_restart: bool):
        super().__init__(
            MPI(binary="test-binary", cores_number=1),
            inputs=object(),
            parser=lambda _: None,
            structure="",
            loading_files=[],
            calculation_name="probe",
            local_path=work_path,
            force_restart=force_restart,
        )
        self.prepared = False
        self.marker_cleared = False
        self.launched = False

    def _check_calculation(self):
        return True

    def _prepare_workspace(self):
        self.prepared = True

    def _clear_completion_marker(self):
        self.marker_cleared = True

    def _prepare_inputs(self):
        return None

    def _launch_nonblocking(self):
        self.launched = True

    def _get_server_ip(self):
        return "local"

    def _get_username(self):
        return None

    def _get_execution_path(self):
        return "work"


def _wait_until(predicate, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for calculator state")


class CalculationLifecycleTests(unittest.TestCase):
    def _calculator(self, root: Path, rows: int = 1):
        command = MPI(binary="test-binary", cores_number=1)
        calculator = Calculator(
            data=_MemoryDataLoader(str(root), rows=rows),
            inputs=object(),
            parser=lambda _: None,
            cmd=command,
            remote_path=str(root / "work"),
            local_path=str(root / "results"),
            loading_files=[],
            max_workers=1,
            use_local=True,
        )
        calculator.INSPECTOR_INTERVAL_SECONDS = 0.01
        calculator.REPLAN_WAIT_SECONDS = 0.01
        calculator._Calculator__scheduler = _FixedScheduler()
        return calculator, command

    def test_status_cancel_resume_and_atomic_state_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            calculator, command = self._calculator(Path(temporary_directory))
            first_worker = _FakeWorker(command)
            second_worker = _FakeWorker(command)
            workers = [first_worker, second_worker]
            calculator._Calculator__build_worker = lambda *args: workers.pop(0)

            calculator.run(nonblocking=True)
            _wait_until(lambda: calculator.status(refresh=False)["counts"]["RUNNING"] == 1)
            with self.assertRaisesRegex(CalculatorError, "already running"):
                calculator.run(nonblocking=True)

            cancelled = calculator.cancel()
            self.assertEqual(cancelled["state"], "CANCELLED")
            self.assertEqual(cancelled["cancelled_indices"], [0])
            self.assertTrue(first_worker.cancelled)

            state_path = Path(cancelled["state_path"])
            self.assertTrue(state_path.is_file())
            saved = pd.read_pickle(state_path)
            self.assertEqual(saved.at[0, "calculation_status"], JobState.CANCELLED)

            calculator.resume(nonblocking=True)
            _wait_until(lambda: second_worker.started)
            second_worker.state = JobState.COMPLETED
            _wait_until(lambda: calculator.status()["state"] == "COMPLETED")

            saved = pd.read_pickle(state_path)
            self.assertEqual(saved.at[0, "calculation_status"], JobState.COMPLETED)
            self.assertEqual(saved.at[0, "calculation_output"], {"energy": -1.0})

    def test_selective_cancel_does_not_stop_other_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            calculator, command = self._calculator(Path(temporary_directory), rows=2)
            worker = _FakeWorker(command)
            calculator._Calculator__build_worker = lambda *args: worker

            calculator.run(nonblocking=True)
            _wait_until(lambda: calculator.status(refresh=False)["counts"]["RUNNING"] == 1)
            result = calculator.cancel(indices=[1])
            self.assertEqual(result["counts"]["CANCELLED"], 1)
            self.assertEqual(result["counts"]["RUNNING"], 1)
            self.assertFalse(worker.cancelled)
            calculator.cancel()

    def test_cancel_is_serialized_with_inspection(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            calculator, command = self._calculator(Path(temporary_directory))
            worker = _BlockingInspectWorker(command)
            calculator._Calculator__build_worker = lambda *args: worker

            calculator.run(nonblocking=True)
            self.assertTrue(worker.inspect_started.wait(timeout=2))
            result_holder = {}
            cancellation = threading.Thread(target=lambda: result_holder.update(calculator.cancel()))
            cancellation.start()
            time.sleep(0.02)
            self.assertTrue(cancellation.is_alive())
            worker.allow_inspect.set()
            cancellation.join(timeout=2)

            self.assertFalse(cancellation.is_alive())
            self.assertEqual(result_holder["state"], "CANCELLED")
            self.assertTrue(worker.cancelled)

    def test_failed_cancel_is_not_reported_as_cancelled_or_resumable(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            calculator, command = self._calculator(Path(temporary_directory))
            worker = _CancelFailWorker(command)
            calculator._Calculator__build_worker = lambda *args: worker

            calculator.run(nonblocking=True)
            _wait_until(lambda: calculator.status(refresh=False)["counts"]["RUNNING"] == 1)
            result = calculator.cancel()

            self.assertEqual(result["state"], "UNKNOWN")
            self.assertEqual(result["counts"]["CANCELLED"], 0)
            self.assertEqual(result["not_cancelled_indices"], [0])
            with self.assertRaisesRegex(CalculatorError, "still active"):
                calculator.resume(nonblocking=True)

    def test_forced_restart_ignores_previous_completion(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            normal = _RestartProbeWorker(temporary_directory, force_restart=False)
            normal.start()
            self.assertFalse(normal.launched)

            restarted = _RestartProbeWorker(temporary_directory, force_restart=True)
            restarted.start()
            self.assertTrue(restarted.prepared)
            self.assertTrue(restarted.marker_cleared)
            self.assertTrue(restarted.launched)

    def test_resume_startup_failure_restores_cancelled_state(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            calculator, command = self._calculator(Path(temporary_directory))
            worker = _FakeWorker(command)
            calculator._Calculator__build_worker = lambda *args: worker
            calculator.run(nonblocking=True)
            _wait_until(lambda: calculator.status(refresh=False)["counts"]["RUNNING"] == 1)
            calculator.cancel()

            calculator._Calculator__scheduler = _ZeroScheduler()
            with self.assertRaisesRegex(CalculatorError, "No available workers"):
                calculator.resume(nonblocking=True)
            self.assertEqual(calculator.status(refresh=False)["state"], "CANCELLED")

    def test_unresolved_saved_jobs_fail_instead_of_hanging(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            calculator, _ = self._calculator(Path(temporary_directory))
            calculator._Calculator__data["calculation_status"] = [JobState.RUNNING]
            with self.assertRaisesRegex(CalculatorError, "unresolved RUNNING/UNKNOWN"):
                calculator.run(nonblocking=True)
            self.assertEqual(calculator.status(refresh=False)["state"], "UNKNOWN")

    def test_slurm_cancelled_state_is_not_reported_as_failure(self):
        worker = Worker.__new__(Worker)
        worker._jobid = 42
        inspection = worker._inspection_from_slurm_states(["CANCELLED"])
        self.assertEqual(inspection.state, JobState.CANCELLED)


if __name__ == "__main__":
    unittest.main()
