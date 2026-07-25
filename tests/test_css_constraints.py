from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from csslib.css import CSS


DATA = Path(__file__).parent / "data" / "CsPbI3" / "CsPbI3.cif"


def _close_log_files_below(path: Path) -> None:
    root = str(path.resolve())
    for logger in logging.Logger.manager.loggerDict.values():
        if not isinstance(logger, logging.Logger):
            continue
        for handler in list(logger.handlers):
            filename = getattr(handler, "baseFilename", None)
            if filename and str(Path(filename).resolve()).startswith(root):
                logger.removeHandler(handler)
                handler.close()


class CSSScientificConstraintTests(unittest.TestCase):
    def _evaluate(self, workdir: Path, constraints: dict):
        config_path = workdir / "config.json"
        config = {
            "result_dir": "constraints",
            "structure_filename": str(DATA),
            "supercell": "1x1x1",
            "num_workers": 1,
            "fictive_atoms": [],
            "substitution": [
                {
                    "specie_to_substitute": "Pb",
                    "substitute_with": "Cd",
                    "substitution_low_limit": 0,
                    "substitution_high_limit": 0.2,
                    "substitution_allowed_natoms": [0, 1],
                }
            ],
            **constraints,
        }
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with patch.object(CSS, "_RESULTS_DIR", str(workdir / "results")):
            css = CSS(str(config_path))
            css._read_structure()
            css._evaluate_substitution_parameters()
        return css._substitution_labels_natoms_list

    def test_exact_final_composition_is_enforced_in_core_generator(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            try:
                combinations = self._evaluate(
                    workdir,
                    {"allowed_final_compositions": [{"Cs": 4, "Pb": 3, "Cd": 1, "I": 12}]},
                )
                self.assertEqual(len(combinations), 1)
                self.assertEqual(sum(value for key, value in combinations[0].items() if key.startswith("Cd")), 1)
            finally:
                _close_log_files_below(workdir)

    def test_charge_balance_is_enforced_in_core_generator(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            try:
                combinations = self._evaluate(
                    workdir,
                    {
                        "oxidation_states": {"Cs": 1, "Pb": 2, "Cd": 1, "I": -1},
                        "target_net_charge": 0,
                    },
                )
                self.assertEqual(len(combinations), 1)
                self.assertEqual(sum(value for key, value in combinations[0].items() if key.startswith("Cd")), 0)
            finally:
                _close_log_files_below(workdir)


if __name__ == "__main__":
    unittest.main()
