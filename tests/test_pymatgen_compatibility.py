from __future__ import annotations

from collections import Counter
import json
import logging
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from csslib import CSS


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"


def _close_log_files_below(path: Path) -> None:
    """Close result-scoped handlers so Windows can remove temporary folders."""

    for logger in logging.Logger.manager.loggerDict.values():
        if not isinstance(logger, logging.Logger):
            continue
        for handler in list(logger.handlers):
            if not isinstance(handler, logging.FileHandler):
                continue
            if Path(handler.baseFilename).resolve().is_relative_to(path.resolve()):
                logger.removeHandler(handler)
                handler.close()


class PymatgenCompatibilityTests(unittest.TestCase):
    def test_fictive_interstitial_sites_remain_in_the_input_structure(self):
        structure = Structure.from_file(DATA / "VU9" / "VU9.cif")

        self.assertEqual(len(structure), 10)
        self.assertEqual(Counter(map(str, structure.species)), {"U": 9, "V": 1})

    def test_all_example_cifs_are_read_by_current_pymatgen(self):
        for cif_path in DATA.glob("*/*.cif"):
            with self.subTest(cif=cif_path.name):
                structure = Structure.from_file(cif_path)
                parsed = CifParser(cif_path).parse_structures(primitive=False)

                self.assertGreater(len(structure), 0)
                self.assertEqual(len(parsed), 1)
                self.assertIsInstance(
                    SpacegroupAnalyzer(parsed[0]).get_space_group_number(), int
                )

    def test_css_reads_cif_and_writes_substitution_template(self):
        cif_path = DATA / "CsPbI3" / "CsPbI3.cif"
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            try:
                config_path = workdir / "config.json"
                config_path.write_text(
                    json.dumps(
                        {
                            "result_dir": "compatibility",
                            "structure_filename": str(cif_path),
                            "supercell": "1x1x1",
                            "num_workers": 1,
                            "fictive_atoms": [],
                            "substitution": [
                                {
                                    "specie_to_substitute": "Pb",
                                    "substitute_with": "Cd",
                                    "substitution_low_limit": 0.0,
                                    "substitution_high_limit": 0.05,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

                with patch.object(CSS, "_RESULTS_DIR", str(workdir / "results")):
                    css = CSS(str(config_path))
                    css._read_structure()
                    css._evaluate_substitution_parameters()
                    css._create_and_save_substitution_template()

                template_path = (
                    workdir
                    / "results"
                    / "compatibility"
                    / f"substitution_template_{cif_path.name}"
                )
                self.assertTrue(template_path.is_file())
                self.assertIn("Cd", template_path.read_text(encoding="utf-8"))
            finally:
                _close_log_files_below(workdir)

    def test_metadata_collection_uses_supported_cif_parser_api(self):
        cif_path = DATA / "Tc" / "Tc_cub.cif"
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            try:
                metadata_path = workdir / "metadata"
                metadata_path.mkdir()
                archive_path = workdir / "Tc.zip"
                with zipfile.ZipFile(archive_path, "w") as archive:
                    archive.writestr(
                        "Tc_w1.cif", cif_path.read_text(encoding="utf-8")
                    )

                fields = (
                    "cif_data",
                    "structure_filename",
                    "composition",
                    "space_group_no",
                    "space_group_symbol",
                    "weight",
                    "Tc_concentration",
                )
                CSS._init_collect_worker(fields, str(metadata_path), str(workdir))
                CSS._collect_data_one_composition(str(archive_path))

                metadata = pd.read_pickle(metadata_path / "Tc.pkl.gz")
                self.assertEqual(len(metadata), 1)
                self.assertEqual(metadata.loc[0, "weight"], 1)
                self.assertEqual(metadata.loc[0, "Tc_concentration"], 1.0)
            finally:
                _close_log_files_below(workdir)


class DependencyLayoutTests(unittest.TestCase):
    def test_optional_dependencies_are_not_runtime_dependencies(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
            "project"
        ]
        runtime = {item.split()[0].lower() for item in project["dependencies"]}
        tutorial = {
            item.split(">=")[0].lower()
            for item in project["optional-dependencies"]["tutorial"]
        }
        sources = {
            item.split(">=")[0].lower()
            for item in project["optional-dependencies"]["sources"]
        }

        self.assertTrue({"graphviz", "ipykernel", "jupyterlab"} <= tutorial)
        self.assertTrue(
            {
                "graphviz",
                "ipykernel",
                "jupyter",
                "jupyterlab",
                "plotly",
                "pymatgen",
                "pymatgen-analysis-defects",
                "mp-api",
            }.isdisjoint(runtime)
        )
        self.assertEqual(sources, {"mp-api"})
        self.assertIn("pymatgen-core", runtime)
        self.assertIn("scipy", runtime)


if __name__ == "__main__":
    unittest.main()
