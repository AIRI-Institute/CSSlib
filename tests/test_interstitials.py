from __future__ import annotations

from collections import Counter
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure

from csslib import generate_interstitial_structure


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"


def _sites_with_species(structure: Structure, symbol: str):
    return [site for site in structure if site.specie.symbol == symbol]


class InterstitialGenerationTests(unittest.TestCase):
    def test_simple_cubic_candidate_and_input_immutability(self):
        host = Structure(Lattice.cubic(4.0), ["Na"], [[0.0, 0.0, 0.0]])

        generated = generate_interstitial_structure(host, "Np")

        self.assertEqual(len(host), 1)
        candidates = _sites_with_species(generated, "Np")
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].label, "Np0")
        np.testing.assert_allclose(candidates[0].frac_coords, [0.5, 0.5, 0.5])
        nearest_distance = host.lattice.get_all_distances(
            [candidates[0].frac_coords], host.frac_coords
        )[0, 0]
        self.assertAlmostEqual(nearest_distance, 2 * np.sqrt(3))

    def test_bcc_candidates_share_one_symmetry_label(self):
        host = Structure(
            Lattice.cubic(4.0),
            ["Fe", "Fe"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        )

        generated = generate_interstitial_structure(host, "Np")
        candidates = _sites_with_species(generated, "Np")

        self.assertEqual(len(candidates), 12)
        self.assertEqual({site.label for site in candidates}, {"Np0"})
        expected = {
            (0.0, 0.25, 0.5),
            (0.0, 0.5, 0.25),
            (0.0, 0.5, 0.75),
            (0.0, 0.75, 0.5),
            (0.25, 0.0, 0.5),
            (0.25, 0.5, 0.0),
            (0.5, 0.0, 0.25),
            (0.5, 0.0, 0.75),
            (0.5, 0.25, 0.0),
            (0.5, 0.75, 0.0),
            (0.75, 0.0, 0.5),
            (0.75, 0.5, 0.0),
        }
        actual = {tuple(np.round(site.frac_coords, 7)) for site in candidates}
        self.assertEqual(actual, expected)

    def test_fcc_candidates_form_octahedral_and_tetrahedral_families(self):
        host = Structure(
            Lattice.cubic(4.0),
            ["Al"] * 4,
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ],
        )

        generated = generate_interstitial_structure(host, "Np")
        candidates = _sites_with_species(generated, "Np")

        self.assertEqual(len(candidates), 12)
        self.assertEqual(
            Counter(site.label for site in candidates),
            {"Np0": 4, "Np1": 8},
        )
        distances = {
            label: {
                round(
                    float(
                        np.min(
                            host.lattice.get_all_distances(
                                [site.frac_coords], host.frac_coords
                            )
                        )
                    ),
                    7,
                )
                for site in candidates
                if site.label == label
            }
            for label in {site.label for site in candidates}
        }
        self.assertEqual(distances["Np0"], {2.0})
        self.assertEqual(distances["Np1"], {round(float(np.sqrt(3)), 7)})

    def test_vu9_host_reproduces_six_voronoi_vertex_candidates(self):
        source = Structure.from_file(DATA / "VU9" / "VU9.cif")
        vanadium_host = Structure.from_sites(
            [site for site in source if site.specie.symbol == "V"]
        )

        generated = generate_interstitial_structure(vanadium_host, "U")
        candidates = _sites_with_species(generated, "U")

        self.assertEqual(len(candidates), 6)
        self.assertEqual({site.label for site in candidates}, {"U0"})
        expected = {
            tuple(np.round(site.frac_coords, 7))
            for site in source
            if site.label == "U0"
        }
        actual = {tuple(np.round(site.frac_coords, 7)) for site in candidates}
        self.assertEqual(actual, expected)

    def test_skew_lattice_is_reduced_before_periodic_tessellation(self):
        host = Structure(
            Lattice(
                [
                    [1.0, 0.0, 0.0],
                    [4.2, 0.7, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
            ["Na"],
            [[0.0, 0.0, 0.0]],
        )

        generated = generate_interstitial_structure(
            host,
            "Np",
            min_distance=0.0,
            clustering_tolerance=0.01,
        )

        candidates = _sites_with_species(generated, "Np")
        self.assertEqual(len(candidates), 2)
        self.assertEqual({site.label for site in candidates}, {"Np0"})

    def test_image_range_memory_guard_runs_before_allocating_images(self):
        host = Structure(Lattice.cubic(4.0), ["Na"], [[0.0, 0.0, 0.0]])

        with self.assertRaisesRegex(ValueError, "safety limit"):
            generate_interstitial_structure(
                host,
                "Np",
                image_range=1000,
            )

    def test_cif_round_trip_preserves_fictive_family_labels(self):
        host = Structure(
            Lattice.cubic(4.0),
            ["Fe", "Fe"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        )
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "interstitial.cif"
            generate_interstitial_structure(host, "Np", output_path)

            parsed = Structure.from_file(output_path)
            candidates = _sites_with_species(parsed, "Np")
            self.assertEqual(len(candidates), 12)
            self.assertEqual({site.label for site in candidates}, {"Np0"})
            with self.assertRaises(FileExistsError):
                generate_interstitial_structure(host, "Np", output_path)
            generate_interstitial_structure(
                host,
                "Np",
                output_path,
                overwrite=True,
            )

    def test_invalid_parameters_are_rejected(self):
        host = Structure(Lattice.cubic(4.0), ["Na"], [[0.0, 0.0, 0.0]])

        invalid_calls = [
            {"fictive_atom": "Na"},
            {"fictive_atom": "not-an-element"},
            {"fictive_atom": "Np", "min_distance": -0.1},
            {"fictive_atom": "Np", "clustering_tolerance": 0.0},
            {"fictive_atom": "Np", "symmetry_tolerance": 0.0},
            {"fictive_atom": "Np", "image_range": 0},
        ]
        for parameters in invalid_calls:
            with self.subTest(parameters=parameters), self.assertRaises(
                ValueError
            ):
                generate_interstitial_structure(host, **parameters)


if __name__ == "__main__":
    unittest.main()
