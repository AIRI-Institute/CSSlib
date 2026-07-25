from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

from csslib.agent import sources
from csslib.agent.sources import SourceDownloadError, download_structure


_AUID = "aflow:5b66705058ed3b00"
_POSCAR = b"""Si
1.0
5.43 0.0 0.0
0.0 5.43 0.0
0.0 0.0 5.43
Si
2
Direct
0.0 0.0 0.0
0.25 0.25 0.25
"""


def _silicon() -> Structure:
    return Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])


def _acquisition(identifier: str = "mp-149", lattice: float = 5.43) -> sources._Acquisition:
    structure = Structure(Lattice.cubic(lattice), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    return sources._Acquisition(
        structure=structure,
        resolved_identifier=identifier,
        source={"database_version": "2026_06_01", "structure_state": "final"},
        client={"name": "fixture", "version": "1"},
        raw_sha256="1" * 64,
    )


class SourceCacheTests(unittest.TestCase):
    def test_download_writes_cif_provenance_and_content_addressed_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "mp-149.cif"
            cache = root / "cache"
            with patch("csslib.agent.sources._fetch", return_value=_acquisition()) as fetch:
                result = download_structure("mp", "mp-149", output, cache)

            fetch.assert_called_once_with("materials_project", "mp-149")
            self.assertEqual(result["status"], "downloaded")
            self.assertFalse(result["cache_hit"])
            self.assertEqual(len(Structure.from_file(output)), 2)
            sidecar = Path(str(output) + ".provenance.json")
            provenance = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(provenance["provider"], "materials_project")
            self.assertEqual(provenance["requested_identifier"], "mp-149")
            self.assertEqual(provenance["structure"]["cif_sha256"], result["cif_sha256"])
            objects = list((cache / "v1" / "objects").glob("*/*.cif"))
            references = list((cache / "v1" / "refs").glob("*.json"))
            self.assertEqual(len(objects), 1)
            self.assertEqual(len(references), 1)
            self.assertEqual(objects[0].stem, result["cif_sha256"])

    def test_second_destination_uses_cache_without_provider_or_mp_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            with patch("csslib.agent.sources._fetch", return_value=_acquisition()):
                first = download_structure("materials_project", "mp-149", root / "first.cif", cache)
            with patch("csslib.agent.sources._fetch") as fetch:
                with patch.dict(os.environ, {}, clear=True):
                    second = download_structure("materials_project", "mp-149", root / "second.cif", cache)

            fetch.assert_not_called()
            self.assertEqual(second["status"], "cache_hit")
            self.assertTrue(second["cache_hit"])
            self.assertEqual(first["cif_sha256"], second["cif_sha256"])
            self.assertEqual((root / "first.cif").read_bytes(), (root / "second.cif").read_bytes())

    def test_refresh_replaces_reference_but_preserves_content_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            with patch("csslib.agent.sources._fetch", return_value=_acquisition(lattice=5.43)):
                first = download_structure("mp", "mp-149", root / "first.cif", cache)
            with patch("csslib.agent.sources._fetch", return_value=_acquisition(lattice=5.50)):
                second = download_structure(
                    "mp",
                    "mp-149",
                    root / "second.cif",
                    cache,
                    refresh_cache=True,
                )

            self.assertNotEqual(first["cif_sha256"], second["cif_sha256"])
            self.assertEqual(len(list((cache / "v1" / "objects").glob("*/*.cif"))), 2)
            self.assertEqual(len(list((cache / "v1" / "refs").glob("*.json"))), 1)

    def test_corrupt_cached_object_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            with patch("csslib.agent.sources._fetch", return_value=_acquisition()):
                download_structure("mp", "mp-149", root / "first.cif", cache)
            object_path = next((cache / "v1" / "objects").glob("*/*.cif"))
            object_path.write_text("corrupt", encoding="utf-8")

            with patch("csslib.agent.sources._fetch") as fetch:
                with self.assertRaisesRegex(SourceDownloadError, "checksum"):
                    download_structure("mp", "mp-149", root / "second.cif", cache)
            fetch.assert_not_called()

    def test_refresh_repairs_a_corrupt_content_object(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            with patch("csslib.agent.sources._fetch", return_value=_acquisition()):
                first = download_structure("mp", "mp-149", root / "first.cif", cache)
            object_path = next((cache / "v1" / "objects").glob("*/*.cif"))
            object_path.write_text("corrupt", encoding="utf-8")

            with patch("csslib.agent.sources._fetch", return_value=_acquisition()):
                second = download_structure(
                    "mp",
                    "mp-149",
                    root / "second.cif",
                    cache,
                    refresh_cache=True,
                )
            self.assertEqual(first["cif_sha256"], second["cif_sha256"])
            self.assertEqual(sources._sha256(object_path.read_bytes()), first["cif_sha256"])

    def test_malicious_hash_in_cache_reference_cannot_escape_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            with patch("csslib.agent.sources._fetch", return_value=_acquisition()):
                result = download_structure("mp", "mp-149", root / "first.cif", cache)
            reference = next((cache / "v1" / "refs").glob("*.json"))
            record = json.loads(reference.read_text(encoding="utf-8"))
            record["provenance"]["structure"]["cif_sha256"] = "../../outside"
            reference.write_text(json.dumps(record), encoding="utf-8")

            with patch("csslib.agent.sources._fetch") as fetch:
                with self.assertRaisesRegex(SourceDownloadError, "hash is invalid"):
                    download_structure("mp", "mp-149", root / "second.cif", cache)
            fetch.assert_not_called()
            self.assertFalse((root / "outside.cif").exists())
            self.assertTrue(result["cif_sha256"])

    def test_existing_output_is_rejected_before_network_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "existing.cif"
            output.write_text("user data", encoding="utf-8")
            with patch("csslib.agent.sources._fetch") as fetch:
                with self.assertRaisesRegex(SourceDownloadError, "refusing to overwrite"):
                    download_structure("mp", "mp-149", output, root / "cache")
            fetch.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "user data")

    def test_explicit_overwrite_replaces_output_and_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "existing.cif"
            sidecar = Path(str(output) + ".provenance.json")
            output.write_text("old", encoding="utf-8")
            sidecar.write_text("old", encoding="utf-8")
            with patch("csslib.agent.sources._fetch", return_value=_acquisition()):
                result = download_structure(
                    "mp",
                    "mp-149",
                    output,
                    root / "cache",
                    overwrite_output=True,
                )
            self.assertEqual(len(Structure.from_file(output)), 2)
            provenance = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(provenance["structure"]["cif_sha256"], result["cif_sha256"])

    def test_output_pair_rolls_back_when_provenance_commit_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "existing.cif"
            sidecar = Path(str(output) + ".provenance.json")
            cache = root / "cache"
            with patch("csslib.agent.sources._fetch", return_value=_acquisition(lattice=5.43)):
                download_structure("mp", "mp-149", output, cache)
            original_cif = output.read_bytes()
            original_sidecar = sidecar.read_bytes()
            real_replace = os.replace
            failed = False

            def fail_sidecar_commit(source, destination):
                nonlocal failed
                if (
                    not failed
                    and Path(destination) == sidecar
                    and Path(source).suffix == ".staged"
                ):
                    failed = True
                    raise OSError("injected provenance commit failure")
                return real_replace(source, destination)

            with patch("csslib.agent.sources._fetch", return_value=_acquisition(lattice=5.50)):
                with patch("csslib.agent.sources.os.replace", side_effect=fail_sidecar_commit):
                    with self.assertRaisesRegex(SourceDownloadError, "output pair"):
                        download_structure(
                            "mp",
                            "mp-149",
                            output,
                            cache,
                            refresh_cache=True,
                            overwrite_output=True,
                        )

            self.assertTrue(failed)
            self.assertEqual(output.read_bytes(), original_cif)
            self.assertEqual(sidecar.read_bytes(), original_sidecar)


class MaterialsProjectSourceTests(unittest.TestCase):
    def test_cache_miss_requires_key_from_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(SourceDownloadError, "MP_API_KEY.*outside chat"):
                    download_structure("mp", "mp-149", root / "out.cif", root / "cache")

    def test_mp_client_records_database_and_task_provenance_without_secret(self):
        secret = "a" * 32
        calls: dict[str, object] = {}

        class FakeSummary:
            available_fields = {
                "material_id",
                "structure",
                "origins",
                "last_updated",
                "formula_pretty",
                "deprecated",
            }

            def search(self, **kwargs):
                calls["search"] = kwargs
                origin = SimpleNamespace(
                    name="structure",
                    task_id="mp-149-task",
                    last_updated=datetime(2026, 6, 1, tzinfo=timezone.utc),
                )
                return [
                    SimpleNamespace(
                        material_id="mp-149",
                        structure=_silicon(),
                        origins=[origin],
                        last_updated=datetime(2026, 6, 2, tzinfo=timezone.utc),
                        formula_pretty="Si",
                        deprecated=False,
                    )
                ]

        class FakeMPRester:
            def __init__(self, **kwargs):
                calls["constructor"] = kwargs
                self.materials = SimpleNamespace(summary=FakeSummary())
                self.db_version = "2026_06_01"

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

        mp_package = types.ModuleType("mp_api")
        mp_package.__path__ = []
        client_module = types.ModuleType("mp_api.client")
        client_module.MPRester = FakeMPRester
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(sys.modules, {"mp_api": mp_package, "mp_api.client": client_module}):
                with patch.dict(os.environ, {"MP_API_KEY": secret}, clear=True):
                    result = download_structure("mp", "mp-149", root / "out.cif", root / "cache")

            provenance_text = Path(result["provenance_path"]).read_text(encoding="utf-8")
            cache_text = "".join(path.read_text(encoding="utf-8") for path in (root / "cache").rglob("*.json"))

        self.assertEqual(calls["constructor"], {"api_key": secret, "mute_progress_bars": True})
        self.assertEqual(calls["search"]["material_ids"], ["mp-149"])
        self.assertNotIn(secret, provenance_text)
        self.assertNotIn(secret, cache_text)
        provenance = json.loads(provenance_text)
        self.assertEqual(provenance["source"]["database_version"], "2026_06_01")
        self.assertEqual(provenance["source"]["structure_origin"]["task_id"], "mp-149-task")

    def test_provider_exception_redacts_environment_key(self):
        secret = "b" * 32

        class ExplodingMPRester:
            def __init__(self, **kwargs):
                raise RuntimeError(f"request failed with {secret}")

        mp_package = types.ModuleType("mp_api")
        mp_package.__path__ = []
        client_module = types.ModuleType("mp_api.client")
        client_module.MPRester = ExplodingMPRester
        with patch.dict(sys.modules, {"mp_api": mp_package, "mp_api.client": client_module}):
            with patch.dict(os.environ, {"MP_API_KEY": secret}, clear=True):
                with self.assertRaises(SourceDownloadError) as raised:
                    sources._fetch_materials_project("mp-149")
        self.assertNotIn(secret, str(raised.exception))
        self.assertIn("<redacted>", str(raised.exception))
        rendered_traceback = "".join(
            traceback.format_exception(type(raised.exception), raised.exception, raised.exception.__traceback__)
        )
        self.assertNotIn(secret, rendered_traceback)


class AflowSourceTests(unittest.TestCase):
    def test_aflow_download_uses_fixed_query_and_validated_aurl(self):
        metadata = {
            "auid": _AUID,
            "aurl": "aflowlib.duke.edu:AFLOWDATA/LIB3_RAW/Si/T0001",
            "files": ["CONTCAR.relax", "preview.png"],
            "data_api": "aapi1.0",
            "aflowlib_version": "3.1.103",
            "aflowlib_date": "20260601_00:00:00_GMT",
            "aflow_version": "aflow41000",
            "compound": "Si2",
        }
        seen: list[str] = []

        def fake_read(url, **kwargs):
            seen.append(url)
            if "/API/aflux/" in url:
                self.assertEqual(kwargs["allowed_hosts"], sources._AFLOW_QUERY_HOSTS)
                return json.dumps([metadata]).encode("utf-8")
            self.assertEqual(kwargs["allowed_hosts"], sources._AFLOW_FILE_HOSTS)
            return _POSCAR

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("csslib.agent.sources._read_url", side_effect=fake_read):
                result = download_structure("aflow", _AUID, root / "out.cif", root / "cache")
            provenance = json.loads(Path(result["provenance_path"]).read_text(encoding="utf-8"))

        self.assertEqual(len(seen), 2)
        self.assertTrue(seen[0].startswith("https://aflow.org/API/aflux/?"))
        self.assertEqual(
            seen[1],
            "https://aflowlib.duke.edu/AFLOWDATA/LIB3_RAW/Si/T0001/CONTCAR.relax",
        )
        self.assertEqual(provenance["source"]["data_api"], "aapi1.0")
        self.assertEqual(provenance["source"]["structure_file"], "CONTCAR.relax")
        self.assertIn("non-commercial", provenance["source"]["usage_notice"])

    def test_aflow_rejects_identifier_injection_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("csslib.agent.sources._read_url") as read:
                with self.assertRaisesRegex(SourceDownloadError, "AUID"):
                    download_structure(
                        "aflow",
                        "aflow:e9c6d914c4b8d9ca'),paging(0)",
                        root / "out.cif",
                        root / "cache",
                    )
            read.assert_not_called()

    def test_aflow_rejects_host_path_and_filename_attacks(self):
        attacks = [
            ("evil.example:AFLOWDATA/LIB3/item", "CONTCAR.relax", "host"),
            ("aflowlib.duke.edu:AFLOWDATA/../secret", "CONTCAR.relax", "AFLOWDATA"),
            ("aflowlib.duke.edu:AFLOWDATA/LIB3/item", "../CONTCAR.relax", "filename"),
        ]
        for aurl, filename, message in attacks:
            with self.subTest(aurl=aurl, filename=filename):
                if "filename" in message:
                    with self.assertRaisesRegex(SourceDownloadError, message):
                        sources._aflow_files([filename])
                else:
                    with self.assertRaisesRegex(SourceDownloadError, message):
                        sources._aflow_file_url(aurl, filename)

    def test_aflow_does_not_guess_between_multiple_cif_files(self):
        with self.assertRaisesRegex(SourceDownloadError, "multiple CIF"):
            sources._select_aflow_structure_file(["one.cif", "two.cif"])


class SourceValidationTests(unittest.TestCase):
    def test_rejects_unknown_provider_bad_mp_id_and_non_cif_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [
                ("unknown", "mp-149", root / "out.cif", "provider"),
                ("mp", "mp-149?token=x", root / "out.cif", "material ID"),
                ("mp", "mp-149", root / "out.txt", r"\.cif"),
            ]
            for provider, identifier, output, message in cases:
                with self.subTest(provider=provider, identifier=identifier):
                    with self.assertRaisesRegex(SourceDownloadError, message):
                        download_structure(provider, identifier, output, root / "cache")


if __name__ == "__main__":
    unittest.main()
