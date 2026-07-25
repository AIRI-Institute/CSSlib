"""Safe acquisition of crystal structures from public materials databases.

The public entry point deliberately accepts source identifiers, never source
URLs or secret values.  Materials Project credentials are read only from the
MCP server environment.  Downloaded structures are validated with pymatgen,
stored in a content-addressed cache, and accompanied by provenance metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


Provider = Literal["materials_project", "aflow"]

_CACHE_SCHEMA_VERSION = 1
_MP_ID = re.compile(r"^mp-[1-9]\d*$")
_AFLOW_AUID = re.compile(r"^aflow:[0-9a-f]{16}$")
_AFLOW_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+:-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_AFLOW_QUERY_HOSTS = frozenset({"aflow.org", "www.aflow.org"})
_AFLOW_FILE_HOSTS = frozenset(
    {
        "aflow.org",
        "www.aflow.org",
        "aflowlib.org",
        "www.aflowlib.org",
        "aflowlib.duke.edu",
    }
)
_MAX_AFLOW_METADATA_BYTES = 2 * 1024**2
_MAX_STRUCTURE_BYTES = 16 * 1024**2


class SourceDownloadError(ValueError):
    """Raised when a source request is invalid, ambiguous, or unsafe."""


@dataclass(frozen=True)
class _Acquisition:
    structure: Any
    resolved_identifier: str
    source: dict[str, Any]
    client: dict[str, str]
    raw_sha256: str


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))
    if hasattr(value, "as_dict"):
        return _jsonable(value.as_dict())
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return str(value)


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _normalize_request(provider: str, identifier: str) -> tuple[Provider, str]:
    normalized_provider = provider.strip().lower().replace("-", "_")
    aliases = {"mp": "materials_project", "materialsproject": "materials_project"}
    normalized_provider = aliases.get(normalized_provider, normalized_provider)
    if normalized_provider not in {"materials_project", "aflow"}:
        raise SourceDownloadError("provider must be 'materials_project' or 'aflow'")

    normalized_identifier = identifier.strip().lower()
    if normalized_provider == "materials_project":
        if not _MP_ID.fullmatch(normalized_identifier):
            raise SourceDownloadError(
                "Materials Project identifier must be a current material ID such as 'mp-149'"
            )
    elif not _AFLOW_AUID.fullmatch(normalized_identifier):
        raise SourceDownloadError("AFLOW identifier must be an AUID such as 'aflow:e9c6d914c4b8d9ca'")
    return normalized_provider, normalized_identifier  # type: ignore[return-value]


def _output_paths(output_path: str | os.PathLike[str]) -> tuple[Path, Path]:
    output = Path(output_path).expanduser().resolve()
    if output.suffix.lower() != ".cif":
        raise SourceDownloadError("output_path must have the .cif extension")
    if not output.parent.is_dir():
        raise SourceDownloadError(f"output_path parent must be an existing directory: {output.parent}")
    sidecar = output.with_name(output.name + ".provenance.json")
    if output.is_dir() or sidecar.is_dir():
        raise SourceDownloadError("output_path and its provenance sidecar must not be directories")
    return output, sidecar


def _cache_root(cache_dir: str | os.PathLike[str]) -> Path:
    root = Path(cache_dir).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise SourceDownloadError(f"cache_dir must be a directory: {root}")
    return root / f"v{_CACHE_SCHEMA_VERSION}"


def _atomic_write(path: Path, data: bytes, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
            temporary = None
            return
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise SourceDownloadError(f"refusing to overwrite existing file: {path}") from exc
        finally:
            temporary.unlink(missing_ok=True)
            temporary = None
    finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _stage_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".staged",
        delete=False,
    ) as stream:
        staged = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return staged


def _backup_path(path: Path) -> Path:
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".backup")
    os.close(descriptor)
    backup = Path(name)
    backup.unlink()
    return backup


def _atomic_write_pair(
    first_path: Path,
    first_data: bytes,
    second_path: Path,
    second_data: bytes,
    *,
    overwrite: bool,
) -> None:
    """Commit two related files with rollback if either commit fails."""

    destinations = ((first_path, first_data), (second_path, second_data))
    if not overwrite:
        for path, _ in destinations:
            if path.exists():
                raise SourceDownloadError(f"refusing to overwrite existing file: {path}")

    staged: list[tuple[Path, Path]] = []
    backups: list[tuple[Path, Path]] = []
    committed: list[Path] = []
    rollback_incomplete = False
    try:
        for path, data in destinations:
            staged.append((path, _stage_bytes(path, data)))
        if overwrite:
            for path, _ in destinations:
                if path.exists():
                    backup = _backup_path(path)
                    os.replace(path, backup)
                    backups.append((path, backup))

        for path, staged_path in staged:
            if overwrite:
                os.replace(staged_path, path)
            else:
                os.link(staged_path, path)
                staged_path.unlink()
            committed.append(path)
    except Exception as exc:
        rollback_errors = []
        for path in reversed(committed):
            try:
                path.unlink(missing_ok=True)
            except OSError as rollback_exc:
                rollback_errors.append(str(rollback_exc))
        for path, backup in reversed(backups):
            try:
                os.replace(backup, path)
            except OSError as rollback_exc:
                rollback_errors.append(str(rollback_exc))
        message = f"unable to commit CIF and provenance as one output pair: {exc}"
        if rollback_errors:
            rollback_incomplete = True
            message += "; rollback was incomplete: " + "; ".join(rollback_errors)
        raise SourceDownloadError(message) from exc
    finally:
        for _, staged_path in staged:
            staged_path.unlink(missing_ok=True)
        if not rollback_incomplete:
            for _, backup in backups:
                backup.unlink(missing_ok=True)


def _request_key(provider: Provider, identifier: str) -> tuple[str, dict[str, Any]]:
    identity = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "provider": provider,
        "identifier": identifier,
        "structure_state": "final" if provider == "materials_project" else "relaxed",
        "cell_representation": "provider",
    }
    return _sha256(_canonical_json(identity)), identity


def _validate_structure(structure: Any) -> None:
    if len(structure) == 0:
        raise SourceDownloadError("the downloaded structure contains no sites")
    if not structure.is_ordered:
        raise SourceDownloadError(
            "the downloaded structure contains partial occupancies; CSS generation requires an ordered structure"
        )


def _structure_from_dict(value: Any):
    from pymatgen.core import Structure

    if isinstance(value, Structure):
        structure = value.copy()
    elif isinstance(value, dict):
        try:
            structure = Structure.from_dict(value)
        except Exception as exc:
            raise SourceDownloadError(f"provider returned an invalid structure document: {exc}") from exc
    else:
        raise SourceDownloadError("provider returned no usable structure document")
    _validate_structure(structure)
    return structure


def _structure_from_bytes(data: bytes, filename: str):
    from pymatgen.core import Structure

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SourceDownloadError("AFLOW returned a non-text structure file") from exc
    file_format = "cif" if filename.lower().endswith(".cif") else "poscar"
    try:
        structure = Structure.from_str(text, fmt=file_format)
    except Exception as exc:
        raise SourceDownloadError(f"failed to parse AFLOW {filename}: {exc}") from exc
    _validate_structure(structure)
    return structure


def _serialize_structure(structure: Any) -> tuple[bytes, bytes]:
    from pymatgen.io.cif import CifWriter

    structure_json = _canonical_json(_jsonable(structure.as_dict()))
    cif = str(CifWriter(structure, symprec=None))
    if not cif.endswith("\n"):
        cif += "\n"
    cif_bytes = cif.encode("utf-8")
    # Verify the artifact that users will receive, rather than only the
    # provider-side representation.
    _structure_from_bytes(cif_bytes, "structure.cif")
    return cif_bytes, structure_json


def _redact_exception(exc: Exception, secret: str | None) -> str:
    message = str(exc)
    if secret:
        message = message.replace(secret, "<redacted>")
    return message


def _get_field(document: Any, name: str, default: Any = None) -> Any:
    if isinstance(document, dict):
        return document.get(name, default)
    return getattr(document, name, default)


def _structure_origin(origins: Any) -> dict[str, Any] | None:
    for origin in origins or []:
        if _get_field(origin, "name") == "structure":
            return {
                "task_id": str(_get_field(origin, "task_id")),
                "last_updated": _jsonable(_get_field(origin, "last_updated")),
            }
    return None


def _fetch_materials_project(identifier: str) -> _Acquisition:
    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        raise SourceDownloadError(
            "MP_API_KEY is not set in the agent server environment. Set it outside chat and restart the server."
        )
    try:
        from mp_api.client import MPRester
    except ImportError as exc:
        raise SourceDownloadError(
            "Materials Project downloads require the optional mp-api package; install the project's source extra"
        ) from exc

    requested_fields = [
        "material_id",
        "structure",
        "origins",
        "last_updated",
        "formula_pretty",
        "deprecated",
        "batch_id",
        "builder_meta",
    ]
    try:
        with MPRester(api_key=api_key, mute_progress_bars=True) as client:
            available = set(client.materials.summary.available_fields)
            fields = [field for field in requested_fields if field in available]
            if not {"material_id", "structure"}.issubset(fields):
                raise SourceDownloadError("Materials Project summary endpoint lacks required structure fields")
            documents = client.materials.summary.search(
                material_ids=[identifier],
                fields=fields,
                num_chunks=1,
            )
            database_version = str(client.db_version) if client.db_version else None
    except SourceDownloadError:
        raise
    except Exception as exc:
        raise SourceDownloadError(
            "Materials Project request failed: " + _redact_exception(exc, api_key)
        ) from None

    if len(documents) != 1:
        raise SourceDownloadError(
            f"Materials Project returned {len(documents)} records for {identifier}; expected exactly one"
        )
    document = documents[0]
    resolved_identifier = str(_get_field(document, "material_id"))
    if resolved_identifier.lower() != identifier:
        raise SourceDownloadError(
            f"Materials Project resolved {identifier} to unexpected identifier {resolved_identifier}"
        )
    structure = _structure_from_dict(_get_field(document, "structure"))
    raw = _canonical_json(_jsonable(structure.as_dict()))
    builder_meta = _jsonable(_get_field(document, "builder_meta"))
    source = {
        "database_version": database_version,
        "record_last_updated": _jsonable(_get_field(document, "last_updated")),
        "formula_pretty": _get_field(document, "formula_pretty"),
        "deprecated": _get_field(document, "deprecated"),
        "batch_id": _jsonable(_get_field(document, "batch_id")),
        "builder_meta": builder_meta,
        "structure_origin": _structure_origin(_get_field(document, "origins")),
        "material_url": f"https://materialsproject.org/materials/{resolved_identifier}",
        "citation_url": "https://materialsproject.org/about/cite",
        "endpoint": "https://api.materialsproject.org/materials/summary/",
        "fields": fields,
        "structure_state": "final",
    }
    return _Acquisition(
        structure=structure,
        resolved_identifier=resolved_identifier,
        source=source,
        client={"name": "mp-api", "version": _package_version("mp-api")},
        raw_sha256=_sha256(raw),
    )


def _validate_https_url(url: str, allowed_hosts: frozenset[str]) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname is None:
        raise SourceDownloadError("source URL must use HTTPS")
    if parsed.username is not None or parsed.password is not None or parsed.port is not None:
        raise SourceDownloadError("source URL must not contain credentials or a custom port")
    if parsed.hostname.lower() not in allowed_hosts:
        raise SourceDownloadError(f"source URL host is not allowed: {parsed.hostname}")


class _SafeRedirectHandler(HTTPRedirectHandler):
    def __init__(self, allowed_hosts: frozenset[str]):
        super().__init__()
        self._allowed_hosts = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        _validate_https_url(newurl, self._allowed_hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_url(url: str, *, allowed_hosts: frozenset[str], max_bytes: int) -> bytes:
    _validate_https_url(url, allowed_hosts)
    request = Request(url, headers={"User-Agent": f"CSSlib/{_package_version('csslib')}"})
    opener = build_opener(_SafeRedirectHandler(allowed_hosts))
    try:
        with opener.open(request, timeout=30) as response:
            length = response.headers.get("Content-Length")
            if length is not None and int(length) > max_bytes:
                raise SourceDownloadError(f"source response exceeds the {max_bytes}-byte safety limit")
            data = response.read(max_bytes + 1)
    except SourceDownloadError:
        raise
    except (HTTPError, URLError, OSError, ValueError) as exc:
        raise SourceDownloadError(f"source request failed: {exc}") from exc
    if len(data) > max_bytes:
        raise SourceDownloadError(f"source response exceeds the {max_bytes}-byte safety limit")
    return data


def _aflow_files(value: Any) -> list[str]:
    if isinstance(value, str):
        values = value.split(",")
    elif isinstance(value, list | tuple):
        values = [str(item) for item in value]
    else:
        raise SourceDownloadError("AFLOW record has no valid files list")
    files = sorted({item.strip() for item in values if item.strip()})
    for filename in files:
        pure = PurePosixPath(filename)
        if len(pure.parts) != 1 or not _AFLOW_FILE.fullmatch(filename):
            raise SourceDownloadError(f"AFLOW returned an unsafe filename: {filename!r}")
    return files


def _select_aflow_structure_file(files: list[str]) -> str:
    if "CONTCAR.relax" in files:
        return "CONTCAR.relax"
    cif_files = [filename for filename in files if filename.lower().endswith(".cif")]
    if len(cif_files) == 1:
        return cif_files[0]
    if not cif_files:
        raise SourceDownloadError("AFLOW entry exposes neither CONTCAR.relax nor a CIF file")
    raise SourceDownloadError(
        "AFLOW entry exposes multiple CIF files and no canonical CONTCAR.relax; refusing to guess"
    )


def _aflow_file_url(aurl: Any, filename: str) -> str:
    if not _AFLOW_FILE.fullmatch(filename) or len(PurePosixPath(filename).parts) != 1:
        raise SourceDownloadError(f"AFLOW returned an unsafe filename: {filename!r}")
    if not isinstance(aurl, str) or ":" not in aurl:
        raise SourceDownloadError("AFLOW record contains an invalid AURL")
    if any(character in aurl for character in "\\?#\r\n\t") or "%" in aurl:
        raise SourceDownloadError("AFLOW record contains an unsafe AURL")
    host, raw_path = aurl.split(":", 1)
    host = host.lower()
    if host not in _AFLOW_FILE_HOSTS:
        raise SourceDownloadError(f"AFLOW AURL host is not allowed: {host}")
    decoded_path = unquote(raw_path).lstrip("/")
    pure = PurePosixPath(decoded_path)
    if not pure.parts or pure.parts[0] != "AFLOWDATA" or ".." in pure.parts:
        raise SourceDownloadError("AFLOW AURL must remain inside AFLOWDATA")
    if any(not part or part in {".", ".."} for part in pure.parts):
        raise SourceDownloadError("AFLOW AURL contains an unsafe path segment")
    encoded_path = "/".join(quote(part, safe="-._~:") for part in pure.parts)
    url = f"https://{host}/{encoded_path}/{quote(filename, safe='-._~:')}"
    _validate_https_url(url, _AFLOW_FILE_HOSTS)
    return url


def _aflow_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("data"), list):
        records = payload["data"]
    elif isinstance(payload, dict):
        records = [value for value in payload.values() if isinstance(value, dict)]
    else:
        records = []
    return [record for record in records if isinstance(record, dict)]


def _fetch_aflow(identifier: str) -> _Acquisition:
    fields = [
        "aurl",
        "files",
        "data_api",
        "aflowlib_version",
        "aflowlib_date",
        "aflow_version",
        "compound",
    ]
    summons = f"auid('{identifier}')," + ",".join(fields) + ",$paging(1,1),format(json)"
    query_url = "https://aflow.org/API/aflux/?" + quote(summons, safe="(),'$:._-")
    metadata_bytes = _read_url(
        query_url,
        allowed_hosts=_AFLOW_QUERY_HOSTS,
        max_bytes=_MAX_AFLOW_METADATA_BYTES,
    )
    try:
        records = _aflow_records(json.loads(metadata_bytes.decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourceDownloadError("AFLOW returned invalid JSON metadata") from exc
    if len(records) != 1:
        raise SourceDownloadError(f"AFLOW returned {len(records)} records for {identifier}; expected exactly one")
    record = records[0]
    resolved_identifier = str(record.get("auid", "")).lower()
    if resolved_identifier != identifier:
        raise SourceDownloadError(f"AFLOW returned unexpected AUID {resolved_identifier!r}")
    files = _aflow_files(record.get("files"))
    filename = _select_aflow_structure_file(files)
    file_url = _aflow_file_url(record.get("aurl"), filename)
    structure_bytes = _read_url(
        file_url,
        allowed_hosts=_AFLOW_FILE_HOSTS,
        max_bytes=_MAX_STRUCTURE_BYTES,
    )
    structure = _structure_from_bytes(structure_bytes, filename)
    source = {
        "query_endpoint": "https://aflow.org/API/aflux/",
        "aurl": record.get("aurl"),
        "structure_file": filename,
        "structure_file_url": file_url,
        "data_api": record.get("data_api"),
        "aflowlib_version": record.get("aflowlib_version"),
        "aflowlib_date": record.get("aflowlib_date"),
        "aflow_version": record.get("aflow_version"),
        "compound": record.get("compound"),
        "metadata_sha256": _sha256(metadata_bytes),
        "structure_state": "relaxed",
        "citations": [
            "https://doi.org/10.1016/j.commatsci.2014.05.014",
            "https://doi.org/10.1016/j.commatsci.2017.04.036",
        ],
        "usage_notice": (
            "AFLOW documentation permits repository data for scientific, academic, and non-commercial use; "
            "consult AFLOW terms before other use and cite the AFLOW/AFLUX publications."
        ),
    }
    return _Acquisition(
        structure=structure,
        resolved_identifier=resolved_identifier,
        source=source,
        client={"name": "AFLOW AFLUX REST API", "version": str(record.get("data_api") or "unknown")},
        raw_sha256=_sha256(structure_bytes),
    )


def _fetch(provider: Provider, identifier: str) -> _Acquisition:
    if provider == "materials_project":
        return _fetch_materials_project(identifier)
    return _fetch_aflow(identifier)


def _cache_paths(root: Path, request_hash: str, cif_hash: str | None = None) -> tuple[Path, Path | None]:
    if not _SHA256.fullmatch(request_hash):
        raise SourceDownloadError("cache request hash is invalid")
    if cif_hash is not None and not _SHA256.fullmatch(cif_hash):
        raise SourceDownloadError("cached structure hash is invalid")
    reference = root / "refs" / f"{request_hash}.json"
    artifact = None if cif_hash is None else root / "objects" / cif_hash[:2] / f"{cif_hash}.cif"
    return reference, artifact


def _load_cache(
    root: Path,
    request_hash: str,
    identity: dict[str, Any],
) -> tuple[bytes, dict[str, Any]] | None:
    reference, _ = _cache_paths(root, request_hash)
    if not reference.exists():
        return None
    try:
        record = json.loads(reference.read_text(encoding="utf-8"))
        if record.get("schema_version") != _CACHE_SCHEMA_VERSION or record.get("request") != identity:
            raise SourceDownloadError("cached source reference has an incompatible schema or identity")
        cif_hash = record["provenance"]["structure"]["cif_sha256"]
        _, artifact = _cache_paths(root, request_hash, cif_hash)
        assert artifact is not None
        data = artifact.read_bytes()
    except SourceDownloadError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SourceDownloadError(
            "cached source record is corrupt; use refresh_cache=True after inspecting the cache"
        ) from exc
    if _sha256(data) != cif_hash:
        raise SourceDownloadError(
            "cached structure checksum does not match its content; use refresh_cache=True after inspecting the cache"
        )
    _structure_from_bytes(data, "cached.cif")
    return data, record["provenance"]


def _store_cache(
    root: Path,
    request_hash: str,
    identity: dict[str, Any],
    cif_bytes: bytes,
    provenance: dict[str, Any],
) -> None:
    cif_hash = provenance["structure"]["cif_sha256"]
    reference, artifact = _cache_paths(root, request_hash, cif_hash)
    assert artifact is not None
    if artifact.exists():
        if _sha256(artifact.read_bytes()) != cif_hash:
            _atomic_write(artifact, cif_bytes, overwrite=True)
    else:
        _atomic_write(artifact, cif_bytes, overwrite=False)
    cache_record = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "request": identity,
        "provenance": provenance,
    }
    _atomic_write(reference, _canonical_json(cache_record), overwrite=True)


def _build_provenance(
    provider: Provider,
    identifier: str,
    request_hash: str,
    acquisition: _Acquisition,
    cif_bytes: bytes,
    structure_json: bytes,
) -> dict[str, Any]:
    structure = acquisition.structure
    return {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "provider": provider,
        "requested_identifier": identifier,
        "resolved_identifier": acquisition.resolved_identifier,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "request_sha256": request_hash,
        "source": _jsonable(acquisition.source),
        "client": acquisition.client,
        "structure": {
            "formula": structure.composition.reduced_formula,
            "sites": len(structure),
            "ordered": bool(structure.is_ordered),
            "raw_sha256": acquisition.raw_sha256,
            "structure_json_sha256": _sha256(structure_json),
            "cif_sha256": _sha256(cif_bytes),
        },
    }


def download_structure(
    provider: str,
    material_id: str,
    output_path: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str],
    refresh_cache: bool = False,
    overwrite_output: bool = False,
) -> dict[str, Any]:
    """Download one final/relaxed structure with provenance and a safe cache.

    Args:
        provider: ``materials_project`` (or ``mp``) or ``aflow``.
        material_id: A Materials Project material ID or AFLOW AUID.
        output_path: Explicit destination CIF path.  Its parent must exist.
        cache_dir: Local cache directory.  Cache keys never include credentials.
        refresh_cache: Fetch the current provider record even when cached.
        overwrite_output: Explicitly permit replacing the CIF and provenance sidecar.

    Returns:
        A JSON-serializable acquisition summary.  No credential value is returned.
    """

    normalized_provider, identifier = _normalize_request(provider, material_id)
    output, sidecar = _output_paths(output_path)
    for path in (output, sidecar):
        if path.exists() and not overwrite_output:
            raise SourceDownloadError(f"refusing to overwrite existing file: {path}")

    root = _cache_root(cache_dir)
    request_hash, identity = _request_key(normalized_provider, identifier)
    cached = None if refresh_cache else _load_cache(root, request_hash, identity)
    cache_hit = cached is not None
    if cached is not None:
        cif_bytes, provenance = cached
    else:
        acquisition = _fetch(normalized_provider, identifier)
        cif_bytes, structure_json = _serialize_structure(acquisition.structure)
        provenance = _build_provenance(
            normalized_provider,
            identifier,
            request_hash,
            acquisition,
            cif_bytes,
            structure_json,
        )
        _store_cache(root, request_hash, identity, cif_bytes, provenance)

    sidecar_bytes = _canonical_json(provenance)
    _atomic_write_pair(
        output,
        cif_bytes,
        sidecar,
        sidecar_bytes,
        overwrite=overwrite_output,
    )
    return {
        "status": "cache_hit" if cache_hit else "downloaded",
        "provider": normalized_provider,
        "identifier": identifier,
        "resolved_identifier": provenance["resolved_identifier"],
        "cif_path": str(output),
        "provenance_path": str(sidecar),
        "cif_sha256": provenance["structure"]["cif_sha256"],
        "formula": provenance["structure"]["formula"],
        "sites": provenance["structure"]["sites"],
        "cache_hit": cache_hit,
        "cache_request_sha256": request_hash,
    }


__all__ = ["SourceDownloadError", "download_structure"]
