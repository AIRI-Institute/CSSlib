"""Implementation of safe CSSlib agent operations.

The module deliberately keeps scientific planning separate from expensive or
remote side effects.  Every mutating operation revalidates its corresponding
plan fingerprint before it starts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from contextlib import contextmanager
from decimal import Decimal, ROUND_FLOOR
from itertools import product
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from csslib.agent.models import CSSGenerationRequest, CalculationRequest, DatasetRequest


SAFE_CONFIGURATION_LIMIT = 100_000
WARNING_CONFIGURATION_LIMIT = 1_000_000
SAFE_STORAGE_LIMIT = 2 * 1024**3
WARNING_STORAGE_LIMIT = 20 * 1024**3
MAX_PERCENT_GRID_POINTS = 10_000
MAX_ESTIMATION_TRANSITIONS = 5_000_000

_ACTIVE_CALCULATORS: dict[str, Any] = {}


class ToolSafetyError(ValueError):
    """Raised when an agent request is incomplete, stale, or unsafe."""


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _existing_directory(value: str, *, field: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ToolSafetyError(f"{field} must point to an existing directory: {path}")
    return path


def _existing_path(value: str, *, field: str, base: Path | None = None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() and base is not None:
        path = base / path
    path = path.resolve()
    if not path.exists():
        raise ToolSafetyError(f"{field} does not exist: {path}")
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _parse_supercell(value: str) -> tuple[int, int, int]:
    return tuple(int(part) for part in value.split("x"))  # type: ignore[return-value]


def _load_structure(cif_path: Path):
    try:
        from pymatgen.core import Structure
    except ImportError as exc:
        raise ToolSafetyError(
            "pymatgen is required for CIF inspection; install CSSlib project dependencies first"
        ) from exc
    try:
        structure = Structure.from_file(cif_path)
    except Exception as exc:
        raise ToolSafetyError(f"failed to parse CIF {cif_path}: {exc}") from exc
    if not structure.is_ordered:
        raise ToolSafetyError(
            "the CIF contains partially occupied/disordered sites; CSS generation requires an ordered input structure"
        )
    return structure


def _species_counts(structure: Any) -> Counter[str]:
    return Counter(site.specie.symbol for site in structure.sites)


def inspect_cif(cif_path: str) -> dict[str, Any]:
    """Inspect a CIF without writing files or starting enumeration."""

    path = _existing_path(cif_path, field="cif_path")
    if not path.is_file():
        raise ToolSafetyError(f"cif_path must point to a file: {path}")
    structure = _load_structure(path)
    counts = _species_counts(structure)
    space_group: dict[str, Any] | None = None
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        analyzer = SpacegroupAnalyzer(structure)
        space_group = {
            "number": analyzer.get_space_group_number(),
            "symbol": analyzer.get_space_group_symbol(),
        }
    except Exception:
        space_group = None
    return {
        "cif_path": str(path),
        "sha256": _sha256_file(path),
        "formula": structure.composition.reduced_formula,
        "cell_atoms": len(structure),
        "species_counts": dict(sorted(counts.items())),
        "ordered": True,
        "space_group": space_group,
        "substitution_scope": (
            "CSSlib currently targets all CIF sites of a chemical species; selecting only one "
            "Wyckoff/site subset of that species is not exposed by this tool."
        ),
    }


def _percent_points(minimum: Decimal, maximum: Decimal, step: Decimal) -> list[Decimal]:
    span = maximum - minimum
    count = int((span / step).to_integral_value(rounding=ROUND_FLOOR)) + 1
    if count > MAX_PERCENT_GRID_POINTS:
        raise ToolSafetyError(
            f"percentage grid has {count} points; maximum supported planning grid is {MAX_PERCENT_GRID_POINTS}"
        )
    return [minimum + step * index for index in range(count)]


def _allowed_atom_counts(points: list[Decimal], basis_atoms: int) -> list[int]:
    counts = {
        int(((point * basis_atoms) / Decimal(100)).to_integral_value(rounding=ROUND_FLOOR))
        for point in points
    }
    return sorted(counts)


def _group_configuration_count(total_sites: int, allowed_sets: list[list[int]]) -> tuple[int, int]:
    """Return valid composition vectors and raw labelled configurations.

    Dynamic programming chooses disjoint sites for each target species.  This
    is exactly the multinomial raw count before symmetry merging, without ever
    materializing individual structures.
    """

    composition_dp: dict[int, int] = {0: 1}
    configuration_dp: dict[int, int] = {0: 1}
    for allowed in allowed_sets:
        transitions = len(composition_dp) * len(allowed)
        if transitions > MAX_ESTIMATION_TRANSITIONS:
            raise ToolSafetyError(
                f"estimation grid requires at least {transitions} state transitions for one source species; "
                "increase step_percent or reduce the range before estimating"
            )
        next_compositions: dict[int, int] = defaultdict(int)
        next_configurations: dict[int, int] = defaultdict(int)
        for used, vector_count in composition_dp.items():
            for count in allowed:
                if used + count <= total_sites:
                    next_compositions[used + count] += vector_count
        for used, ways in configuration_dp.items():
            for count in allowed:
                if used + count <= total_sites:
                    next_configurations[used + count] += ways * math.comb(total_sites - used, count)
        composition_dp = dict(next_compositions)
        configuration_dp = dict(next_configurations)
    return sum(composition_dp.values()), sum(configuration_dp.values())


def _estimate_payload(request: CSSGenerationRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    workdir = _existing_directory(request.workdir, field="workdir")
    cif_path = _existing_path(request.cif_path, field="cif_path", base=workdir)
    if not cif_path.is_file():
        raise ToolSafetyError(f"cif_path must point to a file: {cif_path}")

    structure = _load_structure(cif_path)
    cell_counts = _species_counts(structure)
    scale = math.prod(_parse_supercell(request.supercell))
    total_atoms = len(structure) * scale
    supercell_counts = {name: count * scale for name, count in cell_counts.items()}
    targets = {item.target_species for item in request.substitutions}
    known_species = set(cell_counts) | targets
    unknown_fictive = sorted(set(request.fictive_atoms) - known_species)
    if unknown_fictive:
        raise ToolSafetyError(
            "fictive_atoms contains species absent from the CIF and substitution targets: "
            + ", ".join(unknown_fictive)
        )

    substitution_details: list[dict[str, Any]] = []
    allowed_by_source: dict[str, list[list[int]]] = defaultdict(list)
    for substitution in request.substitutions:
        if substitution.source_species not in supercell_counts:
            available = ", ".join(sorted(supercell_counts))
            raise ToolSafetyError(
                f"source species {substitution.source_species!r} is absent from the CIF; available: {available}"
            )
        source_atoms = supercell_counts[substitution.source_species]
        basis_atoms = total_atoms if substitution.percentage_basis == "total_atoms" else source_atoms
        requested_points = _percent_points(
            substitution.min_percent,
            substitution.max_percent,
            substitution.step_percent,
        )
        allowed = _allowed_atom_counts(requested_points, basis_atoms)
        if allowed[-1] > source_atoms:
            raise ToolSafetyError(
                f"{substitution.source_species}->{substitution.target_species} requests up to {allowed[-1]} atoms, "
                f"but only {source_atoms} source atoms exist in the supercell"
            )
        if substitution.max_percent > 0 and allowed == [0]:
            raise ToolSafetyError(
                f"{substitution.source_species}->{substitution.target_species} maps entirely to zero atoms; "
                "increase the supercell or requested percentages"
            )
        actual_percent = [str((Decimal(value) * 100 / Decimal(basis_atoms)).normalize()) for value in allowed]
        allowed_by_source[substitution.source_species].append(allowed)
        substitution_details.append(
            {
                "source_species": substitution.source_species,
                "target_species": substitution.target_species,
                "percentage_basis": substitution.percentage_basis,
                "basis_atoms": basis_atoms,
                "requested_grid_points": len(requested_points),
                "allowed_atom_counts": allowed,
                "actual_percentages": actual_percent,
                "collapsed_grid_points": len(requested_points) - len(allowed),
            }
        )

    composition_vectors = 1
    raw_configurations = 1
    group_details: list[dict[str, Any]] = []
    for source, allowed_sets in sorted(allowed_by_source.items()):
        vectors, configurations = _group_configuration_count(supercell_counts[source], allowed_sets)
        if vectors == 0:
            raise ToolSafetyError(
                f"the combined minimum substitutions for {source} exceed its {supercell_counts[source]} sites"
            )
        composition_vectors *= vectors
        raw_configurations *= configurations
        group_details.append(
            {
                "source_species": source,
                "source_sites": supercell_counts[source],
                "valid_composition_vectors": str(vectors),
                "raw_configurations_before_symmetry": str(configurations),
            }
        )

    bytes_per_structure = 4096 + total_atoms * 512
    storage_upper = raw_configurations * bytes_per_structure
    if raw_configurations <= SAFE_CONFIGURATION_LIMIT and storage_upper <= SAFE_STORAGE_LIMIT:
        risk = "safe"
    elif raw_configurations <= WARNING_CONFIGURATION_LIMIT and storage_upper <= WARNING_STORAGE_LIMIT:
        risk = "warning"
    else:
        risk = "critical"

    normalized_request = request.model_dump(mode="json")
    normalized_request["workdir"] = str(workdir)
    normalized_request["cif_path"] = str(cif_path)
    fingerprint_payload = {
        "request": normalized_request,
        "cif_sha256": _sha256_file(cif_path),
        "csslib_agent_schema": 1,
    }
    estimate_id = _canonical_hash(fingerprint_payload)
    estimate = {
        "estimate_id": estimate_id,
        "risk": risk,
        "requires_explicit_confirmation": risk != "safe",
        "warning": (
            "This is an upper bound before symmetry reduction. The exact symmetry-reduced count is only known "
            "after Supercell enumeration; generation may require substantially less storage, but must be planned "
            "against this bound."
        ),
        "cif_path": str(cif_path),
        "cif_sha256": fingerprint_payload["cif_sha256"],
        "cell_atoms": len(structure),
        "supercell_atoms": total_atoms,
        "supercell_species_counts": dict(sorted(supercell_counts.items())),
        "composition_vectors": str(composition_vectors),
        "raw_configurations_before_symmetry": str(raw_configurations),
        "estimated_uncompressed_storage_upper_bytes": str(storage_upper),
        "estimated_bytes_per_structure": bytes_per_structure,
        "substitutions": substitution_details,
        "source_groups": group_details,
        "result_path": str(workdir / "results" / request.result_name),
    }
    internal = {
        "workdir": workdir,
        "cif_path": cif_path,
        "total_atoms": total_atoms,
        "allowed": [detail["allowed_atom_counts"] for detail in substitution_details],
    }
    return estimate, internal


def estimate_css_space(request: CSSGenerationRequest | dict[str, Any]) -> dict[str, Any]:
    """Estimate a requested CSS before any output directory is created."""

    model = request if isinstance(request, CSSGenerationRequest) else CSSGenerationRequest.model_validate(request)
    estimate, _ = _estimate_payload(model)
    return estimate


def generate_css(
    request: CSSGenerationRequest | dict[str, Any],
    estimate_id: str,
    confirmed_large_space: bool = False,
) -> dict[str, Any]:
    """Generate CSS only from a matching, current estimate.

    ``confirmed_large_space`` may be true only after the user explicitly
    accepts the reported warning/critical estimate.
    """

    model = request if isinstance(request, CSSGenerationRequest) else CSSGenerationRequest.model_validate(request)
    estimate, internal = _estimate_payload(model)
    if estimate_id != estimate["estimate_id"]:
        raise ToolSafetyError("estimate_id is stale or belongs to different parameters/CIF content; estimate again")
    if estimate["requires_explicit_confirmation"] and not confirmed_large_space:
        raise ToolSafetyError(
            "large-space confirmation is required; show the estimate to the user and obtain explicit confirmation"
        )
    result_path = Path(estimate["result_path"])
    if result_path.exists():
        raise ToolSafetyError(
            f"result path already exists and agent overwrite is disabled: {result_path}; choose a new result_name"
        )

    config_dir = internal["workdir"] / ".csslib-agent"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"css-{estimate_id}.json"
    substitutions = []
    for item, allowed in zip(model.substitutions, internal["allowed"]):
        substitutions.append(
            {
                "specie_to_substitute": item.source_species,
                "substitute_with": item.target_species,
                "substitution_low_limit": min(allowed) / internal["total_atoms"],
                "substitution_high_limit": max(allowed) / internal["total_atoms"],
                "substitution_allowed_natoms": allowed,
            }
        )
    config = {
        "result_dir": model.result_name,
        "structure_filename": str(internal["cif_path"]),
        "supercell": model.supercell,
        "num_workers": model.num_workers,
        "fictive_atoms": model.fictive_atoms,
        "symmetry_tolerance": model.symmetry_tolerance,
        "substitution": substitutions,
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    try:
        from csslib.css import CSS
    except ImportError as exc:
        raise ToolSafetyError("CSSlib runtime dependencies are not installed") from exc
    with _working_directory(internal["workdir"]):
        CSS(str(config_path), rewrite_results=False).generate_css()

    manifest_path = result_path / "agent_generation_manifest.json"
    manifest_path.write_text(
        json.dumps({"request": model.model_dump(mode="json"), "estimate": estimate}, indent=2),
        encoding="utf-8",
    )
    return {
        "status": "completed",
        "estimate_id": estimate_id,
        "result_path": str(result_path),
        "config_path": str(config_path),
        "manifest_path": str(manifest_path),
    }


def _load_dataframe(path: Path):
    try:
        from csslib.tools.dataloader import DataLoader
    except ImportError as exc:
        raise ToolSafetyError("CSSlib dataset dependencies are not installed") from exc
    loader = DataLoader(
        str(path),
        save_loaded_data=False,
        copy_unloaded_data=False,
    )
    return loader.get_df().copy()


def build_dataset(request: DatasetRequest | dict[str, Any]) -> dict[str, Any]:
    """Select a reproducible dataset and optionally append it to an existing one."""

    model = request if isinstance(request, DatasetRequest) else DatasetRequest.model_validate(request)
    source = _existing_path(model.source_path, field="source_path")
    output = Path(model.output_path).expanduser().resolve()
    if output.suffixes[-2:] != [".pkl", ".gz"]:
        raise ToolSafetyError("output_path must end with .pkl.gz")
    if output.exists() and not model.overwrite_output:
        raise ToolSafetyError(f"output already exists and overwrite_output is false: {output}")

    frame = _load_dataframe(source)
    source_rows = len(frame)
    if model.symmetry is not None:
        if "space_group_no" not in frame.columns:
            raise ToolSafetyError("dataset does not contain required space_group_no metadata")
        if model.symmetry.relation == "at_least":
            frame = frame.loc[frame["space_group_no"] >= model.symmetry.threshold]
        else:
            frame = frame.loc[frame["space_group_no"] <= model.symmetry.threshold]
    after_symmetry = len(frame)
    if model.random_count is not None:
        if model.random_count > len(frame):
            raise ToolSafetyError(
                f"random_count={model.random_count} exceeds {len(frame)} candidates after filtering"
            )
        frame = frame.sample(n=model.random_count, random_state=model.random_seed)
    selected_rows = len(frame)

    appended_rows = 0
    if model.append_to is not None:
        append_path = _existing_path(model.append_to, field="append_to")
        existing = _load_dataframe(append_path)
        appended_rows = len(existing)
        try:
            import pandas as pd
        except ImportError as exc:
            raise ToolSafetyError("pandas is required for dataset selection") from exc
        frame = pd.concat([existing, frame], ignore_index=True)
    else:
        frame = frame.reset_index(drop=True)

    rows_before_deduplication = len(frame)
    if model.deduplicate_by != "none":
        if model.deduplicate_by not in frame.columns:
            raise ToolSafetyError(f"cannot deduplicate: column {model.deduplicate_by!r} is absent")
        frame = frame.drop_duplicates(subset=[model.deduplicate_by], keep="first").reset_index(drop=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(output)
    return {
        "status": "completed",
        "source_rows": source_rows,
        "rows_after_symmetry_filter": after_symmetry,
        "newly_selected_rows": selected_rows,
        "existing_rows_appended": appended_rows,
        "duplicates_removed": rows_before_deduplication - len(frame),
        "output_rows": len(frame),
        "output_path": str(output),
        "random_seed": model.random_seed if model.random_count is not None else None,
    }


def _dataset_snapshot(path: Path) -> dict[str, Any]:
    if path.is_file():
        stat = path.stat()
        return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    files = []
    for item in sorted(path.glob("*.pkl.gz")):
        stat = item.stat()
        files.append({"name": item.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    if not files:
        raise ToolSafetyError(f"dataset directory contains no .pkl.gz files: {path}")
    return {"path": str(path), "files": files}


def _validate_relative_outputs(paths: list[str] | None) -> None:
    if paths is None:
        return
    for value in paths:
        pure = PurePosixPath(value.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts:
            raise ToolSafetyError(f"loading_files entries must be relative and cannot contain '..': {value}")


def _calculation_plan(request: CalculationRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    dataset = _existing_path(request.dataset_path, field="dataset_path")
    input_paths = [_existing_path(value, field="input_paths") for value in request.input_paths]
    _validate_relative_outputs(request.loading_files)
    resolved_remote: dict[str, Any] | None = None
    auth_status: dict[str, Any] | None = None
    if request.remote is not None:
        remote = request.remote
        key_path = None
        host_keys_path = None
        if remote.key_filename is not None:
            key_path = _existing_path(remote.key_filename, field="key_filename")
            if not key_path.is_file():
                raise ToolSafetyError("key_filename must point to a private-key file")
        if remote.host_keys_path is not None:
            host_keys_path = _existing_path(remote.host_keys_path, field="host_keys_path")
            if not host_keys_path.is_file():
                raise ToolSafetyError("host_keys_path must point to a known_hosts file")
        secret_env = remote.password_env or remote.passphrase_env
        if secret_env is not None and not os.environ.get(secret_env):
            raise ToolSafetyError(
                f"required environment variable {secret_env} is not set in the MCP server environment; "
                "set it outside chat and restart/reload the plugin"
            )
        resolved_remote = {
            "key_filename": str(key_path) if key_path else None,
            "host_keys_path": str(host_keys_path) if host_keys_path else None,
        }
        auth_status = {
            "mode": remote.auth_mode,
            "secret_source": secret_env or "SSH agent / standard OpenSSH key discovery",
            "secret_value_exposed": False,
        }

    data_frame = _load_dataframe(dataset)
    snapshot = _dataset_snapshot(dataset)
    normalized = request.model_dump(mode="json")
    normalized["dataset_path"] = str(dataset)
    normalized["input_paths"] = [str(path) for path in input_paths]
    plan_id = _canonical_hash({"request": normalized, "dataset_snapshot": snapshot, "schema": 1})
    plan = {
        "plan_id": plan_id,
        "requires_explicit_confirmation": True,
        "engine": request.engine,
        "structures": len(data_frame),
        "target_mode": request.target_mode,
        "remote_server": request.remote.server if request.remote else None,
        "launcher": request.command.launcher,
        "binary": request.command.binary,
        "max_workers": request.max_workers,
        "execution_path": request.execution_path,
        "local_result_path": str(Path(request.local_result_path).expanduser().resolve()),
        "dataset_snapshot": snapshot,
        "authentication": auth_status,
        "warning": (
            "This operation launches external calculations and can consume substantial compute allocation. "
            "Confirm the dataset size, executable, resource request, paths, and remote host before launch."
        ),
    }
    internal = {
        "dataset": dataset,
        "input_paths": input_paths,
        "resolved_remote": resolved_remote,
    }
    return plan, internal


def plan_calculation(request: CalculationRequest | dict[str, Any]) -> dict[str, Any]:
    """Validate and preview a calculation without connecting or launching."""

    model = request if isinstance(request, CalculationRequest) else CalculationRequest.model_validate(request)
    plan, _ = _calculation_plan(model)
    return plan


def _build_command(request: CalculationRequest):
    from csslib.tools.calculations.cmd import MPI, SLURM

    spec = request.command
    if spec.launcher == "mpi":
        return MPI(prefix=spec.prefix or "mpirun", cores_number=spec.cores_number, binary=spec.binary)
    return SLURM(
        prefix=spec.prefix or "sbatch",
        partition=spec.partition,
        binary=spec.binary,
        nodes=spec.nodes or 1,
        ntasks=spec.ntasks,
        cpu_per_task=spec.cpu_per_task,
        mem=spec.memory,
        timelimit=spec.time_limit,
        exclude=spec.exclude_nodes,
    )


def run_calculation(
    request: CalculationRequest | dict[str, Any],
    plan_id: str,
    user_confirmed: bool,
) -> dict[str, Any]:
    """Launch a validated calculation without accepting secret values as arguments."""

    if not user_confirmed:
        raise ToolSafetyError("explicit user confirmation is required before launching calculations")
    model = request if isinstance(request, CalculationRequest) else CalculationRequest.model_validate(request)
    plan, internal = _calculation_plan(model)
    if plan_id != plan["plan_id"]:
        raise ToolSafetyError("plan_id is stale or belongs to different parameters/dataset; plan again")

    try:
        from csslib.tools.calculations.calculator import EspressoCalculator, VaspCalculator
        from csslib.tools.calculations.remote import RemoteConfiguration
    except ImportError as exc:
        raise ToolSafetyError("CSSlib calculation dependencies are not installed") from exc

    connection = None
    if model.remote is not None:
        resolved = internal["resolved_remote"]
        connection = RemoteConfiguration(
            server_ip=model.remote.server,
            username=model.remote.username,
            port=model.remote.port,
            password=os.environ.get(model.remote.password_env) if model.remote.password_env else None,
            passphrase=os.environ.get(model.remote.passphrase_env) if model.remote.passphrase_env else None,
            key_filename=resolved["key_filename"],
            host_keys_path=resolved["host_keys_path"],
            use_sftp=model.remote.use_sftp,
        )

    common = {
        "data": str(internal["dataset"]),
        "cmd": _build_command(model),
        "remote_path": model.execution_path,
        "local_path": str(Path(model.local_result_path).expanduser().resolve()),
        "input_paths": [str(path) for path in internal["input_paths"]],
        "loading_files": model.loading_files,
        "connection_config": connection,
        "use_local": model.target_mode == "local",
        "max_workers": model.max_workers,
    }
    if model.engine == "vasp":
        calculator = VaspCalculator(
            **common,
            assemble_potcar=model.assemble_potcar,
            potcar_dir=model.potcar_dir,
            potcar_map=model.potcar_map,
        )
    else:
        calculator = EspressoCalculator(**common)
    calculator.run(nonblocking=True, force=False, one_connection_per_server=True)
    _ACTIVE_CALCULATORS[plan_id] = calculator
    return {
        "status": "submitted",
        "plan_id": plan_id,
        "structures": plan["structures"],
        "target_mode": model.target_mode,
        "local_result_path": plan["local_result_path"],
        "note": "The CSSlib nonblocking scheduler is running inside the MCP server process.",
    }
