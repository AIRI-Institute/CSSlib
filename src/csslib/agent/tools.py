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
import shutil
import shlex
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
from itertools import product
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from csslib.agent.models import (
    CSSGenerationRequest,
    CalculationRequest,
    DatasetRequest,
    StructureDownloadRequest,
)


SAFE_CONFIGURATION_LIMIT = 100_000
WARNING_CONFIGURATION_LIMIT = 1_000_000
SAFE_STORAGE_LIMIT = 2 * 1024**3
WARNING_STORAGE_LIMIT = 20 * 1024**3
SAFE_PLANNING_MEMORY_LIMIT = 4 * 1024**3
WARNING_PLANNING_MEMORY_LIMIT = 16 * 1024**3
MAX_PERCENT_GRID_POINTS = 10_000
MAX_ESTIMATION_TRANSITIONS = 5_000_000
MAX_CONSTRAINED_COMPOSITION_VECTORS = 100_000
MAX_SUPERCELL_ATOMS = 1_000_000
PREFLIGHT_TTL_SECONDS = 15 * 60

_ACTIVE_CALCULATORS: dict[str, Any] = {}
_PREFLIGHTS: dict[str, dict[str, Any]] = {}
_CALCULATION_LOCK = threading.RLock()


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


def _acquisition_provenance(cif_path: Path, cif_sha256: str) -> dict[str, Any] | None:
    sidecar = cif_path.with_name(cif_path.name + ".provenance.json")
    if not sidecar.exists():
        return None
    if not sidecar.is_file() or sidecar.stat().st_size > 2 * 1024**2:
        raise ToolSafetyError(f"CIF provenance sidecar is not a regular file below 2 MiB: {sidecar}")
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        recorded_hash = record["structure"]["cif_sha256"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ToolSafetyError(f"CIF provenance sidecar is invalid: {sidecar}: {exc}") from exc
    if recorded_hash != cif_sha256:
        raise ToolSafetyError(
            "CIF provenance checksum does not match the current structure; refresh/re-download or remove the stale sidecar"
        )
    return {
        "path": str(sidecar),
        "sha256": _sha256_file(sidecar),
        "provider": record.get("provider"),
        "requested_identifier": record.get("requested_identifier"),
        "resolved_identifier": record.get("resolved_identifier"),
        "retrieved_at": record.get("retrieved_at"),
    }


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
    cif_sha256 = _sha256_file(path)
    provenance = _acquisition_provenance(path, cif_sha256)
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
        "sha256": cif_sha256,
        "acquisition_provenance": provenance,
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


def download_structure(request: StructureDownloadRequest | dict[str, Any]) -> dict[str, Any]:
    """Download a fixed-provider structure using environment-only credentials and provenance cache."""

    model = (
        request
        if isinstance(request, StructureDownloadRequest)
        else StructureDownloadRequest.model_validate(request)
    )
    from csslib.agent.sources import download_structure as download

    return download(
        provider=model.provider,
        material_id=model.material_id,
        output_path=model.output_path,
        cache_dir=model.cache_dir,
        refresh_cache=model.refresh_cache,
        overwrite_output=model.overwrite_output,
    )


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


def _enumerate_constrained_count_vectors(
    request: CSSGenerationRequest,
    allowed_sets: list[list[int]],
    supercell_counts: dict[str, int],
) -> list[tuple[tuple[int, ...], int]]:
    """Enumerate composition vectors, not structures, with exact multinomial weights."""

    indices_by_source: dict[str, list[int]] = defaultdict(list)
    for index, substitution in enumerate(request.substitutions):
        indices_by_source[substitution.source_species].append(index)

    grouped_options: list[list[tuple[dict[int, int], int]]] = []
    combined_vectors = 1
    for source, indices in sorted(indices_by_source.items()):
        transitions = math.prod(len(allowed_sets[index]) for index in indices)
        if transitions > MAX_ESTIMATION_TRANSITIONS:
            raise ToolSafetyError(
                f"scientific constraints require checking {transitions} composition vectors for {source}; "
                "increase step_percent or reduce the requested ranges"
            )
        options: list[tuple[dict[int, int], int]] = []
        source_option_limit = MAX_CONSTRAINED_COMPOSITION_VECTORS // combined_vectors
        for counts in product(*(allowed_sets[index] for index in indices)):
            if sum(counts) > supercell_counts[source]:
                continue
            remaining = supercell_counts[source]
            ways = 1
            assignments: dict[int, int] = {}
            for index, count in zip(indices, counts):
                ways *= math.comb(remaining, count)
                remaining -= count
                assignments[index] = count
            options.append((assignments, ways))
            if len(options) > source_option_limit:
                raise ToolSafetyError(
                    "scientific constraints require materializing more than "
                    f"{MAX_CONSTRAINED_COMPOSITION_VECTORS} combined composition vectors; "
                    "narrow the ranges first"
                )
        if not options:
            raise ToolSafetyError(
                f"the combined minimum substitutions for {source} exceed its {supercell_counts[source]} sites"
            )
        combined_vectors *= len(options)
        grouped_options.append(options)

    vectors: list[tuple[tuple[int, ...], int]] = []
    for selected_groups in product(*grouped_options):
        counts = [0] * len(request.substitutions)
        ways = 1
        for assignments, group_ways in selected_groups:
            ways *= group_ways
            for index, count in assignments.items():
                counts[index] = count
        vectors.append((tuple(counts), ways))
    return vectors


def _final_physical_composition(
    request: CSSGenerationRequest,
    supercell_counts: dict[str, int],
    substitution_counts: tuple[int, ...],
) -> dict[str, int]:
    final_counts = Counter(supercell_counts)
    for substitution, count in zip(request.substitutions, substitution_counts):
        final_counts[substitution.source_species] -= count
        final_counts[substitution.target_species] += count
    return {
        species: count
        for species, count in sorted(final_counts.items())
        if species not in request.fictive_atoms and count
    }


def _apply_scientific_constraints(
    request: CSSGenerationRequest,
    supercell_counts: dict[str, int],
    allowed_sets: list[list[int]],
) -> tuple[list[list[int]], int, dict[str, Any]]:
    possible_species = (
        set(supercell_counts)
        | {item.target_species for item in request.substitutions}
    ) - set(request.fictive_atoms)

    oxidation_states = request.oxidation_states
    if oxidation_states is not None:
        supplied_species = set(oxidation_states)
        missing = sorted(possible_species - supplied_species)
        unknown = sorted(supplied_species - possible_species)
        if missing or unknown:
            details = []
            if missing:
                details.append("missing: " + ", ".join(missing))
            if unknown:
                details.append("unknown/fictive: " + ", ".join(unknown))
            raise ToolSafetyError(
                "oxidation_states must match all possible physical species (" + "; ".join(details) + ")"
            )

    normalized_allowed: set[tuple[tuple[str, int], ...]] | None = None
    if request.allowed_final_compositions is not None:
        normalized_allowed = set()
        for composition in request.allowed_final_compositions:
            unknown = sorted(set(composition) - possible_species)
            if unknown:
                raise ToolSafetyError(
                    "allowed_final_compositions contains unknown/fictive species: " + ", ".join(unknown)
                )
            normalized_allowed.add(
                tuple(
                    sorted(
                        (species, composition.get(species, 0))
                        for species in possible_species
                        if composition.get(species, 0)
                    )
                )
            )

    candidates = _enumerate_constrained_count_vectors(request, allowed_sets, supercell_counts)
    accepted: list[list[int]] = []
    raw_configurations = 0
    rejected_by_charge = 0
    rejected_by_composition = 0
    for vector, ways in candidates:
        composition = _final_physical_composition(request, supercell_counts, vector)
        if oxidation_states is not None:
            net_charge = sum(count * oxidation_states[species] for species, count in composition.items())
            if abs(net_charge - request.target_net_charge) > request.charge_tolerance:
                rejected_by_charge += 1
                continue
        if normalized_allowed is not None and tuple(sorted(composition.items())) not in normalized_allowed:
            rejected_by_composition += 1
            continue
        accepted.append(list(vector))
        raw_configurations += ways

    if not accepted:
        raise ToolSafetyError("no requested substitution composition satisfies the scientific constraints")
    return accepted, raw_configurations, {
        "mode": "enforce",
        "fictive_atoms_excluded_from_charge_and_composition": sorted(request.fictive_atoms),
        "candidate_composition_vectors": len(candidates),
        "accepted_composition_vectors": len(accepted),
        "rejected_by_charge": rejected_by_charge,
        "rejected_by_composition": rejected_by_composition,
    }


def _estimate_payload(request: CSSGenerationRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    workdir = _existing_directory(request.workdir, field="workdir")
    cif_path = _existing_path(request.cif_path, field="cif_path", base=workdir)
    if not cif_path.is_file():
        raise ToolSafetyError(f"cif_path must point to a file: {cif_path}")

    structure = _load_structure(cif_path)
    cell_counts = _species_counts(structure)
    scale = math.prod(_parse_supercell(request.supercell))
    total_atoms = len(structure) * scale
    if total_atoms > MAX_SUPERCELL_ATOMS:
        raise ToolSafetyError(
            f"requested supercell contains {total_atoms} atoms; safe exact planning is capped at "
            f"{MAX_SUPERCELL_ATOMS}. Reduce the supercell before estimating"
        )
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
    allowed_sets: list[list[int]] = []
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
        allowed_sets.append(allowed)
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

    candidate_composition_vectors = 1
    candidate_raw_configurations = 1
    group_details: list[dict[str, Any]] = []
    for source, source_allowed_sets in sorted(allowed_by_source.items()):
        vectors, configurations = _group_configuration_count(supercell_counts[source], source_allowed_sets)
        if vectors == 0:
            raise ToolSafetyError(
                f"the combined minimum substitutions for {source} exceed its {supercell_counts[source]} sites"
            )
        candidate_composition_vectors *= vectors
        candidate_raw_configurations *= configurations
        group_details.append(
            {
                "source_species": source,
                "source_sites": supercell_counts[source],
                "valid_composition_vectors": str(vectors),
                "raw_configurations_before_symmetry": str(configurations),
            }
        )

    allowed_combinations: list[list[int]] | None = None
    if request.constraint_mode == "enforce":
        allowed_combinations, raw_configurations, constraint_summary = _apply_scientific_constraints(
            request,
            supercell_counts,
            allowed_sets,
        )
        composition_vectors = len(allowed_combinations)
    else:
        raw_configurations = candidate_raw_configurations
        composition_vectors = candidate_composition_vectors
        constraint_summary = {
            "mode": "none",
            "explicitly_disabled": True,
            "fictive_atoms_excluded_if_constraints_are_later_enabled": sorted(request.fictive_atoms),
        }

    bytes_per_structure = 4096 + total_atoms * 512
    storage_upper = raw_configurations * bytes_per_structure
    bytes_per_planning_vector = 2048 + len(request.substitutions) * 512 + total_atoms * 64
    planning_memory_upper = (
        raw_configurations * bytes_per_planning_vector
        + request.num_workers * total_atoms * 4096
    )
    try:
        free_disk_bytes = shutil.disk_usage(workdir).free
    except OSError:
        free_disk_bytes = None
    disk_upper_bound_fits = free_disk_bytes is None or storage_upper <= free_disk_bytes
    if (
        raw_configurations <= SAFE_CONFIGURATION_LIMIT
        and storage_upper <= SAFE_STORAGE_LIMIT
        and planning_memory_upper <= SAFE_PLANNING_MEMORY_LIMIT
    ):
        risk = "safe"
    elif (
        raw_configurations <= WARNING_CONFIGURATION_LIMIT
        and storage_upper <= WARNING_STORAGE_LIMIT
        and planning_memory_upper <= WARNING_PLANNING_MEMORY_LIMIT
    ):
        risk = "warning"
    else:
        risk = "critical"
    if not disk_upper_bound_fits:
        risk = "critical"

    cif_sha256 = _sha256_file(cif_path)
    provenance = _acquisition_provenance(cif_path, cif_sha256)
    normalized_request = request.model_dump(mode="json")
    normalized_request["workdir"] = str(workdir)
    normalized_request["cif_path"] = str(cif_path)
    fingerprint_payload = {
        "request": normalized_request,
        "cif_sha256": cif_sha256,
        "provenance_sha256": provenance["sha256"] if provenance is not None else None,
        "csslib_agent_schema": 2,
    }
    estimate_id = _canonical_hash(fingerprint_payload)
    supercell_path = shutil.which("supercell")
    estimate = {
        "estimate_id": estimate_id,
        "risk": risk,
        "requires_explicit_confirmation": risk != "safe",
        "warning": (
            "Storage and Python planning-memory values are conservative upper bounds before symmetry reduction. "
            "The exact symmetry-reduced count is only known "
            "after Supercell enumeration; generation may require substantially less storage, but must be planned "
            "against this bound. Fictive atoms remain in generated/DataLoader structures but are excluded from "
            "charge and allowed-composition checks."
        ),
        "cif_path": str(cif_path),
        "cif_sha256": fingerprint_payload["cif_sha256"],
        "acquisition_provenance": provenance,
        "cell_atoms": len(structure),
        "supercell_atoms": total_atoms,
        "supercell_species_counts": dict(sorted(supercell_counts.items())),
        "composition_vectors": str(composition_vectors),
        "candidate_composition_vectors_before_constraints": str(candidate_composition_vectors),
        "raw_configurations_before_symmetry": str(raw_configurations),
        "candidate_raw_configurations_before_constraints": str(candidate_raw_configurations),
        "estimated_uncompressed_storage_upper_bytes": str(storage_upper),
        "estimated_planning_memory_upper_bytes": str(planning_memory_upper),
        "estimated_bytes_per_planning_vector": bytes_per_planning_vector,
        "estimated_bytes_per_structure": bytes_per_structure,
        "substitutions": substitution_details,
        "source_groups": group_details,
        "scientific_constraints": constraint_summary,
        "environment": {
            "supercell": {
                "available": supercell_path is not None,
                "path": supercell_path,
            },
            "disk": {
                "free_bytes": str(free_disk_bytes) if free_disk_bytes is not None else None,
                "estimated_upper_bound_fits": disk_upper_bound_fits,
            },
        },
        "result_path": str(workdir / "results" / request.result_name),
    }
    internal = {
        "workdir": workdir,
        "cif_path": cif_path,
        "total_atoms": total_atoms,
        "allowed": allowed_sets,
        "allowed_combinations": allowed_combinations,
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
    if shutil.which("supercell") is None:
        raise ToolSafetyError(
            "Supercell executable is unavailable on PATH; install/activate it before generation"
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
        "oxidation_states": (
            {species: str(value) for species, value in model.oxidation_states.items()}
            if model.oxidation_states is not None
            else None
        ),
        "target_net_charge": str(model.target_net_charge) if model.target_net_charge is not None else None,
        "charge_tolerance": str(model.charge_tolerance),
        "allowed_final_compositions": model.allowed_final_compositions,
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
        return {"path": str(path), "size": stat.st_size, "sha256": _sha256_file(path)}
    files = []
    for item in sorted(path.glob("*.pkl.gz")):
        stat = item.stat()
        files.append({"name": item.name, "size": stat.st_size, "sha256": _sha256_file(item)})
    if not files:
        raise ToolSafetyError(f"dataset directory contains no .pkl.gz files: {path}")
    return {"path": str(path), "files": files}


def _input_snapshot(path: Path) -> dict[str, Any]:
    if path.is_file():
        stat = path.stat()
        return {
            "path": str(path),
            "type": "file",
            "size": stat.st_size,
            "sha256": _sha256_file(path),
        }
    files = []
    for item in sorted((candidate for candidate in path.rglob("*") if candidate.is_file()), key=lambda p: p.relative_to(path).as_posix()):
        stat = item.stat()
        files.append(
            {
                "name": item.relative_to(path).as_posix(),
                "size": stat.st_size,
                "sha256": _sha256_file(item),
            }
        )
    return {"path": str(path), "type": "directory", "files": files}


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
    potcar_dir = None
    if request.potcar_dir is not None:
        potcar_dir = _existing_path(request.potcar_dir, field="potcar_dir")
        if not potcar_dir.is_dir():
            raise ToolSafetyError(f"potcar_dir must point to a directory: {potcar_dir}")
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
    input_snapshots = [_input_snapshot(path) for path in input_paths]
    potcar_snapshot = _input_snapshot(potcar_dir) if potcar_dir is not None else None
    normalized = request.model_dump(mode="json")
    normalized["dataset_path"] = str(dataset)
    normalized["input_paths"] = [str(path) for path in input_paths]
    normalized["potcar_dir"] = str(potcar_dir) if potcar_dir is not None else None
    plan_id = _canonical_hash(
        {
            "request": normalized,
            "dataset_snapshot": snapshot,
            "input_snapshots": input_snapshots,
            "potcar_snapshot": potcar_snapshot,
            "schema": 3,
        }
    )
    plan = {
        "plan_id": plan_id,
        "requires_explicit_confirmation": True,
        "engine": request.engine,
        "structures": len(data_frame),
        "target_mode": request.target_mode,
        "remote_server": request.remote.server if request.remote else None,
        "remote_username": request.remote.username if request.remote else None,
        "remote_port": request.remote.port if request.remote else None,
        "remote_file_transfer": (
            "sftp" if request.remote and request.remote.use_sftp else "scp" if request.remote else None
        ),
        "launcher": request.command.launcher,
        "binary": request.command.binary,
        "command_resources": request.command.model_dump(mode="json"),
        "max_workers": request.max_workers,
        "minimum_free_disk_bytes": request.minimum_free_disk_bytes,
        "execution_path": request.execution_path,
        "local_result_path": str(Path(request.local_result_path).expanduser().resolve()),
        "input_paths": [str(path) for path in input_paths],
        "loading_files": request.loading_files,
        "vasp_potcar": (
            {
                "assemble": request.assemble_potcar,
                "directory": str(potcar_dir) if potcar_dir is not None else None,
                "mapping": request.potcar_map,
            }
            if request.engine == "vasp"
            else None
        ),
        "dataset_snapshot": snapshot,
        "input_snapshots": input_snapshots,
        "potcar_snapshot": potcar_snapshot,
        "authentication": auth_status,
        "warning": (
            "This operation launches external calculations and can consume substantial compute allocation. "
            "Run preflight_calculation, then confirm the dataset size, executable, resource request, paths, "
            "remote host and live quota before launch."
        ),
    }
    internal = {
        "dataset": dataset,
        "input_paths": input_paths,
        "potcar_dir": potcar_dir,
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
        mpitype=spec.mpi_prefix,
        binary=spec.binary,
        nodes=spec.nodes or 1,
        ntasks=spec.ntasks,
        cpu_per_task=spec.cpu_per_task,
        mem=spec.memory,
        timelimit=spec.time_limit,
        exclude=spec.exclude_nodes,
    )


def _build_remote_configuration(request: CalculationRequest, internal: dict[str, Any]):
    if request.remote is None:
        return None
    from csslib.tools.calculations.remote import RemoteConfiguration

    resolved = internal["resolved_remote"]
    return RemoteConfiguration(
        server_ip=request.remote.server,
        username=request.remote.username,
        port=request.remote.port,
        password=os.environ.get(request.remote.password_env) if request.remote.password_env else None,
        passphrase=os.environ.get(request.remote.passphrase_env) if request.remote.passphrase_env else None,
        key_filename=resolved["key_filename"],
        host_keys_path=resolved["host_keys_path"],
        use_sftp=request.remote.use_sftp,
    )


def _nearest_existing_local_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    while not path.exists() and path != path.parent:
        path = path.parent
    if not path.exists():
        raise ToolSafetyError(f"cannot find an existing parent for disk check: {value}")
    return path


def _local_disk_check(name: str, path: str, minimum_bytes: int) -> dict[str, Any]:
    checked_path = _nearest_existing_local_path(path)
    available = shutil.disk_usage(checked_path).free
    ready = available >= minimum_bytes
    return {
        "name": name,
        "status": "ok" if ready else "failed",
        "checked_path": str(checked_path),
        "available_bytes": available,
        "required_free_bytes": minimum_bytes,
        "message": None if ready else "available disk space is below the requested reserve",
    }


def _required_executables(request: CalculationRequest) -> list[str]:
    spec = request.command
    required = [spec.binary]
    if spec.launcher == "mpi":
        required.append(spec.prefix or "mpirun")
    else:
        required.extend(
            [spec.prefix or "sbatch", "squeue", "sacct", "sacctmgr", "scontrol", "sinfo", "scancel"]
        )
        if (spec.prefix or "sbatch") == "sbatch":
            required.append(spec.mpi_prefix)
    return list(dict.fromkeys(required))


def _local_executable_checks(request: CalculationRequest) -> list[dict[str, Any]]:
    checks = []
    for executable in _required_executables(request):
        resolved = shutil.which(executable)
        checks.append(
            {
                "name": f"executable:{executable}",
                "status": "ok" if resolved else "failed",
                "path": resolved,
                "message": None if resolved else f"required executable {executable!r} is not available on PATH",
            }
        )
    return checks


def _remote_exec(ssh: Any, command: str) -> tuple[str, str, int]:
    _, stdout, stderr = ssh.exec_command(command, timeout=30)
    stdout_text = stdout.read(128 * 1024).decode("utf-8", errors="replace").strip()
    stderr_text = stderr.read(128 * 1024).decode("utf-8", errors="replace").strip()
    return stdout_text, stderr_text, stdout.channel.recv_exit_status()


def _remote_executable_checks(ssh: Any, request: CalculationRequest) -> list[dict[str, Any]]:
    checks = []
    for executable in _required_executables(request):
        command = f"bash -lc {shlex.quote('command -v -- ' + executable)}"
        stdout, _, returncode = _remote_exec(ssh, command)
        resolved = stdout.splitlines()[0] if returncode == 0 and stdout else None
        checks.append(
            {
                "name": f"executable:{executable}",
                "status": "ok" if resolved else "failed",
                "path": resolved,
                "message": None if resolved else f"required executable {executable!r} is not available remotely",
            }
        )
    return checks


def _parse_df_available_bytes(stdout: str) -> int | None:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        return None
    parts = lines[-1].split()
    if len(parts) < 4:
        return None
    try:
        return int(parts[3]) * 1024
    except ValueError:
        return None


def _remote_disk_check(ssh: Any, path: str, minimum_bytes: int) -> dict[str, Any]:
    script = (
        f"probe={shlex.quote(path)}; "
        'while [ ! -e "$probe" ] && [ "$probe" != "/" ] && [ "$probe" != "." ]; '
        'do probe=$(dirname -- "$probe"); done; df -Pk -- "$probe"'
    )
    stdout, stderr, returncode = _remote_exec(ssh, f"bash -lc {shlex.quote(script)}")
    available = _parse_df_available_bytes(stdout) if returncode == 0 else None
    if available is None:
        return {
            "name": "remote_execution_disk",
            "status": "failed",
            "available_bytes": None,
            "required_free_bytes": minimum_bytes,
            "message": "remote df probe failed" + (f": {stderr[:300]}" if stderr else ""),
        }
    return {
        "name": "remote_execution_disk",
        "status": "ok" if available >= minimum_bytes else "failed",
        "available_bytes": available,
        "required_free_bytes": minimum_bytes,
        "message": None if available >= minimum_bytes else "remote disk space is below the requested reserve",
    }


def _remote_quota_check(ssh: Any, minimum_bytes: int) -> dict[str, Any]:
    _, _, command_status = _remote_exec(ssh, "bash -lc 'command -v -- quota'")
    if command_status != 0:
        return {
            "name": "remote_filesystem_quota",
            "status": "unknown",
            "available_bytes": None,
            "message": "quota command is unavailable; filesystem free space was checked, but user quota was not",
        }
    stdout, stderr, returncode = _remote_exec(ssh, "quota -w -P")
    if returncode != 0:
        return {
            "name": "remote_filesystem_quota",
            "status": "unknown",
            "available_bytes": None,
            "message": "quota could not be read" + (f": {stderr[:300]}" if stderr else ""),
        }
    remaining_values = []
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        numeric = []
        for value in parts[1:4]:
            try:
                numeric.append(int(value))
            except ValueError:
                numeric = []
                break
        if len(numeric) != 3:
            continue
        used, soft_limit, hard_limit = numeric
        effective_limit = hard_limit or soft_limit
        if effective_limit > 0:
            remaining_values.append(max(effective_limit - used, 0) * 1024)
    if not remaining_values:
        return {
            "name": "remote_filesystem_quota",
            "status": "unknown",
            "available_bytes": None,
            "message": "quota output did not expose a finite block limit",
        }
    available = min(remaining_values)
    return {
        "name": "remote_filesystem_quota",
        "status": "ok" if available >= minimum_bytes else "failed",
        "available_bytes": available,
        "required_free_bytes": minimum_bytes,
        "message": None if available >= minimum_bytes else "remaining user quota is below the requested reserve",
    }


def _close_remote_connection(connection: Any) -> None:
    try:
        handles = connection()
        sharing = handles.get("SFTP/SCP")
        if sharing is not None:
            sharing.close()
        handles["SSH"].close()
    except Exception:
        pass


def _calculation_preflight(
    request: CalculationRequest,
    plan: dict[str, Any],
    internal: dict[str, Any],
) -> dict[str, Any]:
    checks = [
        _local_disk_check(
            "local_result_disk",
            request.local_result_path,
            request.minimum_free_disk_bytes,
        )
    ]
    warnings: list[str] = []
    available_workers: dict[str, int] | None = None

    if request.engine == "espresso":
        try:
            from pymatgen.io.espresso.outputs import EspressoOut  # noqa: F401
        except ImportError:
            checks.append(
                {
                    "name": "espresso_output_parser",
                    "status": "failed",
                    "message": "install the espresso dependency group before running Quantum ESPRESSO",
                }
            )
        else:
            checks.append({"name": "espresso_output_parser", "status": "ok", "message": None})

    if request.target_mode == "local":
        checks.append(
            _local_disk_check(
                "local_execution_disk",
                request.execution_path,
                request.minimum_free_disk_bytes,
            )
        )
        checks.extend(_local_executable_checks(request))
        try:
            from csslib.tools.calculations.scheduler import Scheduler

            scheduler = Scheduler(
                _build_command(request),
                structures_number=plan["structures"],
                max_workers={"local": request.max_workers},
                use_local=True,
            )
            available_workers = scheduler()
        except Exception as exc:
            checks.append({"name": "scheduler_capacity", "status": "failed", "message": str(exc)})
        else:
            checks.append(
                {
                    "name": "scheduler_capacity",
                    "status": "ok" if sum(available_workers.values()) > 0 else "failed",
                    "available_workers": available_workers,
                    "message": None if sum(available_workers.values()) > 0 else "no workers are currently available",
                }
            )
    else:
        from csslib.tools.calculations.remote import ConnectionStatus, RemoteConnection
        from csslib.tools.calculations.scheduler import Scheduler

        configuration = _build_remote_configuration(request, internal)
        connection = None
        try:
            connection = RemoteConnection(configuration)
            if connection.connection_status != ConnectionStatus.CONNECTED:
                raise ToolSafetyError("unable to establish the remote connection for preflight")
            ssh = connection()["SSH"]
            checks.extend(_remote_executable_checks(ssh, request))
            checks.append(_remote_disk_check(ssh, request.execution_path, request.minimum_free_disk_bytes))
            quota_check = _remote_quota_check(ssh, request.minimum_free_disk_bytes)
            checks.append(quota_check)
            if quota_check["status"] == "unknown":
                warnings.append(quota_check["message"])
            scheduler = Scheduler(
                {request.remote.server: _build_command(request)},
                structures_number=plan["structures"],
                max_workers={request.remote.server: request.max_workers},
                use_local=False,
            )
            available_workers = scheduler({request.remote.server: connection})
            checks.append(
                {
                    "name": "scheduler_capacity",
                    "status": "ok" if sum(available_workers.values()) > 0 else "failed",
                    "available_workers": available_workers,
                    "message": None if sum(available_workers.values()) > 0 else "cluster quota/resources allow no workers",
                }
            )
        except Exception as exc:
            checks.append({"name": "remote_preflight", "status": "failed", "message": str(exc)})
        finally:
            if connection is not None:
                _close_remote_connection(connection)

    fatal_errors = [check["message"] or check["name"] for check in checks if check["status"] == "failed"]
    return {
        "ready": not fatal_errors,
        "plan_id": plan["plan_id"],
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "minimum_free_disk_bytes": request.minimum_free_disk_bytes,
        "available_workers": available_workers,
        "checks": checks,
        "warnings": warnings,
        "fatal_errors": fatal_errors,
    }


def preflight_calculation(
    request: CalculationRequest | dict[str, Any],
    plan_id: str,
) -> dict[str, Any]:
    """Probe disk, quota, executables and scheduler capacity without launching a calculation."""

    model = request if isinstance(request, CalculationRequest) else CalculationRequest.model_validate(request)
    plan, internal = _calculation_plan(model)
    if plan_id != plan["plan_id"]:
        raise ToolSafetyError("plan_id is stale or belongs to different parameters/dataset; plan again")
    result = _calculation_preflight(model, plan, internal)
    preflight_id = _canonical_hash(
        {"plan_id": plan_id, "checked_at": result["checked_at"], "checks": result["checks"]}
    )
    result["preflight_id"] = preflight_id
    with _CALCULATION_LOCK:
        _PREFLIGHTS[preflight_id] = {
            "plan_id": plan_id,
            "created_monotonic": time.monotonic(),
            "ready": result["ready"],
            "request": model,
            "plan": plan,
            "internal": internal,
        }
    return result


def _active_calculator(plan_id: str):
    with _CALCULATION_LOCK:
        calculator = _ACTIVE_CALCULATORS.get(plan_id)
    if calculator is None:
        raise ToolSafetyError(
            "no calculation with this plan_id is registered in the current MCP server session; "
            "do not relaunch an unresolved remote calculation after a server restart"
        )
    return calculator


def status_calculation(plan_id: str, refresh: bool = True) -> dict[str, Any]:
    """Return a live, persisted-status snapshot for a calculation in this MCP session."""

    result = _active_calculator(plan_id).status(refresh=refresh)
    result["plan_id"] = plan_id
    result["registry_scope"] = "current_mcp_server_process"
    return result


def cancel_calculation(
    plan_id: str,
    user_confirmed: bool,
    indices: list[int] | None = None,
) -> dict[str, Any]:
    """Cancel selected or all unfinished jobs only after explicit user confirmation."""

    if not user_confirmed:
        raise ToolSafetyError("explicit user confirmation is required before cancelling calculations")
    result = _active_calculator(plan_id).cancel(indices=indices)
    result["plan_id"] = plan_id
    return result


def resume_calculation(
    plan_id: str,
    preflight_id: str,
    user_confirmed: bool,
    indices: list[int] | None = None,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Resume cancelled jobs after a new successful preflight and explicit confirmation."""

    if not user_confirmed:
        raise ToolSafetyError("explicit user confirmation is required before resuming calculations")
    with _CALCULATION_LOCK:
        record = _PREFLIGHTS.get(preflight_id)
        if record is None or record["plan_id"] != plan_id:
            raise ToolSafetyError("preflight_id is missing or belongs to another plan")
        if not record["ready"]:
            raise ToolSafetyError("the referenced preflight did not pass")
        if record.get("consumed"):
            raise ToolSafetyError("preflight_id was already used; run preflight_calculation again before resume")
        if time.monotonic() - record["created_monotonic"] > PREFLIGHT_TTL_SECONDS:
            raise ToolSafetyError("preflight_id is older than 15 minutes; run preflight_calculation again")
        calculator = _ACTIVE_CALCULATORS.get(plan_id)
        if calculator is None:
            raise ToolSafetyError(
                "resume requires the original Calculator in the current MCP server process; "
                "inspect the persisted calculation_state.pkl.gz before any manual recovery"
            )
        preflight_request = record["request"]
        preflight_plan = record["plan"]
        preflight_internal = record["internal"]

    live_preflight = _calculation_preflight(preflight_request, preflight_plan, preflight_internal)
    if not live_preflight["ready"]:
        raise ToolSafetyError(
            "calculation preflight failed immediately before resume: "
            + "; ".join(live_preflight["fatal_errors"])
        )

    with _CALCULATION_LOCK:
        record = _PREFLIGHTS.get(preflight_id)
        if record is None or record.get("consumed"):
            raise ToolSafetyError("preflight_id was consumed concurrently; run preflight_calculation again")
        calculator = _ACTIVE_CALCULATORS.get(plan_id)
        if calculator is None:
            raise ToolSafetyError("the original calculation is no longer registered in this MCP session")
        calculator.resume(
            indices=indices,
            retry_failed=retry_failed,
            nonblocking=True,
            one_connection_per_server=True,
        )
        record["consumed"] = True
    result = calculator.status(refresh=False)
    result["plan_id"] = plan_id
    result["preflight_id"] = preflight_id
    result["resumed_indices"] = indices
    result["retry_failed"] = retry_failed
    return result


def run_calculation(
    request: CalculationRequest | dict[str, Any],
    plan_id: str,
    preflight_id: str,
    user_confirmed: bool,
) -> dict[str, Any]:
    """Launch a validated calculation without accepting secret values as arguments."""

    if not user_confirmed:
        raise ToolSafetyError("explicit user confirmation is required before launching calculations")
    model = request if isinstance(request, CalculationRequest) else CalculationRequest.model_validate(request)
    plan, internal = _calculation_plan(model)
    if plan_id != plan["plan_id"]:
        raise ToolSafetyError("plan_id is stale or belongs to different parameters/dataset; plan again")

    with _CALCULATION_LOCK:
        preflight_record = _PREFLIGHTS.get(preflight_id)
        if preflight_record is None or preflight_record["plan_id"] != plan_id:
            raise ToolSafetyError("preflight_id is missing or belongs to another plan; run preflight_calculation")
        if not preflight_record["ready"]:
            raise ToolSafetyError("the referenced preflight did not pass")
        if time.monotonic() - preflight_record["created_monotonic"] > PREFLIGHT_TTL_SECONDS:
            raise ToolSafetyError("preflight_id is older than 15 minutes; run preflight_calculation again")
        if plan_id in _ACTIVE_CALCULATORS:
            raise ToolSafetyError(
                "this plan already has a calculation in the current MCP session; use status/cancel/resume"
            )

    live_preflight = _calculation_preflight(model, plan, internal)
    if not live_preflight["ready"]:
        raise ToolSafetyError(
            "calculation preflight failed immediately before launch: " + "; ".join(live_preflight["fatal_errors"])
        )

    try:
        from csslib.tools.calculations.calculator import EspressoCalculator, VaspCalculator
    except ImportError as exc:
        raise ToolSafetyError("CSSlib calculation dependencies are not installed") from exc

    connection = _build_remote_configuration(model, internal)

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
            potcar_dir=str(internal["potcar_dir"]) if internal["potcar_dir"] is not None else None,
            potcar_map=model.potcar_map,
        )
    else:
        calculator = EspressoCalculator(**common)
    with _CALCULATION_LOCK:
        if plan_id in _ACTIVE_CALCULATORS:
            raise ToolSafetyError(
                "this plan was launched concurrently; use status_calculation instead of launching again"
            )
        calculator.run(nonblocking=True, force=False, one_connection_per_server=True)
        _ACTIVE_CALCULATORS[plan_id] = calculator
        preflight_record["consumed"] = True
    return {
        "status": "submitted",
        "plan_id": plan_id,
        "preflight_id": preflight_id,
        "structures": plan["structures"],
        "target_mode": model.target_mode,
        "local_result_path": plan["local_result_path"],
        "note": (
            "The CSSlib nonblocking scheduler is running inside the MCP server process. "
            "Use status_calculation, cancel_calculation or resume_calculation with this plan_id."
        ),
    }
