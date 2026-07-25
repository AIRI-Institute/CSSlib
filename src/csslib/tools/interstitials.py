"""Generate geometric candidate sites for interstitial atoms."""

__all__ = [
    "generate_interstitial_structure",
]


import math
import os
import warnings
from itertools import product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pymatgen.core import Element, Structure
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial import QhullError, Voronoi


_NUMERICAL_TOLERANCE = 1e-7
_MAX_VORONOI_POINTS = 100_000
_MAX_DISTANCE_MATRIX_ENTRIES = 1_000_000
_MAX_IMAGE_RANGE = 22


def generate_interstitial_structure(
    structure: str | os.PathLike[str] | Structure,
    fictive_atom: str,
    output_filename: str | os.PathLike[str] | None = None,
    *,
    min_distance: float = 0.9,
    clustering_tolerance: float = 0.5,
    symmetry_tolerance: float = 0.01,
    angle_tolerance: float = 5.0,
    image_range: int | None = None,
    overwrite: bool = False,
) -> Structure:
    """Add Voronoi interstitial candidates to a copy of a periodic structure.

    The function finds vertices of the periodic Voronoi tessellation, removes
    candidates that are too close to host atoms, and assigns the same label to
    candidates related by the space-group operations of the input structure.
    Repeated labels make each symmetry family directly usable as a fictive
    sublattice in the existing CSSlib workflow.

    Args:
        structure: A pymatgen ``Structure`` or a path to a structure file.
        fictive_atom: Chemical element used to mark candidate sites. It must be
            absent from the host structure and should also be listed in the
            CSSlib config field ``fictive_atoms``.
        output_filename: Optional path at which to write the generated CIF.
        min_distance: Minimum periodic distance, in angstrom, between a
            candidate and every host atom. Defaults to 0.9.
        clustering_tolerance: Periodic distance, in angstrom, below which
            numerically close Voronoi vertices are merged. Defaults to 0.5.
        symmetry_tolerance: Distance tolerance, in angstrom, used both for
            space-group detection and for grouping equivalent candidates.
            Defaults to 0.01.
        angle_tolerance: Angle tolerance, in degrees, used for space-group
            detection. Defaults to 5.0.
        image_range: Number of periodic image cells included in each positive
            and negative direction of the internally Niggli-reduced lattice.
            Defaults to 2.
        overwrite: Whether an existing ``output_filename`` may be replaced.
            Defaults to False.

    Returns:
        A new ``Structure`` containing the original sites and all candidate
        sites. The input ``Structure`` is never modified.

    Note:
        These positions are geometric candidates, not a guarantee of an
        energetically stable defect. Vertex-only Voronoi search can miss
        relevant sites located on Voronoi faces or edges.
    """

    host_structure = _load_structure(structure)
    _validate_structure(host_structure)
    fictive_element = _validate_fictive_atom(fictive_atom, host_structure)
    min_distance = _validate_tolerance(
        "min_distance", min_distance, allow_zero=True
    )
    clustering_tolerance = _validate_tolerance(
        "clustering_tolerance", clustering_tolerance
    )
    symmetry_tolerance = _validate_tolerance(
        "symmetry_tolerance", symmetry_tolerance
    )
    angle_tolerance = _validate_tolerance("angle_tolerance", angle_tolerance)
    image_range = _resolve_image_range(image_range)

    output_path = Path(output_filename) if output_filename is not None else None
    if output_path is not None and output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file '{output_path}' already exists. Pass overwrite=True "
            "to replace it."
        )

    host_coordinates = _deduplicate_coordinates(
        host_structure.lattice,
        np.mod(host_structure.frac_coords, 1.0),
        _NUMERICAL_TOLERANCE,
    )
    reduced_structure = host_structure.get_reduced_structure(
        reduction_algo="niggli"
    )
    reduced_host_coordinates = _deduplicate_coordinates(
        reduced_structure.lattice,
        np.mod(reduced_structure.frac_coords, 1.0),
        _NUMERICAL_TOLERANCE,
    )
    reduced_candidates = _find_voronoi_candidates(
        reduced_structure,
        reduced_host_coordinates,
        min_distance=min_distance,
        clustering_tolerance=clustering_tolerance,
        image_range=image_range,
    )
    candidate_cartesian = reduced_structure.lattice.get_cartesian_coords(
        reduced_candidates
    )
    candidate_coordinates = np.mod(
        host_structure.lattice.get_fractional_coords(candidate_cartesian),
        1.0,
    )
    candidate_coordinates = _deduplicate_coordinates(
        host_structure.lattice,
        candidate_coordinates,
        _NUMERICAL_TOLERANCE,
    )
    families = _group_by_symmetry(
        host_structure,
        candidate_coordinates,
        host_coordinates,
        symmetry_tolerance=symmetry_tolerance,
        angle_tolerance=angle_tolerance,
    )

    generated = host_structure.copy()
    existing_labels = set(generated.labels)
    next_label_index = 0
    for family in families:
        label = f"{fictive_element.symbol}{next_label_index}"
        while label in existing_labels:
            next_label_index += 1
            label = f"{fictive_element.symbol}{next_label_index}"
        existing_labels.add(label)
        next_label_index += 1
        for coordinates in family:
            generated.insert(
                len(generated),
                fictive_element,
                coordinates,
                label=label,
            )

    if output_path is not None:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Site labels are not unique.*",
                category=UserWarning,
            )
            CifWriter(generated, symprec=None).write_file(output_path)

    return generated


def _load_structure(
    structure: str | os.PathLike[str] | Structure,
) -> Structure:
    if isinstance(structure, Structure):
        return structure.copy()
    if isinstance(structure, (str, os.PathLike)):
        structure_path = Path(structure)
        if not structure_path.is_file():
            raise FileNotFoundError(
                f"Structure file '{structure_path}' is not found."
            )
        loaded = Structure.from_file(structure_path)
        if not isinstance(loaded, Structure):
            raise TypeError(
                f"'{structure_path}' does not contain a periodic structure."
            )
        return loaded
    raise TypeError(
        "structure must be a pymatgen Structure or a structure-file path."
    )


def _validate_structure(structure: Structure) -> None:
    if not len(structure):
        raise ValueError("The host structure must contain at least one atom.")
    if not all(structure.pbc):
        raise ValueError(
            "Interstitial search currently requires periodic boundary "
            "conditions in all three lattice directions."
        )


def _validate_fictive_atom(fictive_atom: str, structure: Structure) -> Element:
    if not isinstance(fictive_atom, str) or not Element.is_valid_symbol(
        fictive_atom
    ):
        raise ValueError(
            "fictive_atom must be a valid chemical element symbol, for example 'Np'."
        )
    if any(
        specie.symbol == fictive_atom
        for site in structure
        for specie in site.species
    ):
        raise ValueError(
            f"fictive_atom '{fictive_atom}' is already present in the host structure. "
            "Choose an absent marker element so host and candidate sites remain distinct."
        )
    return Element(fictive_atom)


def _validate_tolerance(
    name: str,
    value: float,
    *,
    allow_zero: bool = False,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number.")
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        comparison = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {comparison} number.")
    return value


def _resolve_image_range(image_range: int | None) -> int:
    if image_range is None:
        return 2
    if isinstance(image_range, bool) or not isinstance(image_range, int):
        raise ValueError(
            "image_range must be an integer greater than or equal to 1."
        )
    if image_range < 1:
        raise ValueError(
            "image_range must be an integer greater than or equal to 1."
        )
    if image_range > _MAX_IMAGE_RANGE:
        raise ValueError(
            f"image_range exceeds the safety limit of {_MAX_IMAGE_RANGE}."
        )
    return image_range


def _find_voronoi_candidates(
    structure: Structure,
    host_coordinates: NDArray[np.float64],
    *,
    min_distance: float,
    clustering_tolerance: float,
    image_range: int,
) -> NDArray[np.float64]:
    image_count = (2 * image_range + 1) ** 3
    point_count = len(host_coordinates) * image_count
    if point_count > _MAX_VORONOI_POINTS:
        raise ValueError(
            "Periodic Voronoi tessellation would contain "
            f"{point_count:,} points, above the safety limit of "
            f"{_MAX_VORONOI_POINTS:,}. Use a smaller input cell or image_range."
        )
    translations = np.array(
        list(product(range(-image_range, image_range + 1), repeat=3)),
        dtype=float,
    )

    tiled_fractional = (
        host_coordinates[np.newaxis, :, :] + translations[:, np.newaxis, :]
    ).reshape(-1, 3)
    tiled_cartesian = structure.lattice.get_cartesian_coords(tiled_fractional)
    try:
        vertices_cartesian = Voronoi(tiled_cartesian).vertices
    except QhullError as error:
        raise ValueError(
            "Voronoi tessellation failed for this structure. Check for duplicate "
            "sites or try a larger image_range."
        ) from error

    vertices_fractional = structure.lattice.get_fractional_coords(
        vertices_cartesian
    )
    inside = np.all(vertices_fractional >= -_NUMERICAL_TOLERANCE, axis=1) & np.all(
        vertices_fractional <= 1.0 + _NUMERICAL_TOLERANCE,
        axis=1,
    )
    candidates = np.mod(vertices_fractional[inside], 1.0)
    candidates[
        np.isclose(
            candidates,
            1.0,
            atol=_NUMERICAL_TOLERANCE,
            rtol=0.0,
        )
    ] = 0.0
    candidates = _deduplicate_coordinates(
        structure.lattice,
        candidates,
        _NUMERICAL_TOLERANCE,
    )
    candidates = _filter_by_host_distance(
        structure.lattice,
        candidates,
        host_coordinates,
        min_distance,
    )
    candidates = _cluster_coordinates(
        structure.lattice,
        candidates,
        clustering_tolerance,
    )
    candidates = _filter_by_host_distance(
        structure.lattice,
        candidates,
        host_coordinates,
        min_distance,
    )
    return _sort_coordinates(candidates)


def _filter_by_host_distance(
    lattice,
    candidates: NDArray[np.float64],
    host_coordinates: NDArray[np.float64],
    min_distance: float,
) -> NDArray[np.float64]:
    if not len(candidates):
        return np.empty((0, 3), dtype=float)
    nearest_distances = _nearest_host_distances(
        lattice,
        candidates,
        host_coordinates,
    )
    return candidates[nearest_distances >= min_distance]


def _nearest_host_distances(
    lattice,
    coordinates: NDArray[np.float64],
    host_coordinates: NDArray[np.float64],
) -> NDArray[np.float64]:
    if not len(coordinates):
        return np.empty(0, dtype=float)
    chunk_size = max(
        1,
        _MAX_DISTANCE_MATRIX_ENTRIES // len(host_coordinates),
    )
    nearest_distances = []
    for start in range(0, len(coordinates), chunk_size):
        distances = lattice.get_all_distances(
            coordinates[start:start + chunk_size],
            host_coordinates,
        )
        nearest_distances.append(np.min(distances, axis=1))
    return np.concatenate(nearest_distances)


def _deduplicate_coordinates(
    lattice,
    coordinates: NDArray[np.float64],
    tolerance: float,
) -> NDArray[np.float64]:
    if not len(coordinates):
        return np.empty((0, 3), dtype=float)
    unique = []
    for coordinate in _sort_coordinates(np.asarray(coordinates, dtype=float)):
        if not unique or np.all(
            lattice.get_all_distances([coordinate], unique)[0] > tolerance
        ):
            unique.append(coordinate)
    return np.asarray(unique, dtype=float).reshape(-1, 3)


def _cluster_coordinates(
    lattice,
    coordinates: NDArray[np.float64],
    tolerance: float,
) -> NDArray[np.float64]:
    if not len(coordinates):
        return np.empty((0, 3), dtype=float)

    clusters: list[list[int]] = []
    for index in range(len(coordinates)):
        if not clusters:
            clusters.append([index])
            continue
        distances_to_previous = lattice.get_all_distances(
            [coordinates[index]],
            coordinates[:index],
        )[0]
        for cluster in clusters:
            if np.all(distances_to_previous[cluster] <= tolerance):
                cluster.append(index)
                break
        else:
            clusters.append([index])

    centroids = []
    for cluster in clusters:
        reference = coordinates[cluster[0]]
        unwrapped = [reference]
        for index in cluster[1:]:
            _, image = lattice.get_distance_and_image(
                reference,
                coordinates[index],
            )
            unwrapped.append(coordinates[index] + image)
        centroid = np.mod(np.mean(unwrapped, axis=0), 1.0)
        centroid[
            np.isclose(
                centroid,
                1.0,
                atol=_NUMERICAL_TOLERANCE,
                rtol=0.0,
            )
        ] = 0.0
        centroids.append(centroid)

    return _deduplicate_coordinates(
        lattice,
        np.asarray(centroids, dtype=float),
        _NUMERICAL_TOLERANCE,
    )


def _group_by_symmetry(
    structure: Structure,
    coordinates: NDArray[np.float64],
    host_coordinates: NDArray[np.float64],
    *,
    symmetry_tolerance: float,
    angle_tolerance: float,
) -> list[NDArray[np.float64]]:
    if not len(coordinates):
        return []

    operations = SpacegroupAnalyzer(
        structure,
        symprec=symmetry_tolerance,
        angle_tolerance=angle_tolerance,
    ).get_symmetry_operations(cartesian=False)
    unseen = set(range(len(coordinates)))
    families = []
    while unseen:
        representative_index = min(
            unseen,
            key=lambda index: tuple(coordinates[index]),
        )
        transformed = np.mod(
            [
                operation.operate(coordinates[representative_index])
                for operation in operations
            ],
            1.0,
        )
        orbit = _deduplicate_coordinates(
            structure.lattice,
            transformed,
            symmetry_tolerance,
        )
        operation_distances = structure.lattice.get_all_distances(
            orbit,
            coordinates,
        )
        family_indices = {
            index
            for index in range(len(coordinates))
            if np.any(operation_distances[:, index] <= symmetry_tolerance)
        }
        orbit_is_complete = np.all(
            np.any(operation_distances <= symmetry_tolerance, axis=1)
        )
        if not orbit_is_complete or len(family_indices) != len(orbit):
            raise ValueError(
                "The interstitial candidate set is not closed under the host "
                "space-group symmetry. Increase image_range or reduce "
                "clustering_tolerance or symmetry_tolerance."
            )
        if not family_indices <= unseen:
            raise ValueError(
                "Interstitial symmetry families overlap at the requested "
                "tolerances. Reduce clustering_tolerance or symmetry_tolerance."
            )
        unseen.difference_update(family_indices)
        families.append(
            _sort_coordinates(coordinates[sorted(family_indices)])
        )

    def family_sort_key(family: NDArray[np.float64]):
        nearest_host_distance = np.min(
            _nearest_host_distances(
                structure.lattice,
                family,
                host_coordinates,
            )
        )
        return (-float(nearest_host_distance), tuple(family[0]))

    return sorted(families, key=family_sort_key)


def _sort_coordinates(coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
    coordinates = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    if not len(coordinates):
        return coordinates
    order = np.lexsort(
        (coordinates[:, 2], coordinates[:, 1], coordinates[:, 0])
    )
    return coordinates[order]
