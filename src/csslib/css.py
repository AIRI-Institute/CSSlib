"""Module with csslib.CSS class."""

__all__ = [
    "CSS"
]


import os
import pandas as pd
import re
import subprocess
import sys
import warnings
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from csslib.logging_ import get_css_logger, get_supercell_worker_logger, get_collect_worker_logger
from csslib.config import Config
from csslib.exceptions import catch_config_errors, ConfigurationNotFoundError, ConfigurationError, ResultsFolderExistError, StructureNotFoundError, ValidationError
from itertools import product
from math import prod
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser, CifBlock
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from tqdm import tqdm

warnings.filterwarnings("ignore")


def _bounded_distributions(total: int, capacities: list[int]):
    """Yield non-negative integer vectors with an exact total and per-slot bounds."""

    if total < 0 or total > sum(capacities):
        return
    suffix_capacity = [0] * (len(capacities) + 1)
    for index in range(len(capacities) - 1, -1, -1):
        suffix_capacity[index] = suffix_capacity[index + 1] + capacities[index]
    stack = [(0, total, ())]
    while stack:
        index, remaining, prefix = stack.pop()
        if index == len(capacities):
            if remaining == 0:
                yield prefix
            continue
        lower = max(0, remaining - suffix_capacity[index + 1])
        upper = min(capacities[index], remaining)
        for count in range(upper, lower - 1, -1):
            stack.append((index + 1, remaining - count, prefix + (count,)))


class CSS:
    """
        Class for searching all possible chemical modifications of user-specified compounds. Runs supercell binary and stores all data obtained from supercell in .pkl.gz format in single/parallel mode.

        Raise:
            csslib.exceptions.ConfigurationNotFoundError
            csslib.exceptions.ConfigurationError
            csslib.exceptions.ResultsFolderExistError
            csslib.exceptions.StructureNotFoundError
    """
    _RESULTS_DIR = "results"
    _CSS_STRUCTURES_DIR = "css_structures"
    _CSS_STRUCTURES_METADATA_DIR = "css_structures_metadata"
    _CIF_FIELDS = ["_atom_site_type_symbol", "_atom_site_label",
                   "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
                   "_atom_site_occupancy"]

    def __init__(self, config_filename: str, rewrite_results: bool = False) -> None:
        """
            Initialization method of csslib.CSS class.

            Args:
                config_filename (str): relative or absolute path to the .json config file.
                rewrite_results (bool, optional): results overwrite flag. Defaults to False.

            Raise:
                csslib.exceptions.ConfigurationNotFoundError
                csslib.exceptions.ConfigurationError
                csslib.exceptions.ResultsFolderExistError
                csslib.exceptions.ValidationError
        """
        if not os.path.isfile(config_filename):
            raise ConfigurationNotFoundError(f'{config_filename} is not found.')

        json_data, val_err = None, None
        with open(config_filename, 'rb') as f:
            json_data = f.read()
        try:
            self.config = Config.model_validate_json(json_data)
        except ValidationError as e:
            val_err = catch_config_errors(e)
        if val_err is not None:
            raise ConfigurationError(val_err)

        self._result_path = os.path.join(self._RESULTS_DIR, self.config.result_dir)
        self._rewrite_results = rewrite_results
        os.makedirs(self._RESULTS_DIR, exist_ok=True)
        try:
            os.makedirs(self._result_path)
        except FileExistsError:
            if not self._rewrite_results:
                raise ResultsFolderExistError

        self._css_structures_path = os.path.join(self._result_path, self._CSS_STRUCTURES_DIR)
        self._css_structures_metadata_path = os.path.join(self._result_path, self._CSS_STRUCTURES_METADATA_DIR)
        self._substitution_template_filename = f"substitution_template_{os.path.basename(self.config.structure_filename)}"
        self._structure = None
        self._all_species = set()
        self._parser_data = None
        self._scale_factor = 0
        self._substitution_labels_natoms_list = []
        self.logger = get_css_logger(self._result_path)

    def generate_css(self):
        """
            Reproduces full pipeline of css structures generation:
            1. Reads structure from .cif.
            2. Evaluates substitution parameters.
            3. Creates and saves substitution template for the next css generation.
            4. Check the possibility of css structures creation.
            5. Runs supercell program in serial/parallel mode.
            6. Collects information about all css structures and saves it to pandas dataframes.
        """
        self._read_structure()
        self._evaluate_substitution_parameters()
        self._create_and_save_substitution_template()
        self._dry_run_supercell()
        self._run_supercell()
        self._collect_data()

    def _read_structure(self) -> None:
        """
            Reads an initial structure from a cif-file.

            Raise:
                csslib.exceptions.StructureNotFoundError
        """
        try:
            self._structure = Structure.from_file(self.config.structure_filename)
        except FileNotFoundError:
            raise StructureNotFoundError(f'Structure file `{self.config.structure_filename}` is not found.')
        parser = CifParser(self.config.structure_filename)
        self._parser_data = next(iter(parser._cif.data.values()))
        structure_species = (specie.name for specie in self._structure.species)
        self._all_species = self._all_species | set(structure_species) | set(subst.substitute_with for subst in self.config.substitution) if self.config.substitution else self._all_species | set(structure_species)
        self.logger.info("Initial structure is read at %s.", self.config.structure_filename)

    def _evaluate_substitution_parameters(self) -> None:
        """
            Evaluates all possible combinations of substituted species' numbers.
        """
        self.logger.info("Preparing to evaluate substitution parameters ...")
        self._substitution_labels_natoms_list = []
        cell_natoms = len(self._structure)
        self._scale_factor = prod(map(int, self.config.supercell.split("x")))
        supercell_natoms = cell_natoms * self._scale_factor

        substitute_with_labels_list = []
        labels_to_substitute_list = []
        for subst in self.config.substitution:
            subst.substitution_low_limit_natoms = (int(subst.substitution_low_limit * supercell_natoms + 0.0001))
            subst.substitution_high_limit_natoms = (int(subst.substitution_high_limit * supercell_natoms + 0.0001))
            subst.indices_to_substitute = [j for j in range(len(self._parser_data["_atom_site_type_symbol"]))
                                           if self._parser_data["_atom_site_type_symbol"][j] ==
                                           subst.specie_to_substitute]
            subst.substitute_with_labels = []
            subst.labels_to_substitute = []
            label_idx = 0
            label_to_substitute = ""
            for j in range(len(subst.indices_to_substitute)):
                while ((label := subst.substitute_with + str(label_idx)) in
                       self._parser_data["_atom_site_label"] + substitute_with_labels_list) and \
                        label_to_substitute != self._parser_data["_atom_site_label"][subst.indices_to_substitute[j]]:
                    label_idx += 1
                label_to_substitute = self._parser_data["_atom_site_label"][subst.indices_to_substitute[j]]
                subst.substitute_with_labels.append(label)
                subst.labels_to_substitute.append(label_to_substitute)
                if substitute_with_labels_list and substitute_with_labels_list[-1] == label:
                    continue
                substitute_with_labels_list.append(subst.substitute_with_labels[-1])
                labels_to_substitute_list.append(subst.labels_to_substitute[-1])

        labels_to_substitute_natoms = {}
        labels_counter = Counter(self._structure.labels)
        for label_to_substitute in labels_to_substitute_list:
            labels_to_substitute_natoms[label_to_substitute] = labels_counter[label_to_substitute] * self._scale_factor

        substitution_options = []
        for subst in self.config.substitution:
            label_pairs = []
            seen_target_labels = set()
            for target_label, source_label in zip(subst.substitute_with_labels, subst.labels_to_substitute):
                if target_label in seen_target_labels:
                    continue
                seen_target_labels.add(target_label)
                label_pairs.append((target_label, source_label))
            capacities = [labels_to_substitute_natoms[source_label] for _, source_label in label_pairs]
            allowed_totals = (
                subst.substitution_allowed_natoms
                if subst.substitution_allowed_natoms is not None
                else range(subst.substitution_low_limit_natoms, subst.substitution_high_limit_natoms + 1)
            )
            options = []
            for total in allowed_totals:
                for distribution in _bounded_distributions(total, capacities):
                    options.append((tuple(zip(label_pairs, distribution)), total))
            if not options:
                raise ConfigurationError(
                    f"no valid atom-count distribution exists for "
                    f"{subst.specie_to_substitute}->{subst.substitute_with}"
                )
            substitution_options.append(options)

        base_species_counts = Counter(specie.name for specie in self._structure.species)
        base_species_counts = Counter({name: count * self._scale_factor for name, count in base_species_counts.items()})
        physical_species = (
            set(base_species_counts)
            | {subst.substitute_with for subst in self.config.substitution}
        ) - set(self.config.fictive_atoms)
        if self.config.oxidation_states is not None:
            supplied_species = set(self.config.oxidation_states)
            missing = sorted(physical_species - supplied_species)
            unknown = sorted(supplied_species - physical_species)
            if missing or unknown:
                details = []
                if missing:
                    details.append(f"missing: {', '.join(missing)}")
                if unknown:
                    details.append(f"unknown/fictive: {', '.join(unknown)}")
                raise ConfigurationError(
                    "oxidation_states must match all possible physical species (" + "; ".join(details) + ")"
                )
        allowed_final_compositions = None
        if self.config.allowed_final_compositions is not None:
            allowed_final_compositions = set()
            for composition in self.config.allowed_final_compositions:
                unknown = sorted(set(composition) - physical_species)
                if unknown:
                    raise ConfigurationError(
                        "allowed_final_compositions contains unknown/fictive species: " + ", ".join(unknown)
                    )
                normalized = tuple(
                    sorted((species, composition.get(species, 0)) for species in physical_species if composition.get(species, 0))
                )
                allowed_final_compositions.add(normalized)

        for selected_options in product(*substitution_options):
            labels_natoms = {}
            substitution_totals = []
            valid = True
            for assignments, total in selected_options:
                substitution_totals.append(total)
                for (target_label, source_label), count in assignments:
                    labels_natoms[target_label] = count
                    labels_natoms[source_label] = (
                        labels_natoms.get(source_label, labels_to_substitute_natoms[source_label]) - count
                    )
                    if labels_natoms[source_label] < 0:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                continue

            final_species_counts = base_species_counts.copy()
            for subst, substituted in zip(self.config.substitution, substitution_totals):
                final_species_counts[subst.specie_to_substitute] -= substituted
                final_species_counts[subst.substitute_with] += substituted
            physical_composition = {
                species: count
                for species, count in final_species_counts.items()
                if species not in self.config.fictive_atoms and count
            }
            if allowed_final_compositions is not None:
                normalized = tuple(sorted(physical_composition.items()))
                if normalized not in allowed_final_compositions:
                    continue
            if self.config.oxidation_states is not None:
                net_charge = sum(
                    count * self.config.oxidation_states[species]
                    for species, count in physical_composition.items()
                )
                if abs(net_charge - self.config.target_net_charge) > self.config.charge_tolerance:
                    continue
            self._substitution_labels_natoms_list.append(labels_natoms)
        if not self._substitution_labels_natoms_list:
            if self.config.oxidation_states is not None or self.config.allowed_final_compositions is not None:
                raise ConfigurationError("no substitution compositions satisfy the configured scientific constraints")
            raise ConfigurationError("no valid combined substitution composition exists")
        self.logger.info("Substitution parameters are evaluated successfully!")

    def _create_and_save_substitution_template(self) -> None:
        """
            Creates and saves the template for subsequent substitution runs, i.e. for the css structures generation.
        """
        for subst in self.config.substitution:
            for j in range(len(subst.indices_to_substitute)):
                self._parser_data["_atom_site_type_symbol"].append(subst.substitute_with)
                self._parser_data["_atom_site_label"].append(subst.substitute_with_labels[j])
                self._parser_data["_atom_site_fract_x"].append(
                    self._parser_data["_atom_site_fract_x"][subst.indices_to_substitute[j]])
                self._parser_data["_atom_site_fract_y"].append(
                    self._parser_data["_atom_site_fract_y"][subst.indices_to_substitute[j]])
                self._parser_data["_atom_site_fract_z"].append(
                    self._parser_data["_atom_site_fract_z"][subst.indices_to_substitute[j]])
                self._parser_data["_atom_site_occupancy"].append("0.0")
        for i in range(len(self._parser_data.loops)):
            if "_atom_site_type_symbol" in self._parser_data.loops[i]:
                self._parser_data.loops[i] = self._CIF_FIELDS
        self._save_structure(self._parser_data, self._substitution_template_filename)
        self.logger.info("Substitution template is created and saved at %s.",
                         os.path.join(self._result_path, self._substitution_template_filename))

    @staticmethod
    def _create_css_structures_filename(substitution_labels_natoms: dict) -> str:
        """
            Creates a filename for archive with css structures.

            Args:
                substitution_labels_natoms (dict): amount of substituted species in the supercell structure.

            Return:
                str: filename.
        """
        return "-".join([f"{k}_{v}" for k, v in substitution_labels_natoms.items()]) + ".zip"

    def _save_structure(self, parser_data: CifBlock, *args: str) -> None:
        """
            Saves a structure to a cif-file.

            Args:
                parser_data (CifBlock): a structural data to save.
                args (str): path to the directory to save the structure.
        """
        with open(os.path.join(self._result_path, *args), "w") as f:
            f.write(str(parser_data))

    @staticmethod
    def _init_supercell_worker(result_path: str) -> None:
        """
            Initializes supercell workers.

            Args:
                result_path (str): path to the results' directory.
        """
        logger_ = get_supercell_worker_logger(result_path)
        global supercell_worker_logger
        supercell_worker_logger = logger_

    @staticmethod
    def _supercell_worker(cmd: str, css_structures_filename: str) -> int:
        """
            Runs a Supercell worker (a process with Supercell software instance).

            Args:
                cmd (str): a command to run.

            Return:
                int: return code.
        """
        worker_output = subprocess.run(cmd, shell=True, text=True, encoding="utf-8", capture_output=True)
        if worker_output.returncode == 0:
            num_struct_before = re.search(r"The total number of combinations is (\d+)", worker_output.stdout).group(1)
            num_struct_after = re.search(r"Combinations after merge: (\d+)", worker_output.stdout).group(1)
            supercell_worker_logger.info("%s - DONE! - The total number of structures: %s - Symmetrically inequivalent structures: %s",
                                         css_structures_filename, num_struct_before, num_struct_after)
        else:
            supercell_worker_logger.info("%s - FAILED! - %s", css_structures_filename, worker_output.stderr)
        return worker_output.returncode

    def _run_supercell(self) -> None:
        """
            Runs Supercell software to create css structures.
        """
        self.logger.info("Preparing to generate CSS structures ...")
        os.makedirs(self._css_structures_path, exist_ok=True if self._rewrite_results else False)
        futures = []
        with (tqdm(range(len(self._substitution_labels_natoms_list)),
                   desc="Creating CSS structures",
                   unit=" composition",
                   ncols=200)
              as pbar,
              ProcessPoolExecutor(max_workers=self.config.num_workers,
                                  initializer=self._init_supercell_worker,
                                  initargs=(self._result_path,))
              as pool):
            for substitution_labels_natoms in self._substitution_labels_natoms_list:
                css_structures_filename = self._create_css_structures_filename(substitution_labels_natoms)
                cmd = f"supercell -m " \
                      f"-i {os.path.join(self._result_path, self._substitution_template_filename)} "\
                      f"-s {self.config.supercell} "\
                      f"-a {os.path.join(self._css_structures_path, css_structures_filename)} "\
                      f"-o {os.path.splitext(css_structures_filename)[0]} "\
                      f"-t {self.config.symmetry_tolerance}"
                for label, natoms in substitution_labels_natoms.items():
                    cmd += f' -p "{label}:p={natoms}"'
                future = pool.submit(self._supercell_worker, cmd, css_structures_filename)
                future.add_done_callback(lambda p: pbar.update())
                futures.append(future)

            num_failed_tasks = 0
            for future in as_completed(futures):
                num_failed_tasks += future.result() != 0
        self.logger.info("CSS structures are generated and saved at %s.", self._css_structures_path)
        if num_failed_tasks:
            self.logger.info("Generation of CSS structures is failed for %d compound(s)!", num_failed_tasks)
        else:
            self.logger.info("Generation of CSS structures is finished successfully!")

    @staticmethod
    def _dry_supercell_worker(cmd: str) -> str | None:
        """
            Runs a Supercell worker (a process with Supercell software instance) in dry-run mode
            to check the possibility of the css structures creation.

            Args:
                cmd (str): a command to run.

            Return:
                str or None: error message if something went wrong, None otherwise.
        """
        worker_output = subprocess.run(cmd, shell=True, text=True, encoding="utf-8", capture_output=True)
        if worker_output.returncode == 0:
            return None
        return worker_output.stderr

    def _dry_run_supercell(self) -> None:
        """
            Checks the possibility of css structures creation.
        """
        self.logger.info("Preparing to check out possibility of CSS structures creation ...")
        futures = []
        with tqdm(range(len(self._substitution_labels_natoms_list)),
                  desc="Checking out possibility of CSS structures creation",
                  unit=" composition",
                  ncols=200) as pbar:
            pool = ProcessPoolExecutor(max_workers=self.config.num_workers)
            for substitution_labels_natoms in self._substitution_labels_natoms_list:
                cmd = f"supercell -d -v 0 " \
                      f"-i {os.path.join(self._result_path, self._substitution_template_filename)} " \
                      f"-s {self.config.supercell} -t 0.7"
                for label, natoms in substitution_labels_natoms.items():
                    cmd += f' -p "{label}:p={natoms}"'
                future = pool.submit(self._dry_supercell_worker, cmd)
                future.add_done_callback(lambda p: pbar.update())
                futures.append(future)
            for future in as_completed(futures):
                if (error_message := future.result()) is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
                    if 'not found' in error_message:
                        self.logger.error("%s Install it from the https://orex.github.io/.", error_message.rstrip())
                    else:
                        self.logger.error("%s Change config-file to simplify CSS and try again.", error_message.rstrip())
                    sys.exit(1) # TODO: change this program behaviour
            pool.shutdown(wait=True, cancel_futures=False)
            self.logger.info("Checking out possibility of CSS structures creation is finished successfully!")

    @staticmethod
    def _init_collect_worker(fields: tuple, css_structures_metadata_path: str, result_path: str) -> None:
        """
            Initializes collect workers.

            Args:
                fields (tuple): names of dataframe columns where metadata collected.
                css_structures_metadata_path (str): path to archives with css structures.
                result_path (str): path to the results' directory.
        """
        global fields_, css_structures_metadata_path_, collect_worker_logger_
        fields_ = fields
        css_structures_metadata_path_ = css_structures_metadata_path
        logger = get_collect_worker_logger(result_path)
        collect_worker_logger_ = logger

    @staticmethod
    def _collect_data_one_composition(archive_path: str) -> None:
        """
            Collects meta-information about one particular composition.

            Args:
                archive_path (str): path to archive containing css structures with single composition.
        """
        css_structures_metadata = {key: [] for key in fields_}
        species_columns = fields_[6:] # NOTE: copies tuple from 6 index cause 6 previous columns are: "cif_data", "structure_filename", "composition", "space_group_no", "space_group_symbol", "weight"
        with zipfile.ZipFile(archive_path, "r") as archive:
            for structure_filename in archive.namelist():
                with archive.open(structure_filename, "r") as file:
                    file_data = file.read().decode("utf-8")
                    structure = CifParser.from_str(file_data).parse_structures(primitive=False)[0]
                    finder = SpacegroupAnalyzer(structure)
                    specie_counter = Counter(map(str, structure.species))
                    css_structures_metadata["cif_data"].append(file_data)
                    css_structures_metadata["structure_filename"].append(os.path.splitext(structure_filename)[0])
                    css_structures_metadata["composition"].append(str(structure.composition))
                    css_structures_metadata["space_group_no"].append(int(finder.get_space_group_number()))
                    css_structures_metadata["space_group_symbol"].append(finder.get_space_group_symbol())
                    css_structures_metadata["weight"].append(int(re.search(r"_w(\d+).cif", structure_filename).group(1)))
                    for species_column in species_columns:
                        specie = species_column.split('_')[0]
                        css_structures_metadata[species_column].append(specie_counter[specie] / len(structure) if specie in specie_counter else 0.0)
        css_structures_metadata_df = pd.DataFrame.from_dict(css_structures_metadata)
        css_structures_metadata_path = os.path.join(css_structures_metadata_path_,
                                                    os.path.splitext(os.path.basename(archive_path))[0] + ".pkl.gz")
        css_structures_metadata_df.to_pickle(css_structures_metadata_path)
        collect_worker_logger_.info("%s - DONE! - The total number of CSS structures: %d",
                                    os.path.splitext(os.path.basename(archive_path))[0],
                                    css_structures_metadata_df.shape[0])

    def _collect_data(self) -> None:
        """
            Collects meta-information about all css structures and save it to pandas dataframes.

            Raise:
                csslib.exceptions.ValidationError: if _all_species attribute is empty.
        """
        self.logger.info("Preparing to collect metadata of CSS structures ...")
        fields = ["cif_data", "structure_filename", "composition", "space_group_no", "space_group_symbol", "weight"]
        species = []
        for specie in self._all_species:
            species.append(f"{specie}_concentration (fictive)" if specie in self.config.fictive_atoms else f"{specie}_concentration")
        if not species:
            raise ValidationError('_all_species attribute is empty. Try to call _read_structure first!')
        fields.extend(sorted(species))
        fields = tuple(fields)
        
        os.makedirs(self._css_structures_metadata_path, exist_ok=True if self._rewrite_results else False)
        archive_paths = [os.path.join(self._css_structures_path, archive_filename)
                         for archive_filename in os.listdir(self._css_structures_path)]
        with (tqdm(range(len(os.listdir(self._css_structures_path))),
                   desc="Collecting metadata of CSS structures",
                   unit=" composition",
                   ncols=200)
              as pbar,
              ProcessPoolExecutor(max_workers=self.config.num_workers,
                                  initializer=self._init_collect_worker,
                                  initargs=(fields, self._css_structures_metadata_path, self._result_path))
              as pool):
            for archive_path in archive_paths:
                future = pool.submit(self._collect_data_one_composition, archive_path)
                future.add_done_callback(lambda _: pbar.update())
        self.logger.info("Metadata of CSS structures is collected and saved at %s.", self._css_structures_metadata_path)

    def __repr__(self):
        """
            __repr__ method of the CSS class.

            Return:
                str: information about config, stored in the class variable CSS.config.
        """
        return f"CSS object containing the following config file:\n{self.config.__repr__()}"
