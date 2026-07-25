"""Pydantic request models for the CSSlib agent tools."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SubstitutionRequest(StrictModel):
    """One explicitly specified substitution grid."""

    source_species: str = Field(min_length=1)
    target_species: str = Field(min_length=1)
    min_percent: Decimal = Field(ge=0, le=100)
    max_percent: Decimal = Field(ge=0, le=100)
    step_percent: Decimal = Field(gt=0, le=100)
    percentage_basis: Literal["total_atoms", "source_species"]

    @model_validator(mode="after")
    def validate_substitution(self):
        if self.source_species == self.target_species:
            raise ValueError("source_species and target_species must be different")
        if self.max_percent < self.min_percent:
            raise ValueError("max_percent must be greater than or equal to min_percent")
        return self


class CSSGenerationRequest(StrictModel):
    """Complete scientific and operational input for CSS estimation/generation."""

    workdir: str = Field(min_length=1)
    cif_path: str = Field(min_length=1)
    result_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    supercell: str = Field(max_length=32, pattern=r"^[1-9]\d*x[1-9]\d*x[1-9]\d*$")
    substitutions: list[SubstitutionRequest] = Field(min_length=1)
    fictive_atoms: list[str]
    symmetry_tolerance: float = Field(gt=0)
    num_workers: int = Field(gt=0)
    constraint_mode: Literal["none", "enforce"]
    oxidation_states: dict[str, Decimal] | None = None
    target_net_charge: Decimal | None = None
    charge_tolerance: Decimal = Field(default=Decimal("1e-8"), ge=0)
    allowed_final_compositions: list[dict[str, int]] | None = None

    @field_validator("fictive_atoms")
    @classmethod
    def unique_fictive_atoms(cls, value: list[str]) -> list[str]:
        if any(not item for item in value):
            raise ValueError("fictive_atoms must not contain empty names")
        if len(set(value)) != len(value):
            raise ValueError("fictive_atoms must not contain duplicates")
        return value

    @model_validator(mode="after")
    def unique_substitutions(self):
        pairs = [(item.source_species, item.target_species) for item in self.substitutions]
        if len(set(pairs)) != len(pairs):
            raise ValueError("duplicate source/target substitution pairs are not allowed")
        sources = {item.source_species for item in self.substitutions}
        targets = {item.target_species for item in self.substitutions}
        coupled = sources & targets
        if coupled:
            names = ", ".join(sorted(coupled))
            raise ValueError(f"coupled substitutions are not supported; species are both source and target: {names}")
        charge_fields = (self.oxidation_states, self.target_net_charge)
        if (charge_fields[0] is None) != (charge_fields[1] is None):
            raise ValueError("oxidation_states and target_net_charge must be provided together")
        if self.constraint_mode == "none":
            if self.oxidation_states is not None or self.allowed_final_compositions is not None:
                raise ValueError("scientific constraints must be omitted when constraint_mode is 'none'")
        elif self.oxidation_states is None and self.allowed_final_compositions is None:
            raise ValueError(
                "constraint_mode 'enforce' requires charge-balance fields or allowed_final_compositions"
            )
        if self.oxidation_states is not None:
            if not self.oxidation_states or any(not name for name in self.oxidation_states):
                raise ValueError("oxidation_states must contain non-empty species names")
            if any(not value.is_finite() for value in self.oxidation_states.values()):
                raise ValueError("oxidation_states must contain only finite values")
            if self.target_net_charge is None or not self.target_net_charge.is_finite():
                raise ValueError("target_net_charge must be finite")
        if not self.charge_tolerance.is_finite():
            raise ValueError("charge_tolerance must be finite")
        if self.allowed_final_compositions is not None:
            if not self.allowed_final_compositions:
                raise ValueError("allowed_final_compositions must not be empty")
            normalized = []
            for composition in self.allowed_final_compositions:
                if not composition or any(not name for name in composition):
                    raise ValueError("each allowed final composition must contain non-empty species names")
                if any(count < 0 for count in composition.values()):
                    raise ValueError("allowed final atom counts must be non-negative")
                normalized.append(tuple(sorted((name, count) for name, count in composition.items() if count)))
            if len(set(normalized)) != len(normalized):
                raise ValueError("allowed_final_compositions must not contain duplicates")
        return self


class StructureDownloadRequest(StrictModel):
    """A fixed-provider structure acquisition request with an explicit cache."""

    provider: Literal["materials_project", "aflow"]
    material_id: str = Field(min_length=1)
    output_path: str = Field(min_length=1)
    cache_dir: str = Field(min_length=1)
    refresh_cache: bool = False
    overwrite_output: bool = False


class SymmetrySelection(StrictModel):
    threshold: int = Field(ge=1, le=230)
    relation: Literal["at_least", "at_most"]


class DatasetRequest(StrictModel):
    """Dataset selection, optionally appended to an existing selected dataset."""

    source_path: str = Field(min_length=1)
    output_path: str = Field(min_length=1)
    symmetry: SymmetrySelection | None = None
    random_count: int | None = Field(default=None, gt=0)
    random_seed: int = 8888
    append_to: str | None = None
    deduplicate_by: Literal["structure_filename", "none"] = "structure_filename"
    overwrite_output: bool = False


class CommandRequest(StrictModel):
    launcher: Literal["mpi", "slurm"]
    binary: str = Field(min_length=1)
    prefix: str | None = None
    mpi_prefix: str = "mpirun"
    cores_number: int | None = Field(default=None, gt=0)
    partition: str | None = None
    nodes: int | None = Field(default=None, gt=0)
    ntasks: int | None = Field(default=None, gt=0)
    cpu_per_task: int | None = Field(default=None, gt=0)
    memory: str | None = None
    time_limit: str | None = None
    exclude_nodes: str | None = None

    @field_validator("binary")
    @classmethod
    def validate_binary_token(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_./:+-]+", value):
            raise ValueError(
                "binary must be a literal executable name/path using only letters, digits, _, ., /, :, +, or -"
            )
        return value

    @field_validator("prefix", "mpi_prefix", "partition", "memory", "time_limit", "exclude_nodes")
    @classmethod
    def reject_shell_metacharacters(cls, value: str | None) -> str | None:
        if value is not None and re.search(r"[\s;&|`$<>()'\"\r\n*?{}\\~#]", value):
            raise ValueError("whitespace, globbing and shell metacharacters are not allowed in command fields")
        return value

    @model_validator(mode="after")
    def validate_launcher_fields(self):
        if self.launcher == "mpi":
            if self.cores_number is None:
                raise ValueError("cores_number is required for MPI")
            if self.prefix is not None and self.prefix not in {
                "mpi", "mpirun", "mpirun.mpich", "mpirun.openmpi", "mpiexec",
                "mpiexec.hydra", "mpiexec.mpich", "mpiexec.openmpi",
            }:
                raise ValueError("unsupported MPI prefix")
        else:
            missing = [
                name for name, value in (
                    ("partition", self.partition),
                    ("nodes", self.nodes),
                    ("ntasks", self.ntasks),
                    ("cpu_per_task", self.cpu_per_task),
                    ("time_limit", self.time_limit),
                ) if value is None
            ]
            if missing:
                raise ValueError(f"SLURM requires explicit fields: {', '.join(missing)}")
            if self.prefix is not None and self.prefix not in {"sbatch", "srun"}:
                raise ValueError("unsupported SLURM prefix")
            if self.mpi_prefix not in {
                "mpi", "mpirun", "mpirun.mpich", "mpirun.openmpi", "mpiexec",
                "mpiexec.hydra", "mpiexec.mpich", "mpiexec.openmpi",
            }:
                raise ValueError("unsupported SLURM MPI prefix")
        return self


class RemoteTarget(StrictModel):
    server: str = Field(min_length=1)
    username: str = Field(min_length=1)
    port: int = Field(default=22, ge=1, le=65535)
    auth_mode: Literal["ssh_agent", "key_file", "password_env"]
    key_filename: str | None = None
    passphrase_env: Literal["CSSLIB_SSH_KEY_PASSPHRASE"] | None = None
    password_env: Literal["CSSLIB_SSH_PASSWORD"] | None = None
    host_keys_path: str | None = None
    use_sftp: bool = True

    @model_validator(mode="after")
    def validate_auth(self):
        if self.auth_mode == "key_file" and self.key_filename is None:
            raise ValueError("key_filename is required for key_file authentication")
        if self.auth_mode != "key_file" and self.key_filename is not None:
            raise ValueError("key_filename is only valid with key_file authentication")
        if self.auth_mode == "password_env" and self.password_env is None:
            raise ValueError("password_env is required for password_env authentication")
        if self.auth_mode != "password_env" and self.password_env is not None:
            raise ValueError("password_env is only valid with password_env authentication")
        if self.auth_mode != "key_file" and self.passphrase_env is not None:
            raise ValueError("passphrase_env is only valid with key_file authentication")
        return self


class CalculationRequest(StrictModel):
    """A reproducible local or single-server VASP/QE calculation request."""

    engine: Literal["vasp", "espresso"]
    dataset_path: str = Field(min_length=1)
    execution_path: str = Field(min_length=1)
    local_result_path: str = Field(min_length=1)
    input_paths: list[str] = Field(min_length=1)
    command: CommandRequest
    max_workers: int = Field(gt=0)
    minimum_free_disk_bytes: int = Field(default=1024**3, ge=0)
    target_mode: Literal["local", "remote"]
    remote: RemoteTarget | None = None
    loading_files: list[str] | None = None
    assemble_potcar: bool = False
    potcar_dir: str | None = None
    potcar_map: dict[str, str] | None = None

    @model_validator(mode="after")
    def validate_target_and_engine(self):
        if self.target_mode == "remote" and self.remote is None:
            raise ValueError("remote configuration is required for remote calculations")
        if self.target_mode == "local" and self.remote is not None:
            raise ValueError("remote configuration must be omitted for local calculations")
        if self.engine == "espresso" and (self.assemble_potcar or self.potcar_dir or self.potcar_map):
            raise ValueError("POTCAR options are only valid for VASP")
        if self.assemble_potcar and self.potcar_dir is None:
            raise ValueError("potcar_dir is required when assemble_potcar is true")
        if not self.assemble_potcar and (self.potcar_dir is not None or self.potcar_map is not None):
            raise ValueError("potcar_dir and potcar_map are only valid when assemble_potcar is true")
        if self.potcar_map is not None:
            for species, value in self.potcar_map.items():
                if not species or not value:
                    raise ValueError("potcar_map keys and values must be non-empty")
                pure = PurePosixPath(value.replace("\\", "/"))
                if pure.is_absolute() or ".." in pure.parts or re.match(r"^[A-Za-z]:", value):
                    raise ValueError("potcar_map values must be relative paths inside potcar_dir")
        return self
