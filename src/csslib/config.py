"""Module with pydantic model classes for configs validation (Config, Substitution) and overview functions with information about available 
config fields and the example config."""

__all__ = [
    'get_available_config_fields',
    'get_example_config'
]

from csslib.logging_ import get_config_logger
from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = get_config_logger()

class Substitution(BaseModel):
    """
        Substitution field pydantic scheme class of the config.
        
        Fields:
            specie_to_substitute (str): the chemical element that must be replaced.
            substitute_with (str): the chemical element that will replace the original chemical element.
            substitution_low_limit (float): lower boundary of the substitution. Restrictions: >= 0 and < 1. Example: 0.05.
            substitution_high_limit (float): higher boundary of the substitution. Restrictions: > 0, <= 1 and > substitution_low_limit. Example: 0.5.
        
        Fields that must be empty:
            substitution_low_limit_natoms (int): the minimum number of atoms that must be replaced.
            substitution_high_limit_natoms (int): the maximum number of atoms that must be replaced.
            indices_to_substitute (list[int]): the list of atom indices that must be replaced.
            substitute_with_labels (list[str]): labels of chemical elements that will replace the original chemical elements.
            labels_to_substitute (list[str]): labels of chemical elements that must be replaced.
    """
    model_config = ConfigDict(extra="forbid")
    specie_to_substitute: str = Field(min_length=1)
    substitute_with: str = Field(min_length=1)
    substitution_low_limit: float = Field(ge=0.0, le=1.0)
    substitution_high_limit: float = Field(ge=0.0, le=1.0)
    substitution_low_limit_natoms: int | None = None
    substitution_high_limit_natoms: int | None = None
    substitution_allowed_natoms: list[int] | None = None
    indices_to_substitute: list[int] | None = None
    substitute_with_labels: list[str] | None = None
    labels_to_substitute: list[str] | None = None

    @model_validator(mode="after")
    def validate_limits(self):
        if self.substitution_high_limit < self.substitution_low_limit:
            raise ValueError("substitution_high_limit must be greater than or equal to substitution_low_limit")
        if self.specie_to_substitute == self.substitute_with:
            raise ValueError("specie_to_substitute and substitute_with must be different")
        if self.substitution_allowed_natoms is not None:
            if not self.substitution_allowed_natoms:
                raise ValueError("substitution_allowed_natoms must not be empty")
            if any(value < 0 for value in self.substitution_allowed_natoms):
                raise ValueError("substitution_allowed_natoms must contain only non-negative integers")
            self.substitution_allowed_natoms = sorted(set(self.substitution_allowed_natoms))
        return self

    def __repr__(self):
        message = '\n    Substitution(\n'
        message += f'      specie_to_substitute="{self.specie_to_substitute}",\n'
        message += f'      substitute_with="{self.substitute_with}",\n'
        message += f'      substitution_low_limit={self.substitution_low_limit},\n'
        message += f'      substitution_high_limit={self.substitution_high_limit},\n    )'
        return message
      
    def __str__(self):
        return self.__repr__()


class Config(BaseModel):
    """
        Config pydantic scheme class.
        
        Fields:
            result_dir (str): a full or relative path to the results directory.
            structure_filename (str): a full or relative path to the .cif initial structure file.
            supercell (str, optional): system replication numbers in the following format: "2x1x1", "2x2x1", ... Defaults to "1x1x1".
            num_workers (int, optional): the number of parallel processes. Defaults to 1.
            fictive_atoms (list): list with fictive atom names. Must be filled. If there are no one fictive atom type in the system fictive_atoms should be [].  
            substitution (list[Substitutions], optional): list of required substitutions for the system.
    """
    model_config = ConfigDict(extra="forbid")
    result_dir: str = Field(min_length=1)
    structure_filename: str = Field(min_length=1)
    supercell: str = Field(default="1x1x1", pattern=r"^[1-9]\d*x[1-9]\d*x[1-9]\d*$")
    num_workers: int = Field(default=1, gt=0)
    fictive_atoms: list[str]
    symmetry_tolerance: float = Field(default=0.7, gt=0.0)
    substitution: list[Substitution] | None = None
    
    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray,):
        model = super().model_validate_json(json_data)
        logger.info(f"The following config is read:\n{model}")
        return model
    
    def __repr__(self):
        message = 'Config(\n'
        message += f'  result_dir="{self.result_dir}",\n'
        message += f'  structure_filename="{self.structure_filename}",\n'
        message += f'  supercell="{self.supercell}",\n'
        message += f'  num_workers={self.num_workers},\n'
        message += f'  fictive_atoms={self.fictive_atoms},\n'
        message += f'  symmetry_tolerance={self.symmetry_tolerance},\n'
        message += f'  substitution=['
        if self.substitution is not None:
            for indx, subst in enumerate(self.substitution):
                message += subst.__repr__()
                if len(self.substitution) > 1 and indx != len(self.substitution) - 1:
                    message += ','
                if indx == len(self.substitution) - 1:
                    message += '\n  '
        message += f']\n)\n'
        return message
      
    def __str__(self):
        return self.__repr__()


def get_available_config_fields():
    """
        Prints all possible config field names.
    """
    message = '\nList of available config fields:\n'
    message += '  - "result_dir" - full or relative path to the results directory (mandatory)\n'
    message += '  - "structure_filename" - full or relative path to the .cif initial structure file (mandatory)\n'
    message += '  - "supercell" - system replication numbers in the following format: "2x1x1", "2x2x1", ... (optional, default value - "1x1x1")\n'
    message += '  - "num_workers" - number of parallel processes (optional, default value - 1)\n'
    message += '  - "fictive_atoms" - list with fictive atom names. Must be filled. If there are no one fictive atom type in the system fictive_atoms should be [] (mandatory)\n'
    message += '  - "symmetry_tolerance" - tolerance passed to Supercell for symmetry merging (optional, default value - 0.7)\n'
    message += '  - "substitution" - list of required substitutions for the system (optional). The field has the following subfields:\n'
    message += '    - "specie_to_substitute" - string with a chemical element which should be replaced (mandatory)\n'
    message += '    - "substitute_with" - string with with a chemical element that will replace the original chemical element (mandatory)\n'
    message += '    - "substitution_low_limit" - float value containing lower boundary of the substitution (mandatory). Example: 0.05\n'
    message += '    - "substitution_high_limit" - float value containing higher boundary of the substitution (mandatory). Example: 0.5\n'
    message += '    Internal parameters:\n'
    message += '    - "substitution_low_limit_natoms"\n'
    message += '    - "substitution_high_limit_natoms"\n'
    message += '    - "substitution_allowed_natoms"\n'
    message += '    - "indices_to_substitute"\n'
    message += '    - "substitute_with_labels"\n'
    message += '    - "labels_to_substitute"\n'
    message += 'Example config can be obtained by the `get_example_config` function of `csslib.config`.\n'
    logger.info(message)


def get_example_config():
    """
        Prints example config.
    """
    message = '''
{
  "result_dir": "path-to-directory-with-results",
  "structure_filename": "path-to-cif-file",
  "supercell": "1x1x1",
  "num_workers":  1,
  "fictive_atoms": ['X', 'N'],
  "symmetry_tolerance": 0.7,
  "substitution": [
    {
      "specie_to_substitute": "X",
      "substitute_with": "Y",
      "substitution_low_limit": 0.0,
      "substitution_high_limit": 0.05
    },
    {
      "specie_to_substitute": "E",
      "substitute_with": "N",
      "substitution_low_limit": 0.0,
      "substitution_high_limit": 0.06
    }
  ]
}'''
    logger.info(message)
