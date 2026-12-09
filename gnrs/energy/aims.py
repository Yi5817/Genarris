"""
This module provides the AIMSEnergy class for computing the energy using FHI-aims.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import math
from pathlib import Path

from ase import Atoms
from ase.calculators.aims import Aims, AimsProfile
from ase.io import read

from gnrs.core.energy import EnergyCalculatorABC
from gnrs.energy.presets import load_settings
from gnrs.gnrsutil.mpi_cmd import build_dft_command

_K_GRID_KEYS = {"k_grid", "kpts", "k_grid_density"}


class AIMSEnergy(EnergyCalculatorABC):
    """
    Computes the energy using FHI-aims DFT code with ASE
    """

    def __init__(self, *args) -> None:
        super().__init__(*args)
        command = build_dft_command(self.tsk_set, self.rank)
        # The command of a submitted job
        job_set = {**self.tsk_set, "use_slurm": False}
        self.job_command = f"{build_dft_command(job_set, self.rank)} > aims.out"
        self.profile = AimsProfile(
            command,
            default_species_directory=self.tsk_set["species_dir"],
        )
        # The settings file of the user overrides the preset
        self.settings = load_settings(
            "aims", self.tsk_set.get("xc"), self.tsk_set.get("dispersion")
        )
        self.settings.update(self.tsk_set["energy_settings"])
        self.calc = Aims(profile=self.profile, **self.settings)

    def initialize(self) -> None:
        """
        Initialize the energy calculator.
        """

    def structure_calc(self, xtal: Atoms, directory: str, relax: bool = False) -> Aims:
        """
        Calculator of one structure, with its own folder and k grid.

        Args:
            xtal: Crystal or ASU
            directory: Folder of the FHI-aims files
            relax: Add the keys of a relaxation by FHI-aims
        """
        settings = dict(self.settings)
        if relax:
            settings = {**load_settings("aims", None, None, relax=True), **settings}
        if xtal.pbc.all() and not _K_GRID_KEYS & settings.keys():
            k_length = self.tsk_set["k_length"]
            settings["k_grid"] = [math.ceil(k_length / a) for a in xtal.cell.lengths()]
        return Aims(profile=self.profile, directory=directory, **settings)

    def get_calculator(self, xtal: Atoms) -> Aims:
        """
        Calculator for an ASE optimizer, with the k grid of the structure.
        """
        return self.structure_calc(xtal, ".")

    def write_inputs(self, xtal: Atoms, directory: str, relax: bool = False) -> None:
        """
        Write control.in and geometry.in of one structure.

        Args:
            xtal: Crystal or ASU
            directory: Folder of the FHI-aims files
            relax: Add the keys of a relaxation by FHI-aims
        """
        calc = self.structure_calc(xtal, directory, relax)
        calc.write_inputfiles(xtal, ["energy"])

    @staticmethod
    def read_output(directory: str) -> Atoms:
        """
        Last geometry of a finished FHI-aims run, with its energy.

        Args:
            directory: Folder of the FHI-aims files

        Raises:
            RuntimeError: The run did not end normally.
        """
        output = Path(directory) / "aims.out"
        if "Have a nice day" not in output.read_text():
            raise RuntimeError(f"{output} has no normal end")

        return read(output, format="aims-output", parallel=False)

    def compute(self, xtal: Atoms) -> None:
        """
        Compute the energy of the crystal.
        """
        xtal.calc = self.structure_calc(xtal, self.name)
        xtal.info[self.energy_name] = xtal.get_potential_energy()

    def finalize(self) -> None:
        """
        Finalize the energy calculator.
        """
