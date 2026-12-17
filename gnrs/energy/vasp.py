"""
This module provides the VASPEnergy class for computing the energy using VASP.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import ase.parallel
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.calculators.vasp import Vasp
from ase.io import read

from gnrs.core.energy import EnergyCalculatorABC
from gnrs.energy.presets import load_settings
from gnrs.gnrsutil.mpi_cmd import build_dft_command

if TYPE_CHECKING:
    from ase import Atoms


class SerialVasp(Vasp):
    """
    ASE reads the VASP output collectively under MPI (rank 0 reads and
    broadcasts); here every rank reads the files of its own structure.
    """

    def calculate(self, *args, **kwargs) -> None:
        world = ase.parallel.world
        ase.parallel.world = ase.parallel.DummyMPI()
        try:
            super().calculate(*args, **kwargs)
        finally:
            ase.parallel.world = world


class VASPEnergy(EnergyCalculatorABC):
    """
    Computes the energy using VASP DFT code.

    Without ``xc``, ASE writes the inputs from the settings file
    (https://docs.ase-lib.org/ase/calculators/vasp.html). With ``xc``, the
    atomate2 input sets write them from the shipped INCAR tags.
    """

    def __init__(self, *args) -> None:
        super().__init__(*args)
        command = build_dft_command(self.tsk_set, self.rank)
        self.local_command = f"{command} > vasp.out"
        # The command of a submitted job
        job_set = {**self.tsk_set, "use_slurm": False}
        self.job_command = f"{build_dft_command(job_set, self.rank)} > vasp.out"
        self.calc = None
        if self.tsk_set.get("xc") is None:
            self.calc = SerialVasp(command=command, **self.tsk_set["energy_settings"])

    def write_inputs(self, xtal: Atoms, directory: str, relax: bool = False) -> None:
        """
        Write INCAR, KPOINTS, POSCAR and POTCAR of one structure.

        Args:
            xtal: Crystal
            directory: Folder of the VASP files
            relax: Add the tags of a relaxation by VASP
        """
        if self.tsk_set.get("xc") is None:
            raise ValueError("[vasp] xc is required to write the VASP inputs.")
        # atomate2 is the optional extra gnrs[vasp]
        from atomate2.vasp.sets.core import RelaxSetGenerator, StaticSetGenerator
        from pymatgen.io.ase import AseAtomsAdaptor

        # The settings file of the user overrides the preset
        incar = load_settings(
            "vasp", self.tsk_set["xc"], self.tsk_set.get("dispersion"), relax
        )
        incar.update(self.tsk_set["energy_settings"])
        generator = (RelaxSetGenerator if relax else StaticSetGenerator)(
            user_incar_settings=incar,
            user_potcar_functional=self.tsk_set["potcar_functional"],
            auto_kspacing=True,
            sort_structure=False,
        )
        # POSCAR lists the atoms by element; order.npy restores the order
        order = np.argsort(xtal.numbers, kind="stable")
        structure = AseAtomsAdaptor.get_structure(xtal[order])
        generator.get_input_set(structure).write_input(directory)
        np.save(Path(directory) / "order.npy", order)

    @staticmethod
    def read_output(directory: str) -> Atoms:
        """
        Last geometry of a finished VASP run, with its energy.

        Args:
            directory: Folder of the VASP files

        Raises:
            RuntimeError: The run did not end normally.
        """
        output = Path(directory) / "OUTCAR"
        if "General timing and accounting" not in output.read_text():
            raise RuntimeError(f"{output} has no normal end")
        # ase.io.read is a collective call under MPI unless parallel=False
        final = read(output, format="vasp-out", parallel=False)
        energy = final.get_potential_energy()
        # Slicing drops the calculator
        final = final[np.argsort(np.load(Path(directory) / "order.npy"))]
        final.calc = SinglePointCalculator(final, energy=energy)
        return final

    def compute(self, xtal: Atoms) -> None:
        """
        Compute the energy of the crystal.
        """
        if self.calc is not None:
            super().compute(xtal)
            return
        self.write_inputs(xtal, self.name)
        subprocess.run(self.local_command, shell=True, cwd=self.name, check=True)
        final = self.read_output(self.name)
        xtal.info[self.energy_name] = final.get_potential_energy()
