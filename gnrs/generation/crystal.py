"""
This module provides the molecular crystal generator.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import logging
import os
import time

import numpy as np
from ase import Atoms
from mpi4py import MPI

import gnrs.output as gout
import gnrs.parallel as gp
from gnrs.cgenarris import pygenarris_mpi as pg_mpi
from gnrs.core import folders
from gnrs.core.generator import GeneratorABC
from gnrs.core.molecule import Molecule
from gnrs.gnrsutil.molecule_bonding import get_vdw_distance_cutoff_matrix
from gnrs.gnrsutil.volume_estimation import predict_cell_volume
from gnrs.parallel.structs import DistributedStructs

logger = logging.getLogger(__name__)


class CRYSTALGenerator(GeneratorABC):
    """
    Generates random molecular crystals in all compatible space groups.
    """

    title = "Crystal Generation"

    def __init__(self, comm: MPI.Comm, config: dict, gnrs_info: dict) -> None:
        """
        Initialize the crystal generator.

        Args:
            comm: MPI communicator
            config: Config dictionary
            gnrs_info: Genarris info dictionary
        """
        super().__init__(comm, config, gnrs_info)
        self.spg_distribution = None
        self.stoic = None
        self.ucv_mean = None
        self.ucv_std = None
        self.ucv_mult = None
        self.sr = None
        self.cutoff_matrix = None
        self.hbond = None

    def pack_settings(self, settings: dict) -> dict:
        """
        Pack settings needed for structure generation.

        Args:
            settings: Options of the task's config section

        Returns:
            Task settings dictionary
        """
        self.seed = int(settings.get("seed", gp.base_seed))
        task_set = {
            "seed": self.seed,
            "z": self.config["master"]["z"],
            "molecule_path": self.config["master"]["molecule_path"],
            **settings,
        }

        self.spg_distribution = task_set["spg_distribution_type"]
        self.stoic = task_set["stoichiometry"]
        if len(self.stoic) != len(task_set["molecule_path"]):
            raise ValueError(
                "stoichiometry needs one entry per molecule in molecule_path."
            )

        if isinstance(self.spg_distribution, list):
            task_set["spg_distribution_type"] = "custom"

        self.ucv_mean = task_set.pop(
            "ucv_mean", task_set.pop("unit_cell_volume_mean", None)
        )
        self.ucv_std = task_set.pop(
            "ucv_std", task_set.pop("unit_cell_volume_std", None)
        )
        self.ucv_mult = task_set.pop("ucv_mult", task_set.pop("volume_mult", 1.5))
        self.sr = task_set.pop("sr", task_set.pop("specific_radius_proportion", 0.95))
        self._predict_cell_volume(task_set["z"])
        task_set["ucv_mean"] = self.ucv_mean
        task_set["ucv_std"] = self.ucv_std
        task_set["sr"] = self.sr

        # Get van der waal cutoff matrix for structure checks
        gout.emit("Constructing van der Waals cutoff matrix...")
        logger.debug("Getting van der waal distance cutoff matrix")
        self.cutoff_matrix, self.hbond = get_vdw_distance_cutoff_matrix(
            mol_path=task_set["molecule_path"],
            z=task_set["z"],
            sr=task_set["sr"],
            natural_cutoff_mult=task_set["natural_cutoff_mult"],
        )
        task_set["cutoff_matrix"] = self.cutoff_matrix
        gout.emit("van der Waals cutoff matrix constructed")
        return task_set

    def print_settings(self, task_set: dict) -> None:
        """
        Print settings for the generation task.

        Args:
            task_set: Task settings dictionary
        """
        ucv_mean = task_set["ucv_mean"]
        ucv_std = task_set["ucv_std"]
        gout.emit(f"Predicted unit cell volume = {ucv_mean:.1f} A^3.")
        gout.emit(
            f"Standard deviation of unit cell volume distribution = {ucv_std:.1f} A^3."
        )
        gout.emit("")

        if self.hbond:
            gout.emit(f"Hydrogen bond corrections applied to: {self.hbond}")
        else:
            gout.emit("No Hydrogen bond corrections applied")
        gout.emit("")

        gout.print_dict_table(task_set, ["Option", "Value"], skip=("cutoff_matrix",))

        gout.emit(
            "Passing control to cgenarris, fast and scalable structure generator...\n"
        )
        gout.single_separator()
        gout.emit("")

    def write_inputs(self, calc_dir: str, asu: Atoms | None = None) -> None:
        """
        Write the molecule, space group list and cutoff matrix for cgenarris.

        Args:
            calc_dir: Folder cgenarris runs in
            asu: Asymmetric unit that cgenarris places instead of the molecule
        """
        # Copy molecule to tmp/generation folder
        # Save number of atoms in the molecule in rtm_set
        self.gnrs_info["n_atoms_in_mol"] = []
        for i, mpth in enumerate(self.gnrs_info["molecule_path"]):
            mol = Molecule.read(mpth)
            gen_mol_path = os.path.join(calc_dir, "geometry.in")
            self.gnrs_info["n_atoms_in_mol"].append(len(mol))
            mol.write(gen_mol_path, format="aims")
        if asu is not None:
            asu.write(gen_mol_path, format="aims")

        # Check if only selected spacegroups are requested
        # And create spg file for the given spg
        if isinstance(self.spg_distribution, list) and self.is_master:
            spg_file = os.path.join(calc_dir, "spg")
            with open(spg_file, "w") as sfile:
                for spg in self.spg_distribution:
                    print(spg, file=sfile)

        # Write cutoff matrix to file
        if self.is_master:
            np.savetxt(os.path.join(calc_dir, "cutoff_matrix.txt"), self.cutoff_matrix)

    def generate(self, task_set: dict, calc_dir: str) -> None:
        """
        Generate the crystals with cgenarris.

        Args:
            task_set: Task settings dictionary
            calc_dir: Folder of the generation task
        """
        # change working dir to generation
        os.chdir(calc_dir)

        # Unpack and call cgenarris
        seed = task_set["seed"]
        z = task_set["z"]
        tol = task_set["tol"]
        symprec = task_set["symprec"]
        ucv_mean = task_set["ucv_mean"]
        ucv_std = task_set["ucv_std"]
        cutoff_matrix = np.array(task_set["cutoff_matrix"], dtype="float32")
        num_structs = task_set["num_structures_per_spg"]
        max_attempts = task_set["max_attempts_per_spg"]
        vol_attempts = task_set["max_attempts_per_volume"]
        spg_type = task_set["spg_distribution_type"]
        norm_dev = task_set["lattice_norm_dev"]
        angle_std = task_set["lattice_angle_std"]

        pg_mpi.mpi_generate_molecular_crystals_with_vdw_cutoff_matrix(
            cutoff_matrix,
            num_structs,
            z,
            ucv_mean,
            ucv_std,
            tol,
            max_attempts,
            spg_type,
            vol_attempts,
            seed,
            norm_dev,
            angle_std,
            symprec,
            self.comm,
        )

        os.chdir(self.gnrs_info["work_dir"])
        gout.single_separator()
        gout.emit("")
        logger.info("Completed generation")

    def generate_from_asus(self, task_set: dict, calc_dir: str, structs: dict) -> None:
        """
        Generate crystals from each asymmetric unit (ASU) of a pool.

        cgenarris runs once per ASU in ``calc_dir/<ASU name>`` and places the
        ASU as one rigid unit, so ``z`` counts ASUs per cell. The runs are
        merged into ``calc_dir/geometry.out``.

        Args:
            task_set: Task settings dictionary
            calc_dir: Folder of the generation task
            structs: ASUs on this rank
        """
        parts = self.comm.allgather(structs)
        asus = {name: asu for part in parts for name, asu in part.items()}
        # Seed 0 asks for a fresh seed; rank 0 draws it for all ranks
        entropy = task_set["seed"] or self.comm.bcast(
            np.random.SeedSequence().entropy if self.is_master else None, root=0
        )
        children = np.random.SeedSequence(entropy).spawn(len(asus))
        for name, child in zip(sorted(asus), children):
            asu_dir = os.path.join(calc_dir, name)
            folders.mkdir(asu_dir)
            self.write_inputs(asu_dir, asus[name])
            self.comm.barrier()
            # Independent stream per ASU, as a nonzero seed that fits a C int
            seed = int(child.generate_state(1)[0] % 2**30) + 1
            self.generate({**task_set, "seed": seed}, asu_dir)

        if self.is_master:
            header = "####### BEGIN STRUCTURE #######\n"
            with open(os.path.join(calc_dir, "geometry.out"), "w") as merged:
                for name in sorted(asus):
                    with open(os.path.join(calc_dir, name, "geometry.out")) as part:
                        # Parent ASU of every crystal, read back into info["asu"]
                        merged.write(
                            part.read().replace(header, f"{header}#asu = {name}\n")
                        )

    def analyze(self, structs: dict) -> None:
        """
        Report volume statistics of the generated crystals.

        Args:
            structs: Generated structures on this rank
        """
        logger.debug("Performing analysis")
        sdict = DistributedStructs(structs)
        num_structs = sdict.get_num_structs()
        vol_stat = sdict.get_statistics("get_volume", ptype="method")
        gout.print_sub_section("Pool Analysis")
        gout.emit(f"Total number of generated structures = {num_structs}")
        gout.emit("")
        gout.emit("Unit Cell Volume Statistics:")
        gout.print_dict_table(vol_stat, header=["Stat", "Volume (A^3)"])

    def _predict_cell_volume(self, Z: int) -> None:
        """
        Predict the unit cell volume.

        Args:
            Z: Number of molecules in the unit cell
        """
        # Estimate unit cell volume and send it to other cores
        if self.ucv_mean == "predict" and self.is_master:
            logger.info("Predicting unit cell volume using builtin PyMoVE model...")
            gout.emit("Predicting unit cell volume using builtin PyMoVE model.")
            start_time = time.time()

            pred_volume = 0.0
            for molecule_path, st in zip(self.gnrs_info["molecule_path"], self.stoic):
                pred_volume += predict_cell_volume(molecule_path, seed=self.seed) * st

            self.ucv_mean = pred_volume * Z * self.ucv_mult
            elapsed_time = time.time() - start_time

            logger.debug(f"Predicted molecular volume: {pred_volume:.2f} A^3")
            logger.debug(f"Final unit cell volume: {self.ucv_mean:.2f} A^3")
            gout.emit(
                f"Unit cell volume prediction completed in {elapsed_time:.1f} seconds."
            )

        self.ucv_mean = self.comm.bcast(self.ucv_mean, root=0)
        self.ucv_std = self.ucv_mean * self.ucv_std  # Get std in A^3
