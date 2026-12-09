"""
This module computes the energy.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import importlib
import json
import logging
import os
from functools import partial

from mpi4py import MPI

import gnrs.output as gout
from gnrs.core.task import TaskABC
from gnrs.gnrsutil.submit import run_submitted
from gnrs.parallel.structs import DistributedStructs

AVAILABLE_CALCULATORS = ["DFTB", "AIMS", "MACEOFF", "UMA", "VASP", "AIMNET"]
logger = logging.getLogger(__name__)


class EnergyCalculationTask(TaskABC):
    """
    Task for computing energy using DFT, semi-empirical, or MLIP methods.
    Uses ASE calculators for energy evaluation.
    """

    def __init__(
        self,
        comm: MPI.Comm,
        config: dict,
        gnrs_info: dict,
        energy_method: str,
        instance_id: str | None = None,
    ) -> None:
        """
        Initialize the energy calculation task.

        Args:
            comm: MPI communicator
            config: Config dictionary
            gnrs_info: Genarris info dictionary
            energy_method: Energy calculation method
            instance_id: Unique ID for this task instance
        """
        super().__init__(comm, config, gnrs_info, instance_id=instance_id)
        self.energy_name = energy_method.lower()
        self.energy_class = self.energy_name.upper() + "Energy"
        self.energy_file = f"gnrs.energy.{self.energy_name}"

        try:
            energy_module = importlib.import_module(self.energy_file)
            self.energy_calc = getattr(energy_module, self.energy_class)
        except (ImportError, AttributeError):
            logger.error("Unable to find requested energy calculation method.")
            logger.error(f"Available calculators: {AVAILABLE_CALCULATORS}")
            raise

    def initialize(self) -> None:
        """
        Initialize the energy calculation task.
        """
        iid = self._instance_id or self.energy_name
        title = f"Energy Calculation: {iid}"
        super().initialize(self.energy_name, title)
        logger.info(f"Starting energy calculation task: {iid}")

    def pack_settings(self) -> dict:
        """
        Pack the settings for the energy calculation task.
        """
        return self.settings(self.energy_name)

    def print_settings(self, task_settings: dict) -> None:
        """
        Print the settings for the energy calculation task.
        """
        super().print_settings(task_settings)

    def create_folders(self) -> None:
        """
        Create the folders for the energy calculation task.
        """
        super().create_folders()

    def perform_task(self, task_settings: dict) -> None:
        """
        Perform the energy calculation task.
        """
        task_settings["energy_settings"] = {}
        if task_settings.get("energy_settings_path"):
            with open(task_settings["energy_settings_path"]) as jfile:
                task_settings["energy_settings"] = json.load(jfile)

        os.chdir(self.calc_dir)
        if task_settings.get("submit"):
            calc = self.energy_calc(self.comm, task_settings, self.energy_name)
            results = run_submitted(
                self.comm,
                self.structs,
                self.calc_dir,
                self.config.get("slurm", {}),
                calc.job_command,
                calc.write_inputs,
                calc.read_output,
            )
            for name, final in results.items():
                energy = final.get_potential_energy()
                self.structs[name].info[self.energy_name] = energy
            return

        # Create and change dirs
        dir_name = "rank_" + str(self.rank)
        if not os.path.exists(dir_name):
            os.mkdir(dir_name)
        os.chdir(dir_name)

        self.rank_calc_dir = os.path.join(self.calc_dir, dir_name)
        self._load_checkpoints()

        # Calculate energy
        calc = self.energy_calc(self.comm, task_settings, self.energy_name)
        calc.run_batch(
            self.structs,
            on_structure_done=partial(self.dsdict.checkpoint_save, self.rank_calc_dir),
            done=self.dsdict.done,
        )

    def collect_results(self) -> None:
        """
        Collect the results from the energy calculation task.
        """
        super().collect_results()

    def analyze(self) -> None:
        """
        Analyze the results from the energy calculation task.
        """
        dsdict = DistributedStructs(self.structs)
        stat_dict = dsdict.get_statistics(self.energy_name)
        gout.print_sub_section("Energy Statistics")
        gout.print_dict_table(stat_dict, header=["Stat", "eV"])

    def finalize(self) -> None:
        """
        Finalize the energy calculation task.
        """
        logger.info("Completed energy calculation")
        super().finalize(self.energy_name)
