"""
This module provides the GeometryOptimizationTask class for performing geometry optimization tasks.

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
from gnrs.core.registry import merge_settings, resolve_tasks
from gnrs.core.task import TaskABC
from gnrs.gnrsutil.core import check_no_changes_in_covalent_matrix
from gnrs.gnrsutil.molecule_bonding import get_vdw_distance_cutoff_matrix
from gnrs.gnrsutil.submit import run_submitted
from gnrs.parallel.io import read_parallel
from gnrs.parallel.structs import DistributedStructs

AVAILABLE_METHODS = ["LBFGS", "BFGS", "RIGID_PRESS", "SYMM_RIGID_PRESS"]
AVAILABLE_ENERGY_METHODS = ["DFTB", "AIMS", "MACEOFF", "UMA", "VASP", "AIMNET"]
logger = logging.getLogger(__name__)


class GeometryOptimizationTask(TaskABC):
    """
    Task for relaxing geometry of crystal structures.
    """

    def __init__(
        self,
        comm: MPI.Comm,
        config: dict,
        gnrs_info: dict,
        optimizer: str,
        energy_method: str | None = None,
        instance_id: str | None = None,
    ) -> None:
        """
        Initialize the geometry optimization task.

        Args:
            comm: MPI communicator
            config: Config dictionary
            gnrs_info: Genarris info dictionary
            optimizer: Optimizer
            energy_method: Energy calculator(optional)
            instance_id: Unique ID for this task instance
        """
        super().__init__(comm, config, gnrs_info, instance_id=instance_id)
        self.opt_name = optimizer.lower()
        self.opt_class = f"{self.opt_name.upper()}Optimizer"
        # Set task name and energy method
        if energy_method is not None:
            self.energy_method = energy_method.lower()
            self.energy_class = f"{self.energy_method.upper()}Energy"
            self.task_name = f"{self.opt_name}_{self.energy_method}"
        else:
            self.energy_method = None
            self.task_name = self.opt_name

        self.energy_set = {}
        self.structs = None
        self.dsdict = None
        self.rank_calc_dir = None
        self.opt_calc = None
        self.energy_calc = None

    def initialize(self) -> None:
        """
        Initialize the optimization task.
        """
        iid = self._instance_id or self.task_name
        title = f"Geometry Optimization: {iid}"
        super().initialize(self.task_name, title)
        logger.info(f"Starting geometry optimization task: {iid}")

        # If struct_path specified, use it instead of default
        spath = self.settings(self.opt_name).get("struct_path")
        if spath is not None and self._reads_struct_path():
            logger.info(f"Reading from user given file {spath}")
            self.structs = read_parallel(spath)

        # Log the optimizer being used
        if self.opt_name == "native":
            gout.emit(f"Relaxing with {self.energy_method} in submitted jobs.")
        elif self.energy_method is not None:
            gout.emit(
                f"Using ASE {self.opt_name} optimizer with {self.energy_method} energy method."
            )
        else:
            gout.emit("Using builtin optimizer.")

        self._load_modules()

    def _reads_struct_path(self) -> bool:
        """
        Whether this task takes its input from ``[<optimizer>] struct_path``.

        Only the first task in the workflow that uses this optimizer does;
        later ones continue from the previous task's output. Decided from the
        task list rather than by consuming the setting, so it holds on a
        restart that skips the first task.

        Returns:
            True if this task reads ``struct_path``.
        """
        specs = resolve_tasks(self.config.get("workflow", {}).get("tasks", []))
        first = next(s.instance_id for s in specs if self.opt_name in s.sections)
        return first == self._active_instance_id

    def _generation_settings(self) -> dict:
        """
        Settings of the crystal generation task that precedes this task in
        the workflow (its type section plus its instance section).
        """
        settings = {}
        for spec in resolve_tasks(self.config.get("workflow", {}).get("tasks", [])):
            if spec.instance_id == self._active_instance_id:
                break
            if spec.task_type in ("crystal_generation", "generation"):
                settings = merge_settings(self.config, spec, spec.task_type)
        return settings

    def _load_modules(self) -> None:
        """
        Load the required optimizer and energy calculator modules.

        Raises:
            ImportError: If the requested optimization method or energy calculator is not found.
        """
        # Check if optimization method is implemented; native has no optimizer
        self.opt_file = f"gnrs.optimize.{self.opt_name}"
        try:
            if self.opt_name != "native":
                opt_module = importlib.import_module(self.opt_file)
                self.opt_calc = getattr(opt_module, self.opt_class)
        except (ImportError, AttributeError):
            logger.error("Unable to find requested optimization method.")
            logger.error(f"Available methods: {AVAILABLE_METHODS}")
            raise

        # If the builtin optimizer is used instead of ASE
        if self.energy_method is None:
            return

        # Check if energy calculator is implemented within gnrs
        self.energy_file = f"gnrs.energy.{self.energy_method}"
        try:
            energy_module = importlib.import_module(self.energy_file)
            self.energy_calc = getattr(energy_module, self.energy_class)
        except (ImportError, AttributeError):
            logger.error("Unable to find requested energy calculation method.")
            logger.error(f"Available methods: {AVAILABLE_ENERGY_METHODS}")
            raise

    def pack_settings(self) -> dict:
        """
        Pack settings for the optimization task.

        Returns:
            dict: Task settings dictionary
        """
        task_set = self.settings(self.opt_name)
        task_set.pop("struct_path", None)

        if self.opt_name in ["rigid_press", "symm_rigid_press"]:
            task_set["z"] = self.config["master"]["z"]
            task_set["mol_path"] = self.gnrs_info["molecule_path"]
            task_set["stoichiometry"] = self._generation_settings().get(
                "stoichiometry", [1]
            )
            sr = task_set.pop("sr")
            cutoff_mult = task_set.pop("natural_cutoff_mult")
            cutoff_matrix, hbond = get_vdw_distance_cutoff_matrix(
                self.gnrs_info["molecule_path"], task_set["z"], sr, cutoff_mult
            )
            task_set["cutoff_matrix"] = cutoff_matrix

        # Pack settings for energy method separately in self.energy_set
        if self.energy_method is not None:
            legacy = task_set.pop("energy_method", None)
            if legacy and legacy != self.energy_method:
                gout.warning(
                    f"[{self.opt_name}] energy_method = {legacy} is ignored; the "
                    f"settings of [{self.energy_method}] are used."
                )
            self.energy_set = self.settings(self.energy_method)

        return task_set

    def print_settings(self, task_set: dict) -> None:
        """
        Print the task settings.

        Args:
            task_set: Task settings dictionary
        """
        gout.emit("Optimization Settings:")
        gout.print_dict_table(task_set, ["Option", "Value"], skip=("cutoff_matrix",))
        if self.energy_method is not None:
            gout.emit("Energy Settings:")
            super().print_settings(self.energy_set)

    def create_folders(self) -> None:
        """
        Create the necessary folders for the optimization task.
        """
        super().create_folders()

    def perform_task(self, task_set: dict) -> None:
        """
        Perform the optimization task.

        Args:
            task_set: Task settings dictionary
        """
        gpu_mgr = None
        dft_serial = False
        if self.energy_method is not None:
            self.energy_set["energy_settings"] = {}
            set_file = self.energy_set.get("energy_settings_path")
            if set_file is not None:
                with open(set_file) as jfile:
                    self.energy_set["energy_settings"] = json.load(jfile)
            ec_obj = self.energy_calc(self.comm, self.energy_set, self.energy_method)
            if self.opt_name == "native":
                self._relax_submitted(ec_obj, task_set["skip_bond_check"])
                return
            e_calc = ec_obj.get_calculator
            gpu_mgr = ec_obj._gpu_mgr
            dft_serial = ec_obj._dft_serial_mode
        else:
            e_calc = None

        # Create and change into dir for each rank.
        os.chdir(self.calc_dir)
        dir_name = f"rank_{self.rank}"
        os.makedirs(dir_name, exist_ok=True)
        # Each rank runs in its own folder: DFT codes and ASE write files there
        os.chdir(dir_name)
        self.rank_calc_dir = os.path.join(self.calc_dir, dir_name)
        self._load_checkpoints()

        # Run optimization
        gout.emit("Optimizing structures...")
        opt = self.opt_calc(
            self.comm,
            task_set,
            self.opt_name,
            self.energy_method,
            e_calc,
            gpu_mgr,
            dft_serial,
        )

        opt.run_batch(
            self.structs,
            on_structure_done=partial(self.dsdict.checkpoint_save, self.rank_calc_dir),
            done=self.dsdict.done,
        )
        self._remove_broken_structures()
        gout.emit("Completed optimizations.")

    def _relax_submitted(self, code, skip_bond_check: bool) -> None:
        """
        Relax every structure with the DFT code itself, one job per structure.

        Args:
            code: Energy calculator of the DFT code
            skip_bond_check: Keep the structures whose covalent bonds changed
        """
        results = run_submitted(
            self.comm,
            self.structs,
            self.calc_dir,
            self.config.get("slurm", {}),
            code.job_command,
            partial(code.write_inputs, relax=True),
            code.read_output,
        )
        for name, final in results.items():
            xtal = self.structs[name]
            initial = xtal.copy()
            xtal.set_cell(final.cell)
            xtal.positions = final.positions
            xtal.info[self.task_name] = final.get_potential_energy()
            if not skip_bond_check:
                xtal.info["native_bonds_intact"] = check_no_changes_in_covalent_matrix(
                    initial, xtal
                )
        self._remove_broken_structures()
        gout.emit("Completed optimizations.")

    def _remove_broken_structures(self) -> None:
        """
        Remove the structures whose covalent bonds changed during optimization.
        Must be called by all ranks.
        """
        key = f"{self.opt_name}_bonds_intact"
        broken = [n for n, x in self.structs.items() if not x.info.get(key, True)]
        for name in broken:
            del self.structs[name]
        n_broken = self.comm.allreduce(len(broken))
        if n_broken:
            gout.emit(
                f"Removed {n_broken} structure(s) whose covalent bonds changed "
                "during optimization."
            )

    def collect_results(self):
        super().collect_results()

    def analyze(self) -> None:
        """
        Analyze the results of the optimization task.
        """
        dsdict = DistributedStructs(self.structs)
        if self.pool_is_periodic():
            vol_stat = dsdict.get_statistics("get_volume", ptype="method")
            gout.print_sub_section("Unit Cell Volume Statistics")
            gout.print_dict_table(vol_stat, header=["Stat", "Volume (A^3)"])

        if self.energy_method is not None:
            energy_stat = dsdict.get_statistics(f"{self.opt_name}_{self.energy_method}")
            gout.print_sub_section("Energy Statistics")
            gout.print_dict_table(energy_stat, header=["Stat", "Energy (eV)"])

    def finalize(self) -> None:
        """
        Finalize the optimization task.
        """
        logger.info("Completed optimization task")
        if self.energy_method is not None:
            self.gnrs_info["energy_list"].append(self.energy_method)
        super().finalize(self.task_name)
