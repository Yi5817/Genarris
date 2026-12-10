"""
Abstract base class for geometry optimization.

This module provides the base class for implementing geometry optimization.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import abc
import logging
import math
from typing import TYPE_CHECKING

import numpy as np

from gnrs.core.batch import BatchRunner
from gnrs.gnrsutil.core import check_no_changes_in_covalent_matrix

if TYPE_CHECKING:
    from ase.atoms import Atoms
    from mpi4py import MPI

    from gnrs.core.gpu import GPUDeviceManager

logger = logging.getLogger(__name__)


class GeometryOptimizerABC(BatchRunner, abc.ABC):
    """
    Abstract class for Geometry optimization methods. ``run_batch`` and its
    three execution modes come from ``BatchRunner``.

    All optimizers should inherit this class.
    """

    _batch_task = "optimization"

    def __init__(
        self,
        comm: MPI.Comm,
        task_set: dict,
        opt_name: str = "relax",
        energy_method: str | None = None,
        energy_calc: any | None = None,
        gpu_mgr: GPUDeviceManager | None = None,
        dft_serial_mode: bool = False,
    ) -> None:
        """
        Initialize the geometry optimizer.

        Args:
            comm: MPI communicator for parallel computation
            task_set: Optimization settings
            opt_name: Optimizer
            energy_method: Energy calculation method
            energy_calc: Returns the ASE calculator of a structure
            gpu_mgr: GPU device manager
            dft_serial_mode: If True, only rank 0 runs optimizations and
            results are broadcast to all ranks.
        """
        self.opt_name = opt_name
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.is_master = self.rank == 0
        self.tsk_set = task_set
        self.skip_bond_check = task_set.pop("skip_bond_check", False)
        self.energy_method = energy_method
        self.energy_calc = energy_calc
        self.converged = False
        self._gpu_mgr = gpu_mgr
        self._use_worker_feeder = gpu_mgr is not None and gpu_mgr.num_feeders > 0
        self._dft_serial_mode = dft_serial_mode

    def run(self, xtal: Atoms) -> None:
        """
        Run the optimization workflow.

        1. Initialize
        2. Perform optimization
        3. Update structure information
        4. Finalize

        Args:
            xtal: ASE Atoms object representing the crystal structure
        """

        self.initialize()
        initial = xtal.copy()
        self.optimize(xtal)
        self.update(xtal)
        if not self.skip_bond_check:
            xtal.info[f"{self.opt_name}_bonds_intact"] = (
                check_no_changes_in_covalent_matrix(initial, xtal)
            )
        self.finalize(xtal)

    def _try_run(self, name: str, xtal: Atoms) -> bool:
        """
        Optimize one structure; a raised exception or a non-finite energy is
        a failure, logged with the structure name.

        Args:
            name: Structure ID
            xtal: Crystal structure

        Returns:
            True if the optimization completed.
        """
        try:
            self.run(xtal)
            energy = xtal.info.get(f"{self.opt_name}_{self.energy_method}", 0.0)
            if not math.isfinite(energy):
                raise ValueError(f"energy is {energy}")
        except Exception as exc:
            logger.warning("Optimization failed for %s: %s", name, exc)
            return False
        return True

    def _result(self, xtal: Atoms) -> tuple[dict, np.ndarray, np.ndarray]:
        """
        Info, positions and cell: what a rank needs back for a structure
        another rank optimized.
        """
        return xtal.info.copy(), np.array(xtal.positions), np.array(xtal.cell)

    def _apply(self, xtal: Atoms, result: tuple[dict, np.ndarray, np.ndarray]) -> None:
        """
        Store the geometry and info another rank optimized.
        """
        info, positions, cell = result
        xtal.info.update(info)
        xtal.positions = positions
        xtal.cell = cell

    def initialize(self) -> None:
        """
        Initialize for optimization.
        """

    @abc.abstractmethod
    def optimize(self, xtal: Atoms) -> None:
        """
        Perform optimization.

        Args:
            xtal: ASE Atoms object
        """

    @abc.abstractmethod
    def update(self, xtal: Atoms) -> None:
        """
        Update the geometry and add energy information.

        Args:
            xtal: ASE Atoms object
        """

    def finalize(self, xtal: Atoms) -> None:
        """
        Finalize the optimization and clean up.

        Args:
            xtal: ASE Atoms object
        """
        xtal.calc = None
