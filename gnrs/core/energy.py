"""
Abstract base class for energy calculators.

This module provides the base class for implementing energy calculators.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import logging
import math
from typing import TYPE_CHECKING, Any

from gnrs.core.batch import BatchRunner
from gnrs.core.gpu import GPUDeviceManager

if TYPE_CHECKING:
    from ase import Atoms
    from mpi4py import MPI

logger = logging.getLogger(__name__)

_VALID_DFT_MODES = {"serial", "parallel"}


class EnergyCalculatorABC(BatchRunner):
    """
    Base class for energy calculators. A subclass builds ``self.calc`` (an ASE
    calculator); it overrides ``compute`` only if it needs more than that.
    ``run_batch`` and its three execution modes come from ``BatchRunner``.

    All energy calculators should inherit this class.
    """

    requires_gpu: bool = False

    def __init__(self, comm: MPI.Comm, task_settings: dict, energy_name: str) -> None:
        """
        Initialize the energy calculations.

        Args:
            comm: MPI communicator
            task_settings: Task settings
            energy_name: Energy name
        """
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.is_master = self.rank == 0
        self.tsk_set = task_settings
        self.energy_name = energy_name
        self.calc = None
        self._batch_task = f"the {energy_name} energy calculation"

        dft_mode = task_settings.get("dft_mode", "parallel")
        if dft_mode not in _VALID_DFT_MODES:
            raise ValueError(
                f"Invalid dft_mode={dft_mode!r}. Must be one of {_VALID_DFT_MODES}."
            )
        self._dft_serial_mode = dft_mode == "serial"

        self._gpu_mgr = None
        self._use_worker_feeder = False

        if self.requires_gpu:
            max_workers = task_settings.get("max_workers_per_gpu", 1)
            self._gpu_mgr = GPUDeviceManager(
                comm,
                max_workers_per_gpu=max_workers,
            )
            self._use_worker_feeder = self._gpu_mgr.num_feeders > 0

    @property
    def device(self) -> str:
        """
        Torch device string for this rank.
        """
        if self._gpu_mgr is not None:
            return self._gpu_mgr.device
        return "cpu"

    def run(self, xtal: Atoms) -> None:
        """
        Run the energy calculation on a single structure.

        Args:
            xtal: Crystal structure
        """
        self.compute(xtal)

    def _try_run(self, name: str, xtal: Atoms) -> bool:
        """
        Run one structure; a raised exception or a non-finite energy is a
        failure, logged with the structure name.

        Args:
            name: Structure ID
            xtal: Crystal structure

        Returns:
            True if the energy was computed.
        """
        try:
            # DFT calculators run every structure in a folder with this name
            self.name = name
            self.run(xtal)
            energy = xtal.info[self.energy_name]
            if not math.isfinite(energy):
                raise ValueError(f"energy is {energy}")
        except Exception as exc:
            logger.warning("Energy calculation failed for %s: %s", name, exc)
            return False
        return True

    def _result(self, xtal: Atoms) -> float:
        """
        The energy: all a rank needs back for a structure another rank computed.
        """
        return xtal.info[self.energy_name]

    def _apply(self, xtal: Atoms, result: float) -> None:
        """
        Store the energy another rank computed.
        """
        xtal.info[self.energy_name] = result

    def get_calculator(self, xtal: Atoms) -> Any:
        """
        Returns the calculator an ASE optimizer attaches to a structure.

        Args:
            xtal: Structure that is optimized
        """
        return self.calc

    def compute(self, xtal: Atoms) -> None:
        """
        Compute the energy with ``self.calc`` and store it in ``xtal.info``.

        Args:
            xtal: Crystal structure
        """
        xtal.calc = self.calc
        xtal.info[self.energy_name] = xtal.get_potential_energy()
