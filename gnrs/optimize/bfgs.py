"""
This module provides a wrapper around the BFGS implementation from ASE.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import logging
from typing import TYPE_CHECKING

from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

from gnrs.core.optimizer import GeometryOptimizerABC

if TYPE_CHECKING:
    from ase.atoms import Atoms

logger = logging.getLogger(__name__)


class BFGSOptimizer(GeometryOptimizerABC):
    """
    BFGS optimization using ASE's BFGS implementation. ``LBFGSOptimizer``
    subclasses it and changes only ``ase_optimizer``.

    Attributes:
        fmax: Maximum force tolerance for convergence criterion
        steps: Maximum number of optimization steps to perform
        fix_sym: Whether to fix the symmetry of the structure
        cell_opt: Whether to optimize the cell parameters as well
        opt_name: Name of the optimizer for storing in the crystal info
        converged: Whether the optimization successfully converged
    """

    ase_optimizer = BFGS

    def __init__(self, *args):
        super().__init__(*args)
        self.fmax = self.tsk_set.pop("fmax")
        self.steps = self.tsk_set.pop("steps")
        self.fix_sym = self.tsk_set.pop("fix_sym")
        self.cell_opt = self.tsk_set.pop("cell_opt")

    def optimize(self, xtal: Atoms) -> None:
        """
        Performs geometry optimization with ``ase_optimizer``.

        Args:
            xtal: ASE Atoms object
        """
        # Assign the calculator to the structure
        xtal.calc = self.energy_calc(xtal)
        if self.fix_sym and xtal.pbc.all():
            xtal.set_constraint(FixSymmetry(xtal))
        target = xtal
        if self.cell_opt and xtal.pbc.all():
            target = FrechetCellFilter(xtal)
        # ASE opens the log file again at every step; write it only for debug
        debug = logger.isEnabledFor(logging.DEBUG)
        logfile = f"{self.opt_name}.log" if debug else None
        dyn = self.ase_optimizer(target, master=True, logfile=logfile, **self.tsk_set)

        self.converged = dyn.run(fmax=self.fmax, steps=self.steps)
        # Remove the constraints
        if self.fix_sym:
            del xtal.constraints

    def update(self, xtal: Atoms) -> None:
        """
        Update the optimizer with the new structure.
        """
        super().update(xtal)
        xtal.info[f"{self.opt_name}_{self.energy_method}"] = xtal.get_potential_energy()
        xtal.info[self.opt_name] = "converged" if self.converged else "unconverged"
