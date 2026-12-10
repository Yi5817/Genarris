"""
This module provides a wrapper around the LBFGS implementation from ASE.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

from ase.optimize import LBFGS

from gnrs.optimize.bfgs import BFGSOptimizer


class LBFGSOptimizer(BFGSOptimizer):
    """
    Limited-memory BFGS optimization using ASE's LBFGS implementation.
    """

    ase_optimizer = LBFGS
