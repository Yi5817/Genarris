"""
Utility functions for Genarris.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import time
from typing import TYPE_CHECKING

import numpy as np
from ase.io import read

import gnrs.output as gout
from gnrs.parallel.structs import DistributedStructs

if TYPE_CHECKING:
    from ase import Atoms

    from gnrs.core.task import TaskABC


def eV2kJ(e: float) -> float:
    """
    Convert energy from eV to kJ/mol.
    """
    from ase.units import eV, kJ, mol

    return e * eV / kJ * mol


def check_no_changes_in_covalent_matrix(
    initial_atoms: Atoms, final_atoms: Atoms
) -> bool:
    """
    Check that a relaxation neither broke nor formed covalent bonds.

    Args:
        initial_atoms: Crystal before the relaxation.
        final_atoms: Crystal after the relaxation.

    Returns:
        True if every atom has the same JmolNN neighbors in both crystals.
    """
    from pymatgen.analysis.local_env import JmolNN
    from pymatgen.io.ase import AseAtomsAdaptor

    if not initial_atoms.pbc.any():
        # for non-periodic
        initial_atoms, final_atoms = initial_atoms.copy(), final_atoms.copy()
        initial_atoms.center(vacuum=10.0)
        final_atoms.center(vacuum=10.0)

    # Detect reconstructions by comparing the covalent bonded network
    # before and after relaxation. If any bonds are broken or formed,
    # it's probably a reconstruction of some sort or related to bad inputs
    # like overlapping atoms

    # Grab all the NN info for the first structure, then fill in the
    # adjacency matrix
    initial_structure = AseAtomsAdaptor.get_structure(initial_atoms)
    final_structure = AseAtomsAdaptor.get_structure(final_atoms)

    initial_nn_info = JmolNN().get_all_nn_info(initial_structure)
    initial_nn_matrix = np.zeros((len(initial_nn_info), len(initial_nn_info)))
    for i in range(len(initial_nn_info)):
        for j in range(len(initial_nn_info[i])):
            initial_nn_matrix[i, initial_nn_info[i][j]["site_index"]] = 1

    # Grab all the NN info for the final output structure, then fill in the
    # adjacency matrix
    final_nn_info = JmolNN().get_all_nn_info(final_structure)
    final_nn_matrix = np.zeros((len(final_nn_info), len(final_nn_info)))
    for i in range(len(final_nn_info)):
        for j in range(len(final_nn_info[i])):
            final_nn_matrix[i, final_nn_info[i][j]["site_index"]] = 1

    # Check that both matrices are the same
    return (initial_nn_matrix == final_nn_matrix).all()


def check_if_exp_found(config: dict, task: TaskABC) -> None:
    """
    Check if the experimental structure is in the pool a task left.
    Collective; skipped for a pool of ASUs.

    Args:
        config: Configuration dictionary
        task: The task that just completed; its structures are the pool
    """
    if "experimental_structure" not in config or not task.pool_is_periodic():
        return
    exp_set = config["experimental_structure"]
    method = exp_set.get("method", "pymatgen")
    if method == "ccdc":
        from ccdc.io import CrystalReader

        exp = CrystalReader(exp_set["path"])[0]
    else:
        exp = read(exp_set["path"], parallel=False)
    gout.emit("Searching for Experimental structure within the pool...")
    start = time.time()
    match_list = DistributedStructs(task.structs).find_matches(
        exp, settings=exp_set.get("settings", None), method=method
    )
    found = "Found" if match_list else "Did not find"
    gout.emit(
        f"{found} the experimental structure in the pool ({time.time() - start:.1f} s)."
    )
    if match_list:
        gout.emit(f"Matching structure IDs: {', '.join(sorted(match_list))}")
