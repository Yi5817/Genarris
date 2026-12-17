"""
Abstract base class for crystal structure descriptors.

This module provides the base class for implementing crystal structure descriptors.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import abc
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ase import Atoms
    from mpi4py import MPI


def pool_atoms(per_atom: np.ndarray, numbers: np.ndarray, method: str) -> np.ndarray:
    """
    Pool per-atom vectors into one vector per structure.

    Args:
        per_atom: Per-atom vectors, shape ``(n_atoms, n_features)``
        numbers: Atomic numbers, the weights of ``stats``
        method: ``mean``, ``sum``, ``max`` or ``stats`` (mean and standard
            deviation over the atoms, then the same two weighted by atomic
            number)

    Returns:
        One row, shape ``(1, n_features)``, or ``(1, 4 * n_features)`` for
        ``stats``.
    """
    if method == "mean":
        return per_atom.mean(axis=0, keepdims=True)
    if method == "sum":
        return per_atom.sum(axis=0, keepdims=True)
    if method == "max":
        return per_atom.max(axis=0, keepdims=True)
    if method == "stats":
        mean_w = np.average(per_atom, axis=0, weights=numbers)
        std_w = np.sqrt(np.average((per_atom - mean_w) ** 2, axis=0, weights=numbers))
        return np.concatenate(
            [per_atom.mean(axis=0), per_atom.std(axis=0), mean_w, std_w]
        ).reshape(1, -1)
    raise ValueError(f"vector_pooling = {method!r}: use stats, mean, sum or max")


class DescriptorABC(abc.ABC):
    """
    Abstract base class for crystal structure descriptors.

    This class defines the interface for computing descriptors for crystal structures.
    All descriptor implementations should inherit from this class and implement
    the abstract methods.
    """

    def __init__(self, comm: MPI.Comm, task_settings: dict) -> None:
        """Initialize the descriptor calculator.

        Args:
            comm: MPI communicator
            task_settings: Task settings
        """
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.is_master = self.rank == 0
        self.tsk_set = task_settings

    def run(self, xtal: Atoms) -> None:
        """
        Compute the descriptor of one structure.

        Args:
            xtal: Crystal structure
        """
        self.compute(xtal)

    @abc.abstractmethod
    def compute(self, xtal: Atoms) -> None:
        """
        Compute descriptor for a crystal structure.
        """
