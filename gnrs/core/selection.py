"""
Abstract base class for crystal structure selection.

This module provides the base class for implementing crystal structure selection.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import abc
from collections import defaultdict
from itertools import chain
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from ase.atoms import Atoms
    from mpi4py import MPI


class SelectionABC(abc.ABC):
    """
    Abstract base class for crystal structure selection algorithms.

    This class defines the interface for selecting crystal structures from a pool.
    All selection implementations should inherit from this class and implement
    the abstract methods.
    """

    def __init__(self, comm: MPI.Comm, settings: dict) -> None:
        """Initialize the selection algorithm.

        Args:
            comm: MPI communicator for parallel computation
            settings: Selection settings
        """
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.is_master = self.rank == 0
        self.settings = settings

    def run(self, struct_dict: dict) -> None:
        """
        Run the selection workflow.

        1. Initialize
        2. Perform selection
        3. Finalize

        Args:
            struct_dict: Crystal structures
        """
        self.initialize()
        self.select(struct_dict)
        self.finalize()

    def keep_per_cluster(
        self,
        struct_dict: dict,
        cluster_key: str | None,
        key: Callable[[Atoms], Any],
        pick: Callable[[list[tuple[str, Any]]], list[str]],
    ) -> None:
        """
        Keep in every cluster the structures that ``pick`` returns and remove
        the rest. Collective.

        Args:
            struct_dict: Structures of this rank, updated in place.
            cluster_key: Key in ``info`` with the cluster label; ``None``
                makes the whole pool one cluster.
            key: Value of one structure that ``pick`` selects by.
            pick: Names to keep, given the ``(name, value)`` pairs of one
                cluster sorted by name.
        """
        local = []
        for name, xtal in struct_dict.items():
            cluster = ""
            if cluster_key is not None:
                # AP marks the exemplar of cluster 3 as "3_center"
                cluster = str(xtal.info[cluster_key]).removesuffix("_center")
            local.append((cluster, name, key(xtal)))
        gathered = self.comm.gather(local, root=0)
        keep = None
        if self.is_master:
            clusters = defaultdict(list)
            for cluster, name, val in sorted(chain.from_iterable(gathered)):
                clusters[cluster].append((name, val))
            keep = {name for entries in clusters.values() for name in pick(entries)}
        keep = self.comm.bcast(keep, root=0)
        for name in list(struct_dict):
            if name not in keep:
                del struct_dict[name]

    @abc.abstractmethod
    def initialize(self) -> None:
        """
        Initialize for selection.
        """

    @abc.abstractmethod
    def select(self, struct_dict: dict) -> None:
        """
        Perform selection on the provided structures.

        Args:
            struct_dict: Crystal structures
        """

    @abc.abstractmethod
    def finalize(self) -> None:
        """
        Finalize the selection.
        """
