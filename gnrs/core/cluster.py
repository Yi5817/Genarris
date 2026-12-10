"""
Abstract base class for clustering methods.

This module provides the base class for implementing clustering methods.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import abc
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mpi4py import MPI


class ClusterABC(abc.ABC):
    """
    Abstract base class for clustering methods.

    This class defines the interface for implementing crystal structure clustering algorithms.
    All clustering implementations should inherit from this class and implement
    the abstract methods.
    """

    def __init__(self, comm: MPI.Comm, task_settings: dict) -> None:
        """
        Initialize the clustering method.

        Args:
            comm: MPI communicator
            task_settings: Task settings
        """
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.is_master = self.rank == 0
        self.tsk_set = task_settings

    # fit_bytes grows with n_samples to this power
    fit_power = 1

    @staticmethod
    def fit_bytes(n_samples: int, n_features: int, n_ranks: int, settings: dict) -> int:
        """
        Estimated memory of the fit on one node in bytes; 0 if it is small.

        Args:
            n_samples: Number of structures to fit on
            n_features: Length of the feature vector
            n_ranks: Number of MPI ranks
            settings: Task settings
        """
        return 0

    def run(self, struct_dict: dict, sample: dict | None = None) -> int:
        """
        Run the clustering workflow.

        1. Initialize
        2. Fit the clustering model on the sample
        3. Predict the cluster of every structure
        4. Finalize

        Args:
            struct_dict: Crystal structures
            sample: Structures of this rank to fit on; default is all of them

        Returns:
            Number of clusters found
        """
        self.structs = struct_dict
        self.sample = struct_dict if sample is None else sample
        self.initialize()
        self.fit()
        self.final_n_clusters = self.predict()
        self.finalize()
        return self.final_n_clusters

    @abc.abstractmethod
    def initialize(self) -> None:
        """
        Initialize for clustering.
        """

    @abc.abstractmethod
    def fit(self) -> None:
        """
        Fit the clustering model to the data.
        """

    @abc.abstractmethod
    def predict(self) -> int:
        """
        Predict clusters for the data.

        Returns:
            Number of clusters
        """

    @abc.abstractmethod
    def finalize(self) -> None:
        """
        Finalize the clustering process.
        """
