"""
This module provides k-means clustering.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import logging
from typing import TYPE_CHECKING

import numpy as np
from sklearn.cluster import MiniBatchKMeans

import gnrs.output as gout
import gnrs.parallel as gp
from gnrs.core.cluster import ClusterABC

if TYPE_CHECKING:
    from mpi4py import MPI

logger = logging.getLogger(__name__)


class KMEANSCluster(ClusterABC):
    """
    K-means clustering.
    """

    def __init__(self, comm: MPI.Comm, task_settings: dict) -> None:
        """
        Initialize the k-means clustering.

        Args:
            comm: MPI communicator
            task_settings: Task settings
        """
        super().__init__(comm, task_settings)
        self.cluster_name = "kmeans"
        self.feature_name = task_settings.pop("feature_name")
        self.save_info = task_settings.pop("save_info", False)

    @staticmethod
    def fit_bytes(n_samples: int, n_features: int, n_ranks: int, settings: dict) -> int:
        """
        Estimated memory of the fit on rank 0 in bytes: the gathered float64
        features as a list and as an array.

        Args:
            n_samples: Number of structures to fit on
            n_features: Length of the feature vector
            n_ranks: Number of MPI ranks (not used)
            settings: Task settings (not used)
        """
        return 16 * n_samples * n_features

    def initialize(self) -> None:
        """
        Initialize the k-means clustering.
        """
        self.features = np.array(
            [x.info[self.feature_name][0, :] for x in self.structs.values()]
        )
        self.kmeans = MiniBatchKMeans(**self.tsk_set, random_state=gp.base_seed)
        logger.info("Started kmeans clustering")
        gout.emit("Running kmeans clustering...")

    def fit(self) -> None:
        """
        Fit the k-means clustering.
        """
        # Gather and fit
        sample_features = [x.info[self.feature_name][0] for x in self.sample.values()]
        all_features = self.comm.gather(sample_features, root=0)
        if self.is_master:
            X = np.array([i for sublist in all_features for i in sublist])
            # One batch is the whole sample, for any number of ranks
            self.kmeans.set_params(batch_size=len(X)).fit(X)
            gout.emit(f"Computed minimum inertia = {self.kmeans.inertia_}.")
        self.kmeans = self.comm.bcast(self.kmeans, root=0)
        logger.info("Completed kmeans fitting")
        return

    def predict(self) -> int:
        """
        Label every structure with its cluster, e.g. "3". The structure
        nearest to each centroid is the cluster center, "3_center". Collective.

        Returns:
            Number of clusters
        """
        nearest = {}
        if self.structs:
            distances = self.kmeans.transform(self.features)
            labels = distances.argmin(axis=1)
            for name, label, distance in zip(
                self.structs,
                labels.tolist(),
                distances.min(axis=1).tolist(),
                strict=True,
            ):
                xtal = self.structs[name]
                xtal.info[self.cluster_name] = str(label)
                if self.save_info:
                    xtal.info[self.cluster_name + "_dist"] = distance
                entry = (distance, name)
                nearest[label] = min(nearest.get(label, entry), entry)
        centers = {}
        for part in self.comm.allgather(nearest):
            for label, entry in part.items():
                centers[label] = min(centers.get(label, entry), entry)
        for _, name in centers.values():
            if name in self.structs:
                self.structs[name].info[self.cluster_name] += "_center"
        logger.debug("Completed predicting clusters")
        return self.kmeans.n_clusters

    def finalize(self) -> None:
        """
        Finalize the k-means clustering.
        """
        logger.info("Completed kmeans clustering")
        gout.emit("Completed kmeans clustering.\n")
        gout.emit("")
