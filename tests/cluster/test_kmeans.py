"""
K-means labels. The selection tasks read them as text and need one center
in every cluster. Run with or without mpirun.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from mpi4py import MPI

import gnrs.parallel as gp
from gnrs.cluster.kmeans import KMEANSCluster

comm = MPI.COMM_WORLD


def test_kmeans_labels_every_structure_and_marks_one_center_per_cluster() -> None:
    gp.init_parallel(comm)
    # Every rank holds one structure near 0 and one near 10
    structs = {
        f"r{gp.rank}s{i}": Atoms(
            "H", info={"acsf": np.array([[10.0 * i + 0.1 * gp.rank]], dtype=float)}
        )
        for i in range(2)
    }

    n_clusters = KMEANSCluster(comm, {"feature_name": "acsf", "n_clusters": 2}).run(
        structs
    )

    labels = {
        k: x.info["kmeans"] for part in comm.allgather(structs) for k, x in part.items()
    }
    assert n_clusters == 2
    assert sorted(v for v in labels.values() if v.endswith("_center")) == [
        "0_center",
        "1_center",
    ]
    for i in range(2):
        group = {
            v.removesuffix("_center") for k, v in labels.items() if k[-1] == str(i)
        }
        assert len(group) == 1
