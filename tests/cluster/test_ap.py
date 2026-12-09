"""
Affinity propagation bookkeeping. Structure IDs are 16-character hashes and
must survive the ID cache file unchanged. Run with or without mpirun.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from mpi4py import MPI

from gnrs.cluster.ap import IDS_DTYPE, APCluster

comm = MPI.COMM_WORLD


def test_sixteen_character_ids_survive_the_cache(tmp_path: Path) -> None:
    ids = ["0123456789abcdef", "fedcba9876543210"]
    n_samples, n_features = len(ids), 3
    tmp_path = Path(comm.bcast(str(tmp_path), root=0))
    settings = {
        "feature_name": "acsf",
        "ids_file": str(tmp_path / "ids.dat"),
        "feature_file": str(tmp_path / "acsf.dat"),
        "simmat_file": str(tmp_path / "sim.dat"),
    }
    ap = APCluster(comm, settings)
    ids_array = np.array(ids, dtype=IDS_DTYPE)
    assert list(ids_array) == ids

    if comm.Get_rank() == 0:
        np.memmap(ap.feature_file, np.float32, "w+", shape=(n_samples, n_features))
        np.memmap(ap.simmat_file, np.float32, "w+", shape=(n_samples, n_samples))
        cache = np.memmap(ap.ids_file, IDS_DTYPE, "w+", shape=ids_array.shape)
        cache[:] = ids_array
        cache.flush()
        features = np.zeros((n_samples, n_features), dtype=np.float32)
        assert ap._cache_is_valid(ids_array, features)
        # Same structures, other descriptor values: the cache is stale
        assert not ap._cache_is_valid(ids_array, features + 1)
        assert list(np.memmap(ap.ids_file, IDS_DTYPE, "r", shape=(2,))) == ids
    comm.Barrier()
