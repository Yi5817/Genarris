"""
Selection after clustering. A pool smaller than ``n_clusters`` is labelled as
one cluster by the task, so a later ``window`` selection still works.
Run with or without mpirun.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from ase import Atoms
from mpi4py import MPI

import gnrs.parallel as gp
from gnrs.cluster.cluster_task import ClusterSelectionTask
from gnrs.selection.window import WINDOWSelection

comm = MPI.COMM_WORLD


def test_window_selects_from_a_pool_below_n_clusters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gp.init_parallel(comm)
    monkeypatch.chdir(tmp_path)
    # Rank r holds energies r, r + 2, ... in eV; a 100 kJ/mol window above
    # the minimum of the whole pool (0 eV) keeps the structures up to 1 eV
    task = ClusterSelectionTask(comm, {}, {}, "ap", "window")
    task.structs = {
        f"r{gp.rank}s{i}": Atoms("H", info={"uma": float(gp.rank + 2 * i)})
        for i in range(2)
    }
    pool = {k: v for part in comm.allgather(task.structs) for k, v in part.items()}
    task.calc_dir = comm.bcast(str(tmp_path), root=0)
    task.slct = WINDOWSelection
    task_set = {
        "ap": {"n_clusters": 100},
        "window": {
            "cluster_name": "ap",
            "filter": "uma",
            "z": 1,
            "energy_window": 100.0,
        },
    }

    task.perform_task(task_set)

    kept = sorted(k for part in comm.allgather(task.structs) for k in part)
    assert kept == sorted(k for k, v in pool.items() if v.info["uma"] <= 1.0)
    assert all(x.info["ap"] == "0_center" for x in task.structs.values())
