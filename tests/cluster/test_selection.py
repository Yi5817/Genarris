"""
Selection after clustering. A pool smaller than ``n_clusters`` is labelled as
one cluster by the task, so a later ``window`` selection still works.
Run with or without mpirun.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from mpi4py import MPI

import gnrs.parallel as gp
from gnrs.cluster.ap import APCluster
from gnrs.cluster.cluster_task import ClusterSelectionTask
from gnrs.cluster.kmeans import KMEANSCluster
from gnrs.selection.score import SCORESelection
from gnrs.selection.window import WINDOWSelection

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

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
    task.clstr, task.slct = APCluster, WINDOWSelection
    task_set = {
        "ap": {"feature_name": "acsf", "n_clusters": 100, "sample_fraction": 1.0},
        "window": {
            "cluster_key": "ap",
            "energy_key": "uma",
            "z": 1,
            "energy_window": 100.0,
        },
    }

    task.perform_task(task_set)

    kept = sorted(k for part in comm.allgather(task.structs) for k in part)
    assert kept == sorted(k for k, v in pool.items() if v.info["uma"] <= 1.0)
    assert all(x.info["ap"] == "0_center" for x in task.structs.values())


def test_structures_outside_the_sample_get_the_nearest_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gp.init_parallel(comm)
    monkeypatch.chdir(tmp_path)
    # Every rank holds ten structures near 0 ("a") and ten near 10 ("b");
    # the clustering sees half of the pool
    task = ClusterSelectionTask(comm, {}, {}, "kmeans", "window")
    task.structs = {
        f"{group}{gp.rank}_{i}": Atoms(
            "H", info={"acsf": np.array([[centre + 0.01 * i]]), "uma": 0.0}
        )
        for group, centre in (("a", 0.0), ("b", 10.0))
        for i in range(10)
    }
    task.calc_dir = comm.bcast(str(tmp_path), root=0)
    task.clstr, task.slct = KMEANSCluster, WINDOWSelection
    task_set = {
        "kmeans": {"feature_name": "acsf", "n_clusters": 2, "sample_fraction": 0.5},
        "window": {
            "cluster_key": "kmeans",
            "energy_key": "uma",
            "z": 1,
            "energy_window": 1.0,
        },
    }

    task.perform_task(task_set)

    clusters = {"a": set(), "b": set()}
    for part in comm.allgather(task.structs):
        for name, xtal in part.items():
            clusters[name[0]].add(xtal.info["kmeans"].removesuffix("_center"))
    assert sorted(clusters["a"] | clusters["b"]) == ["0", "1"]
    assert len(clusters["a"]) == len(clusters["b"]) == 1


def test_score_adds_the_energy_order_and_the_density_order() -> None:
    # name: (energy, cell volume). Energy order + density order gives
    # a 1 + 5, b 2 + 2, c 3 + 3, d 4 + 1, e 5 + 4, so b and d score best;
    # a has the lowest energy and is not kept
    pool = {"a": (0.0, 5.0), "b": (1.0, 2.0), "c": (2.0, 3.0), "d": (3.0, 1.0)}
    pool["e"] = (4.0, 4.0)
    structs = {}
    if comm.Get_rank() == 0:
        structs = {
            name: Atoms("H", cell=[volume, 1, 1], pbc=True, info={"uma": energy})
            for name, (energy, volume) in pool.items()
        }

    SCORESelection(comm, {"energy_key": "uma", "fraction": 0.4}).run(structs)

    assert sorted(k for part in comm.allgather(structs) for k in part) == ["b", "d"]
