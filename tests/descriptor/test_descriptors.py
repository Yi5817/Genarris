"""
Pooling of per-atom vectors and the descriptors that use it. The UMA
embedding test needs a GPU and fairchem. Runs with or without mpirun.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read
from mpi4py import MPI

from gnrs.core.descriptor import pool_atoms
from gnrs.descriptor.acsf import ACSFDescriptor
from gnrs.descriptor.descriptor_task import standardize

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
ACSALA00 = Path(__file__).parents[1] / "data" / "ACSALA00"


def test_stats_joins_plain_and_weighted_mean_and_std() -> None:
    per_atom = np.array([[1.0, 0.0], [3.0, 4.0]], dtype=np.float64)

    pooled = pool_atoms(per_atom, np.array([1, 3]), "stats")

    # Weighted: mean (1 + 3 * 3) / 4 = 2.5 and (3 * 4) / 4 = 3; variance
    # (1.5**2 + 3 * 0.5**2) / 4 = 0.75 and (3**2 + 3 * 1**2) / 4 = 3
    expected = [2.0, 2.0, 1.0, 2.0, 2.5, 3.0, np.sqrt(0.75), np.sqrt(3.0)]
    assert pooled.shape == (1, 8)
    assert np.allclose(pooled[0], expected)
    equal = pool_atoms(per_atom, np.array([6, 6]), "stats")[0]
    assert np.allclose(equal[:4], equal[4:])


def test_mean_sum_max_and_unknown_method() -> None:
    per_atom = np.array([[1.0, 0.0], [3.0, 4.0]], dtype=np.float64)
    numbers = np.array([1, 8])
    assert pool_atoms(per_atom, numbers, "mean").tolist() == [[2.0, 2.0]]
    assert pool_atoms(per_atom, numbers, "sum").tolist() == [[4.0, 4.0]]
    assert pool_atoms(per_atom, numbers, "max").tolist() == [[3.0, 4.0]]
    with pytest.raises(ValueError, match="vector_pooling = 'median'"):
        pool_atoms(per_atom, numbers, "median")


@pytest.mark.parametrize("pooling", ["stats", "mean", None])
def test_acsf_vector_shape(pooling: str | None) -> None:
    mol_path = ACSALA00 / "ACSALA00_mol.in"
    settings = {
        "molecule_path": [mol_path],
        "r_cut": 6.0,
        "g2_params": [[1, 1], [1, 2]],
        "vector_pooling": pooling,
    }
    desc = ACSFDescriptor(COMM, settings)
    xtal = read(ACSALA00 / "ACSALA00_gen.in", format="aims", parallel=False)

    desc.run(xtal)

    n_features = desc.acsf.get_number_of_features()
    n_atoms = len(read(mol_path, parallel=False))
    width = {"stats": 4 * n_features, "mean": n_features, None: n_atoms * n_features}
    assert xtal.info["acsf"].shape == (1, width[pooling])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="uma_emb needs a GPU")
def test_uma_emb_is_one_pooled_vector_independent_of_the_batch() -> None:
    pytest.importorskip("fairchem.core")
    from gnrs.descriptor.uma_emb import UMA_EMBDescriptor

    settings = {
        "model_name": "uma-s-1p1",
        "task_name": "omc",
        "batch_size": 4,
        "max_workers_per_gpu": 1,
        "vector_pooling": "stats",
    }
    desc = UMA_EMBDescriptor(COMM, settings)
    xtal = read(ACSALA00 / "ACSALA00.cif", parallel=False)
    pool = {}
    for i in range(6):
        pool[f"r{RANK}_s{i}"] = strained = xtal.copy()
        strained.set_cell(xtal.cell * (1 + 0.03 * (i + RANK)), scale_atoms=True)
    single = {name: strained.copy() for name, strained in pool.items()}

    desc.run_batch(pool)
    desc._batch_size = 1
    desc.run_batch(single)

    for name, strained in pool.items():
        emb = strained.info["uma_emb"]
        assert emb.shape == (1, 512)
        assert emb.dtype == np.float64
        assert np.isfinite(emb).all()
        assert np.abs(emb - single[name].info["uma_emb"]).max() < 1e-3
    first, second = list(pool.values())[:2]
    assert np.abs(first.info["uma_emb"] - second.info["uma_emb"]).max() > 1e-2

    desc.vector_pooling = "mean"
    desc.run_batch(single)
    assert all(x.info["uma_emb"].shape == (1, 128) for x in single.values())


def test_standardize_scales_columns_over_all_ranks() -> None:
    rng = np.random.default_rng(RANK)
    # Columns: wide, narrow with a large offset, constant
    rows = rng.normal(size=(5, 3)) * [100.0, 1e-3, 0.0] + [0.0, 50.0, 7.0]
    structs = {f"r{RANK}_{i}": Atoms(info={"d": r[None]}) for i, r in enumerate(rows)}

    standardize(COMM, structs, "d")

    local = np.array([xtal.info["d"][0] for xtal in structs.values()])
    pool = np.vstack(COMM.allgather(local))
    assert local.shape == (5, 3)
    assert np.allclose(pool.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(pool.std(axis=0), [1.0, 1.0, 0.0])
