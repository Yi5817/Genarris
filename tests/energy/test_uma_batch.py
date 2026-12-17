"""
Batched UMA energies: a failing batch is halved until the failing structure
is alone, and the batched energies equal the one-by-one energies. The second
test needs a GPU and fairchem. Runs with or without mpirun.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read
from mpi4py import MPI

import gnrs.gnrsutil.uma as uma

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
ACSALA00 = Path(__file__).parents[1] / "data" / "ACSALA00"


def test_failing_batch_is_halved_down_to_the_bad_structure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forward(calc: None, xtals: list[Atoms], embeddings: bool) -> list:
        if len(xtals) > 2:
            raise RuntimeError("CUDA out of memory")
        if any(xtal.info.get("bad") for xtal in xtals):
            raise ValueError("rejected")
        return [(xtal.info["value"], None) for xtal in xtals]

    monkeypatch.setattr(uma, "_forward", forward)
    items = [(f"s{i}", Atoms("H", info={"value": float(i)})) for i in range(7)]
    items[4][1].info["bad"] = True

    results = uma.predict_batch(None, items)

    assert results == [(float(i), None) if i != 4 else None for i in range(7)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="uma needs a GPU")
def test_batched_energies_equal_single_energies_and_bad_input_is_dropped() -> None:
    pytest.importorskip("fairchem.core")
    from gnrs.energy.uma import UMAEnergy

    calc = UMAEnergy(COMM, {"batch_size": 4}, "uma")
    xtal = read(ACSALA00 / "ACSALA00.cif", parallel=False)
    pool = {}
    for i in range(6):
        pool[f"r{RANK}_s{i}"] = strained = xtal.copy()
        strained.set_cell(xtal.cell * (1 + 0.03 * (i + RANK)), scale_atoms=True)
    # Another atom count in the same batch
    pool[f"r{RANK}_super"] = xtal * (2, 1, 1)
    single = {name: strained.copy() for name, strained in pool.items()}
    pool[f"r{RANK}_nan"] = bad = xtal.copy()
    bad.positions[0, 0] = np.nan
    reported = []

    calc.run_batch(pool, lambda name, xtal: reported.append(name))
    calc._batch_size = 1
    calc.run_batch(single)

    assert list(pool) == list(single) == reported
    per_atom = {name: x.info["uma"] / len(x) for name, x in pool.items()}
    for name, energy in per_atom.items():
        ref = single[name]
        assert abs(energy - ref.info["uma"] / len(ref)) < 5e-4
    # The strain steps are far above the tolerance: energies are not mixed up
    assert abs(per_atom[f"r{RANK}_s0"] - per_atom[f"r{RANK}_s1"]) > 5e-3
