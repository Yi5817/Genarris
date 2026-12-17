"""
``BatchRunner`` hands the structures to ``_try_run_batch`` in batches of
``_batch_size``, on the owning rank or through a GPU worker rank. Runs with
or without mpirun.
"""

from __future__ import annotations

import pytest
from ase import Atoms
from mpi4py import MPI

from gnrs.core.energy import EnergyCalculatorABC

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()


class _Energy(EnergyCalculatorABC):
    def __init__(self) -> None:
        super().__init__(COMM, {}, "maceoff")
        self._batch_size = 2
        self.sizes: list[int] = []

    def _try_run_batch(self, items: list[tuple[str, Atoms]]) -> list[bool]:
        self.sizes.append(len(items))
        return super()._try_run_batch(items)

    def compute(self, xtal: Atoms) -> None:
        if xtal.info.get("bad"):
            raise RuntimeError("calculator crashed")
        xtal.info[self.energy_name] = xtal.info["value"]


class _OneWorker:
    """
    Stands in for ``GPUDeviceManager``: rank 0 computes for every rank.
    """

    is_worker = RANK == 0

    def assigned_worker(self) -> int:
        return 0

    def assigned_feeders(self) -> list[int]:
        return list(range(1, COMM.Get_size())) if RANK == 0 else []


@pytest.mark.parametrize("worker_feeder", [False, True])
def test_batches_reach_the_calculator_and_results_reach_the_owner(
    worker_feeder: bool,
) -> None:
    pool = {
        f"r{RANK}_s{i}": Atoms("H", cell=[3.0] * 3, pbc=True, info={"value": i - 10.0})
        for i in range(6)
    }
    pool[f"r{RANK}_s3"].info["bad"] = True
    calc = _Energy()
    if worker_feeder:
        calc._gpu_mgr = _OneWorker()
        calc._use_worker_feeder = True
    reported = []

    calc.run_batch(pool, lambda name, xtal: reported.append(name), {f"r{RANK}_s0"})

    kept = [f"r{RANK}_s{i}" for i in (1, 2, 4, 5)]
    assert list(pool) == [f"r{RANK}_s0", *kept]
    assert reported == kept
    assert "maceoff" not in pool[f"r{RANK}_s0"].info
    assert all(pool[name].info["maceoff"] == pool[name].info["value"] for name in kept)
    if worker_feeder and RANK > 0:
        assert calc.sizes == []
    else:
        # 5 structures to do per rank: batches of 2, 2 and 1
        assert sorted(set(calc.sizes)) == [1, 2]
