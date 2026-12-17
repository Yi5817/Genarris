"""
This module provides the UMA embedding descriptor: the L = 0 embeddings of
the Universal Model for Atoms (UMA) backbone from fairchem, pooled over atoms.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gnrs.core.batch import BatchRunner
from gnrs.core.descriptor import DescriptorABC, pool_atoms
from gnrs.core.gpu import GPUDeviceManager
from gnrs.gnrsutil.uma import load_calculator, predict_batch

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms
    from mpi4py import MPI


class UMA_EMBDescriptor(DescriptorABC, BatchRunner):
    """
    Computes UMA embedding descriptors in batches on the GPU ranks; the
    other ranks send them their structures (``BatchRunner``).
    """

    def __init__(self, comm: MPI.Comm, task_settings: dict) -> None:
        """
        Initialize the UMA embedding descriptor calculator.

        Args:
            comm: MPI communicator
            task_settings: Task settings
        """
        super().__init__(comm, task_settings)
        self._batch_task = "the UMA embedding descriptor evaluation"
        self._dft_serial_mode = False
        self._gpu_mgr = GPUDeviceManager(comm, self.tsk_set["max_workers_per_gpu"])
        self._use_worker_feeder = self._gpu_mgr.num_feeders > 0
        self._batch_size = self.tsk_set["batch_size"]
        self.vector_pooling = self.tsk_set["vector_pooling"]
        if self._gpu_mgr.is_worker:
            self.calc = load_calculator(
                self.tsk_set["model_name"],
                self.tsk_set["task_name"],
                self._gpu_mgr.device,
                self.tsk_set.get("inference_settings") or "multigpu",
            )

    def _try_run_batch(self, items: list[tuple[str, Atoms]]) -> list[bool]:
        results = predict_batch(self.calc, items, embeddings=True)
        for (_, xtal), result in zip(items, results, strict=True):
            if result is not None:
                xtal.info["uma_emb"] = pool_atoms(
                    result[1], xtal.numbers, self.vector_pooling
                )
        return [result is not None for result in results]

    def _result(self, xtal: Atoms) -> np.ndarray:
        return xtal.info["uma_emb"]

    def _apply(self, xtal: Atoms, result: np.ndarray) -> None:
        xtal.info["uma_emb"] = result

    def compute(self, xtal: Atoms) -> None:
        """
        Compute the descriptor of one structure.

        Args:
            xtal: Crystal structure
        """
        self._try_run_batch([("", xtal)])
