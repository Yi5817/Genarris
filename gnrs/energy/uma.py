"""
This module computes the energy using the Universal Model for Atoms (UMA) model from fairchem.

https://github.com/facebookresearch/fairchem
https://fair-chem.github.io/
https://huggingface.co/facebook/UMA

Models are made accessible for commerical and non-commerical use under a permissive license
found in https://huggingface.co/facebook/UMA/blob/main/LICENSE.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Vahe Gharakhanyan"]
__email__ = "vaheg@meta.com"

from typing import TYPE_CHECKING

from gnrs.core.energy import EnergyCalculatorABC
from gnrs.gnrsutil.uma import load_calculator, predict_batch

if TYPE_CHECKING:
    from ase import Atoms


class UMAEnergy(EnergyCalculatorABC):
    """Computes the energy using UMA model.

    GPU device assignment is managed by the base class via ``GPUDeviceManager``.
    Feeder ranks skip model loading entirely; only GPU workers instantiate
    the FAIRChem calculator. With ``batch_size`` above 0 the single-point
    energies of that many structures come from one forward pass.
    """

    requires_gpu = True

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self._batch_size = self.tsk_set.get("batch_size") or 1
        # Unset: batches for single points, the fairchem default to relax
        settings = self.tsk_set.get("inference_settings") or (
            "default" if self.tsk_set.get("relax") else "multigpu"
        )
        if self._gpu_mgr is None or self._gpu_mgr.is_worker:
            self.calc = load_calculator(
                self.tsk_set.get("model_name", "uma-s-1p1"),
                self.tsk_set.get("task_name", "omc"),
                self.device,
                settings,
            )

    def _try_run_batch(self, items: list[tuple[str, Atoms]]) -> list[bool]:
        if self._batch_size == 1:
            return super()._try_run_batch(items)
        results = predict_batch(self.calc, items)
        for (_, xtal), result in zip(items, results, strict=True):
            if result is not None:
                xtal.info[self.energy_name] = result[0]
        return [result is not None for result in results]
