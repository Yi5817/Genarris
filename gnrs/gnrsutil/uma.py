"""
Batched inference with the Universal Model for Atoms (UMA) from fairchem,
shared by the ``uma`` energy calculator and the ``uma_emb`` descriptor.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from ase import Atoms
    from fairchem.core import FAIRChemCalculator

logger = logging.getLogger(__name__)


def load_calculator(
    model_name: str, task_name: str, device: str, inference_settings: str | dict
) -> FAIRChemCalculator:
    """
    Load a pretrained UMA model as an ASE calculator.

    Args:
        model_name: Checkpoint name, e.g. ``uma-s-1p1``
        task_name: UMA task, e.g. ``omc``
        device: ``cuda`` or ``cpu``
        inference_settings: Name of a fairchem preset, e.g. ``multigpu``
            (TF32, merged MOLE experts, compiled), or the fields of a
            fairchem ``InferenceSettings``, e.g. ``{"tf32": True}``
    """
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

    if isinstance(inference_settings, dict):
        inference_settings = InferenceSettings(**inference_settings)
    return FAIRChemCalculator(
        pretrained_mlip.get_predict_unit(
            model_name, device=device, inference_settings=inference_settings
        ),
        task_name=task_name,
    )


def _forward(
    calc: FAIRChemCalculator, xtals: list[Atoms], embeddings: bool
) -> list[tuple[float, np.ndarray | None] | None]:
    """
    One forward pass over the structures; see ``predict_batch``.
    """
    from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch
    from fairchem.core.modules.normalization.normalizer import Normalizer
    from fairchem.core.units.mlip_unit.mlip_unit import Task

    unit = calc.predictor
    # A non-finite coordinate corrupts the other structures of the batch
    good = [
        i
        for i, xtal in enumerate(xtals)
        if np.isfinite(xtal.positions).all() and np.isfinite(xtal.cell.array).all()
    ]
    results: list[tuple[float, np.ndarray | None] | None] = [None] * len(xtals)
    if not good:
        return results
    for i in good:
        unit.validate_atoms_data(xtals[i], calc.task_name)
    batch = atomicdata_list_to_batch([calc.a2g(xtals[i]) for i in good])
    pred = unit.predict(batch)
    if embeddings and "embeddings" not in pred:
        # First call, or fairchem reloaded the model, which drops added tasks
        unit.model.module.add_tasks(
            [
                Task(
                    name=f"{calc.task_name}_embeddings",
                    level="atom",
                    property="embeddings",
                    out_spec=None,
                    normalizer=Normalizer(mean=0.0, rmsd=1.0),
                    datasets=[calc.task_name],
                )
            ]
        )
        pred = unit.predict(batch)
    energies = pred["energy"].detach().double().cpu().numpy()
    embs = [None] * len(good)
    if embeddings:
        # Per atom: (2 * lmax + 1)**2 rows of channels; row 0 is L = 0
        l0 = pred["embeddings"][:, 0].detach().double().cpu().numpy()
        embs = np.split(l0, np.cumsum([len(xtals[i]) for i in good])[:-1])
    for i, energy, emb in zip(good, energies, embs, strict=True):
        if math.isfinite(energy):
            results[i] = (float(energy), emb)
    return results


def predict_batch(
    calc: FAIRChemCalculator, items: list[tuple[str, Atoms]], embeddings: bool = False
) -> list[tuple[float, np.ndarray | None] | None]:
    """
    Evaluate several structures in one forward pass. A batch that raises
    (CUDA out of memory, a structure fairchem rejects) is split in two and
    retried, down to single structures.

    Args:
        calc: Calculator from ``load_calculator``
        items: ``(name, structure)`` pairs
        embeddings: Also return the L = 0 embedding of every atom

    Returns:
        Per structure the energy in eV and the ``(n_atoms, channels)``
        embeddings (None unless requested), or None if it failed.
    """
    try:
        results = _forward(calc, [xtal for _, xtal in items], embeddings)
    except Exception as exc:
        # Only the text: the traceback keeps the GPU tensors alive
        error = str(exc)
    else:
        for (name, _), result in zip(items, results, strict=True):
            if result is None:
                logger.warning("UMA failed for %s: non-finite input or energy", name)
        return results
    if len(items) == 1:
        logger.warning("UMA failed for %s: %s", items[0][0], error)
        return [None]
    torch.cuda.empty_cache()
    mid = len(items) // 2
    return predict_batch(calc, items[:mid], embeddings) + predict_batch(
        calc, items[mid:], embeddings
    )
