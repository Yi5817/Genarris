"""
This module provides the ScoreSelection class for selecting structures of low
energy and high density.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import rankdata

import gnrs.output as gout
from gnrs.core.selection import SelectionABC

if TYPE_CHECKING:
    from ase.atoms import Atoms

logger = logging.getLogger(__name__)


class SCORESelection(SelectionABC):
    """
    Selection class that keeps a fraction of each cluster by a score: the
    position in the order of energy (lowest first) plus the position in the
    order of density (highest first).
    """

    def initialize(self) -> None:
        """
        Initialize the score selection process.
        """
        self.fraction = self.settings["fraction"]
        self.cluster_key = self.settings.get("cluster_key")
        self.energy_key = self.settings["energy_key"]
        gout.emit(
            f"Selecting {self.fraction:.0%} of each cluster by energy and density..."
        )

    def finalize(self) -> None:
        """
        Finalize the selection process.
        """
        logger.info("Completed selecting structures by energy and density score")
        gout.emit("Completed selecting structures by energy and density.\n")

    def select(self, struct_dict: dict) -> None:
        """
        Select the structures with the best score from each cluster.

        Args:
            struct_dict: Crystals dictionary
        """
        self.keep_per_cluster(struct_dict, self.cluster_key, self._key, self._pick)

    def _key(self, xtal: Atoms) -> tuple[float, float]:
        """
        Energy and density of one crystal. Only the order of the densities
        matters, so the unit (amu per cubic Angstrom) is not converted.
        """
        density = xtal.get_masses().sum() / xtal.get_volume()
        return float(xtal.info[self.energy_key]), density

    def _pick(self, entries: list[tuple[str, tuple[float, float]]]) -> list[str]:
        """
        Names of the structures of one cluster with the best score; at least one.

        Args:
            entries: ``(name, (energy, density))`` of every structure in the
                cluster, sorted by name; equal values score in that order
        """
        energy, density = np.array([value for _, value in entries], dtype=float).T
        score = rankdata(energy, method="ordinal")
        score += rankdata(-density, method="ordinal")
        n_keep = max(1, int(self.fraction * len(entries) + 1e-9))
        return [entries[i][0] for i in np.argsort(score, kind="stable")[:n_keep]]
