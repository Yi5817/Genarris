"""
This module provides the WindowSelection class for selecting structures within a energy window.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import logging

import gnrs.output as gout
from gnrs.core.selection import SelectionABC
from gnrs.gnrsutil.core import eV2kJ

logger = logging.getLogger(__name__)


class WINDOWSelection(SelectionABC):
    """
    Selection class that selects structures within a energy window from clusters.
    """

    def initialize(self) -> None:
        """
        Initialize the window selection process.
        """
        self.logger = logger
        # Number of structures to select from each cluster
        self.max_structs = self.settings.get("max_structs")
        # Energy range above minimum energy to include structures
        self.e_window = self.settings["energy_window"]
        self.cluster_key = self.settings.get("cluster_key")
        self.energy_key = self.settings["energy_key"]
        self.Z = self.settings["z"]
        gout.emit(
            f"Selecting structures within {self.e_window} kJ/mol of the lowest energy..."
        )

    def finalize(self) -> None:
        """
        Finalize the selection process.
        """
        logger.info("Completed selecting structures within the energy window")
        gout.emit("Completed selecting structures within the energy window.\n")

    def select(self, struct_dict: dict) -> None:
        """
        Select structures within energy window from each cluster.

        Args:
            struct_dict: Crystals dictionary
        """
        self.keep_per_cluster(
            struct_dict,
            self.cluster_key,
            lambda xtal: float(xtal.info[self.energy_key]),
            self._pick,
        )

    def _pick(self, entries: list[tuple[str, float]]) -> list[str]:
        """
        Names of the lowest-energy structures of one cluster within the window.

        Args:
            entries: ``(name, energy in eV)`` of every structure in the cluster
        """
        min_e = min(e for _, e in entries)
        inside = sorted(
            (e, name)
            for name, e in entries
            if eV2kJ((e - min_e) / self.Z) <= self.e_window
        )
        return [name for _, name in inside[: self.max_structs]]
