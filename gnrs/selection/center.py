"""
This module provides the CenterSelection class for selecting the center of a cluster.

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

logger = logging.getLogger(__name__)


class CENTERSelection(SelectionABC):
    """
    Selection class that identifies and keeps only the center crystals from clusters.

    This class can select centers based on either:
    1. Crystals marked as centers during clustering
    2. Crystals with minimum value of a specified property within each cluster
    """

    def initialize(self) -> None:
        """
        Initialize the center selection process.
        """
        self.cluster_name = self.settings["cluster_key"]
        self.filter = self.settings.get("energy_key") or "center"

        gout.emit(f"Selecting cluster centers using {self.filter}...")
        logger.info(f"Selecting cluster centers using {self.filter}...")

    def finalize(self) -> None:
        """
        Finalize the selection process.
        """
        logger.info(f"Completed selecting cluster centers using {self.filter}.")
        gout.emit(f"Completed selecting cluster centers using {self.filter}.\n")
        gout.emit("")

    def select(self, struct_dict: dict) -> None:
        """
        Select crystals based on configured criteria.

        Args:
            struct_dict: Crystals dictionary
        """
        if self.filter == "center":
            # The clustering marked the centers: every rank knows its own
            for name in list(struct_dict):
                if "center" not in struct_dict[name].info.get(self.cluster_name, ""):
                    del struct_dict[name]
            return
        # Lowest value of the property in each cluster; ties go to the first name
        self.keep_per_cluster(
            struct_dict,
            self.cluster_name,
            lambda xtal: float(xtal.info[self.filter]),
            lambda entries: [min(entries, key=lambda entry: (entry[1], entry[0]))[0]],
        )
