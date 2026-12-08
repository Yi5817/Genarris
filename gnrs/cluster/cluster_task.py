"""
This module provides the ClusterSelectionTask class for performing cluster selection tasks.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import importlib
import logging
import os

from mpi4py import MPI

import gnrs.output as gout
from gnrs.core.task import TaskABC
from gnrs.parallel.structs import DistributedStructs

logger = logging.getLogger(__name__)


class ClusterSelectionTask(TaskABC):
    """
    Task for performing cluster selection.
    """

    def __init__(
        self,
        comm: MPI.Comm,
        config: dict,
        gnrs_info: dict,
        *methods: str,
        instance_id: str | None = None,
    ) -> None:
        """
        Initialize the cluster selection task.

        Args:
            comm: MPI communicator
            config: Config dictionary
            gnrs_info: Genarris info dictionary
            methods: Clustering method, if any, then the selection method
            instance_id: Unique ID for this task instance
        """
        super().__init__(comm, config, gnrs_info, instance_id=instance_id)
        *cluster, self.slct_name = (method.lower() for method in methods)
        self.clstr_name = cluster[0] if cluster else None
        self.task_name = "_".join((*cluster, self.slct_name))

    def initialize(self) -> None:
        """
        Initialize the cluster selection task.
        """
        iid = self._instance_id or self.task_name
        kind = "Cluster-Selection" if self.clstr_name else "Selection"
        super().initialize(self.task_name, f"{kind}: {iid}")
        if self.clstr_name:
            module = importlib.import_module(f"gnrs.cluster.{self.clstr_name}")
            self.clstr = getattr(module, f"{self.clstr_name.upper()}Cluster")
        module = importlib.import_module(f"gnrs.selection.{self.slct_name}")
        self.slct = getattr(module, f"{self.slct_name.upper()}Selection")

        logger.info(f"Starting {kind} task: {self.task_name}")

    def pack_settings(self) -> dict:
        """
        Pack settings needed for cluster selection.

        Returns:
            Task settings dictionary
        """
        select = dict(self.settings(self.slct_name))
        select["cluster_key"] = select.get("cluster_key") or self.clstr_name
        if self.slct_name == "window" and select.get("z") is None:
            periodic = self.pool_is_periodic()
            select["z"] = self.config["master"]["z"] if periodic else 1
        task_set = {self.slct_name: select}
        if self.clstr_name:
            task_set[self.clstr_name] = self.settings(self.clstr_name)
        return task_set

    def print_settings(self, task_set: dict) -> None:
        """
        Print task settings in a formatted table.

        Args:
            task_set: Task settings dictionary
        """
        if self.clstr_name:
            gout.emit("Clustering Settings:")
            super().print_settings(task_set[self.clstr_name])
        gout.emit("Selection Settings:")
        super().print_settings(task_set[self.slct_name])

    def create_folders(self) -> None:
        """
        Create folders needed for the task.
        """
        super().create_folders()

    def perform_task(self, task_set: dict) -> None:
        """
        Execute the cluster selection task.

        Args:
            task_set: Task settings dictionary
        """
        os.chdir(self.calc_dir)
        if self.clstr_name is None:
            self.final_num_cluster = None
            self._run_selection(task_set[self.slct_name])
            return

        n_structs = DistributedStructs(self.structs).get_num_structs()
        if type(task_set[self.clstr_name]["n_clusters"]) is float:
            task_set[self.clstr_name]["n_clusters"] = int(
                n_structs * task_set[self.clstr_name]["n_clusters"]
            )
        # A pool below n_clusters is one cluster; the selection still runs
        if n_structs < task_set[self.clstr_name]["n_clusters"]:
            gout.warning(
                f"Total number of structures = {n_structs}, less than number "
                "of clusters. All structures are put in one cluster."
            )
            for xtal in self.structs.values():
                xtal.info[self.clstr_name] = "0_center"
            self.final_num_cluster = 1
        else:
            clusters_tol = task_set[self.clstr_name].get("clusters_tol")
            if type(clusters_tol) is float:
                task_set[self.clstr_name]["clusters_tol"] = int(
                    clusters_tol * task_set[self.clstr_name]["n_clusters"]
                )
            self._run_cluster(task_set[self.clstr_name])
        self._run_selection(task_set[self.slct_name])
        return

    def collect_results(self) -> None:
        """
        Collect and save the results of the task.
        """
        super().collect_results()

    def analyze(self) -> None:
        """
        Analyze the results of the task.
        """
        dsdict = DistributedStructs(self.structs)
        n_structs = dsdict.get_num_structs()
        gout.emit(f"Number of structures after selection: {n_structs}")
        if self.pool_is_periodic():
            vol_stat = dsdict.get_statistics("get_volume", ptype="method")
            gout.emit("Unit Cell Volume Statistics")
            gout.print_dict_table(vol_stat, header=["Stat", "Volume (A^3)"])

    def finalize(self) -> None:
        """
        Finalize the task and update runtime settings.
        """
        logger.info("Completed clustering-selection")
        super().finalize(self.task_name)

    def _run_cluster(self, cluster_settings: dict) -> None:
        """
        Run the clustering algorithm.

        Args:
            cluster_settings: Clustering task settings
        """
        calc = self.clstr(self.comm, cluster_settings)
        self.final_num_cluster = calc.run(self.structs)
        return

    def _run_selection(self, selection_settings: dict) -> None:
        """
        Run the selection algorithm.

        Args:
            selection_settings: Selection task settings
        """
        selection_settings["final_num_cluster"] = self.final_num_cluster
        calc = self.slct(self.comm, selection_settings)
        calc.run(self.structs)
        return
