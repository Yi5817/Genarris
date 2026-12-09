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
from collections import Counter
from itertools import chain

import numpy as np
import psutil
from mpi4py import MPI

import gnrs.output as gout
import gnrs.parallel as gp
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

        settings = task_set[self.clstr_name]
        pool, asus = self.structs, [None]
        group_by_asu = settings.pop("group_by_asu", False)
        if group_by_asu:
            before = self._count_per_asu()
            asus = sorted(before)
        self.final_num_cluster = 0
        for i, asu in enumerate(asus, 1):
            if asu is not None:
                gout.emit(f"Clustering the crystals of ASU {asu} ({i} of {len(asus)})")
                self.structs = {
                    name: xtal for name, xtal in pool.items() if xtal.info["asu"] == asu
                }
                # AP keeps its matrix files in the current folder
                folder = os.path.join(self.calc_dir, asu)
                os.makedirs(folder, exist_ok=True)
                os.chdir(folder)
            n_clusters = self._cluster(dict(settings))
            # Cluster numbers continue from one ASU to the next
            for xtal in self.structs.values() if self.final_num_cluster else ():
                label, sep, center = xtal.info[self.clstr_name].partition("_")
                number = int(label) + self.final_num_cluster
                xtal.info[self.clstr_name] = f"{number}{sep}{center}"
            self.final_num_cluster += n_clusters
        self.structs = pool
        os.chdir(self.calc_dir)
        self._run_selection(task_set[self.slct_name])
        if group_by_asu:
            after = self._count_per_asu()
            for i, asu in enumerate(asus, 1):
                message = f"ASU {i}/{len(asus)} {asu}: {before[asu]} -> {after[asu]}"
                gout.emit(message)
                logger.info(message)
        return

    def _count_per_asu(self) -> Counter:
        """
        Number of structures of every parent ASU in the pool. Collective.
        """
        local = Counter(xtal.info["asu"] for xtal in self.structs.values())
        return sum(self.comm.allgather(local), Counter())

    def _cluster(self, settings: dict) -> int:
        """
        Cluster ``self.structs`` and label every structure. Collective.

        Args:
            settings: Clustering settings

        Returns:
            Number of clusters
        """
        feature = settings["feature_name"]
        sample = self._draw_sample(settings)
        n_structs = DistributedStructs(sample).get_num_structs()
        if type(settings["n_clusters"]) is float:
            # At least 1: a small group must not ask for 0 clusters
            settings["n_clusters"] = max(1, int(n_structs * settings["n_clusters"]))
        # A pool below n_clusters is one cluster; the selection still runs
        if n_structs < settings["n_clusters"]:
            gout.warning(
                f"Total number of structures = {n_structs}, less than number "
                "of clusters. All structures are put in one cluster."
            )
            for xtal in self.structs.values():
                xtal.info[self.clstr_name] = "0_center"
            return 1
        clusters_tol = settings.get("clusters_tol")
        if type(clusters_tol) is float:
            settings["clusters_tol"] = int(clusters_tol * settings["n_clusters"])
        n_clusters = self.clstr(self.comm, settings).run(self.structs, sample)
        for xtal in self.structs.values():
            xtal.info.pop(feature, None)
        return n_clusters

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

    def _draw_sample(self, settings: dict) -> dict:
        """
        Draw the random part of the pool that the clustering is fitted on:
        ``sample_fraction`` of the pool, and at most ``max_samples`` if the
        fit needs more memory than the node has free. Collective.

        Args:
            settings: Clustering settings; the two sample keys are removed

        Returns:
            Structures of this rank that are in the sample
        """
        fraction = settings.pop("sample_fraction")
        if not 0 < fraction <= 1:
            raise ValueError(f"sample_fraction = {fraction} is not in (0, 1].")
        n_structs = DistributedStructs(self.structs).get_num_structs()
        n_sample = int(n_structs * fraction)
        max_samples = settings.pop("max_samples", None)
        need = self.clstr.fit_bytes(n_sample, self.comm.size, settings)
        free = self.comm.bcast(psutil.virtual_memory().available, root=0)
        if need > free:
            if max_samples is None:
                # The memory grows with the square of the sample; use 80 %
                max_samples = int(n_sample * (0.8 * free / need) ** 0.5)
            gout.warning(
                f"Clustering {n_sample} structures needs about {need / 1e9:.1f} GB, "
                f"but {free / 1e9:.1f} GB are free. Clustering a sample of "
                f"at most {max_samples} structures."
            )
            n_sample = min(n_sample, max_samples)
            need = self.clstr.fit_bytes(n_sample, self.comm.size, settings)
        message = f"Fitting the clusters on {n_sample} of {n_structs} structures."
        if need:
            message += (
                f" Memory: about {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free."
            )
        gout.emit(message)
        logger.info(message)
        if n_sample == n_structs:
            return self.structs
        names = self.comm.gather(list(self.structs), root=0)
        drawn = None
        if self.is_master:
            names = sorted(chain.from_iterable(names))
            rng = np.random.default_rng(gp.base_seed)
            drawn = set(rng.choice(names, n_sample, replace=False).tolist())
        drawn = self.comm.bcast(drawn, root=0)
        return {name: x for name, x in self.structs.items() if name in drawn}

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
