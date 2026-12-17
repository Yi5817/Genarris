"""
This module provides the DescriptorEvaluationTask class for evaluating descriptors.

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
import zlib
from typing import TYPE_CHECKING

import numpy as np
from sklearn.decomposition import PCA

import gnrs.output as gout
import gnrs.parallel as gp
from gnrs.core.batch import BatchRunner
from gnrs.core.task import TaskABC

if TYPE_CHECKING:
    from ase import Atoms
    from mpi4py import MPI

logger = logging.getLogger(__name__)

# Largest sample the PCA model is fitted on
PCA_MAX_SAMPLES = 50_000


def standardize(comm: MPI.Comm, structs: dict[str, Atoms], key: str) -> None:
    """
    Scale every column of the descriptor to zero mean and unit variance over
    the whole pool; a constant column becomes zero. Collective.

    Args:
        comm: MPI communicator
        structs: Structures of this rank
        key: ``info`` key of the descriptor, one row per structure
    """
    rows = [xtal.info[key] for xtal in structs.values()]
    n = max(comm.allreduce(len(rows)), 1)
    mean = comm.allreduce(np.sum(rows, axis=0)) / n
    var = comm.allreduce(np.sum([(row - mean) ** 2 for row in rows], axis=0)) / n
    std = np.sqrt(var)
    std = np.where(std <= 1e-10 * np.abs(mean), 1.0, std)
    for xtal in structs.values():
        xtal.info[key] = (xtal.info[key] - mean) / std


class DescriptorEvaluationTask(TaskABC):
    """
    Task for evaluating crystal structure descriptors.
    """

    def __init__(
        self,
        comm: MPI.Comm,
        config: dict,
        gnrs_info: dict,
        descriptor: str,
        instance_id: str | None = None,
    ) -> None:
        """Initialize the descriptor evaluation task.

        Args:
            comm: MPI communicator
            config: Config dictionary
            gnrs_info: Genarris info dictionary
            descriptor: Descriptor class name
            instance_id: Unique ID for this task instance
        """
        super().__init__(comm, config, gnrs_info, instance_id=instance_id)
        self.desc_name = descriptor.lower()
        self.task_name = self.desc_name
        # The registry has checked the name
        desc_module = importlib.import_module(f"gnrs.descriptor.{self.desc_name}")
        self.desc = getattr(desc_module, f"{self.desc_name.upper()}Descriptor")

    def initialize(self) -> None:
        """
        Initialize the descriptor evaluation task.
        """
        iid = self._instance_id or self.task_name
        title = f"Descriptor Evaluation: {iid}"
        super().initialize(self.task_name, title)
        logger.info(f"Starting descriptor evaluation task: {iid}")

    def pack_settings(self) -> dict:
        """
        Pack settings needed for descriptor evaluation.

        Returns:
            Task settings dictionary
        """
        task_set = {"molecule_path": self.gnrs_info["molecule_path"]}
        task_set.update(self.settings(self.task_name))
        return task_set

    def perform_task(self, task_set: dict) -> None:
        """
        Execute the descriptor evaluation task.

        This method:
        1. Computes descriptors for all structures
        2. Standardizes every column over the whole pool
        3. Optionally performs PCA compression

        Args:
            task_set: Task settings dictionary
        """
        os.chdir(self.calc_dir)

        # Check if PCA compression is requested
        self.pca = task_set.pop("pca", False)
        self.n_components = task_set.pop("n_components", None)

        if self.debug_mode:
            dir_name = f"rank_{self.rank}"
            os.makedirs(dir_name, exist_ok=True)
            os.chdir(dir_name)

        desc = self.desc(self.comm, task_set)

        if isinstance(desc, BatchRunner):
            desc.run_batch(self.structs)
        else:
            failed = []
            for _id, xtal in self.structs.items():
                try:
                    desc.run(xtal)
                except MemoryError:
                    logger.warning(f"Descriptor evaluation ran out of memory for {_id}")
                    if self.debug_mode:
                        xtal.write(f"{_id}.in", parallel=False)
                    failed.append(_id)
            for _id in failed:
                del self.structs[_id]
            n_failed = self.comm.allreduce(len(failed))
            if n_failed:
                gout.warning(
                    f"{n_failed} structure(s) ran out of memory in the descriptor "
                    "evaluation and were removed. Genarris.log lists them."
                )

        standardize(self.comm, self.structs, self.task_name)

        # Perform PCA compression if requested
        if self.pca:
            self._pca_compression()
            self._clean_full_descriptor()
            gout.emit("Completed PCA compression.")
            gout.emit("")

    def analyze(self) -> None:
        """
        Analyze the results of the task.
        """

    def finalize(self) -> None:
        """
        Finalize the task and update runtime settings.
        """
        logger.info(f"Completed {self.desc_name} descriptor evaluation")
        super().finalize(self.task_name)

    def _pca_compression(self) -> None:
        """
        Compress the standardized descriptor with PCA. Rank 0 fits the
        model on the descriptors of at most about ``PCA_MAX_SAMPLES``
        structures, so its memory does not grow with the pool; every rank
        applies the model. Collective.
        """
        logger.info("Performing PCA compression")
        n_structs = self.comm.allreduce(len(self.structs))
        # The name decides the sample: the same for any number of ranks
        limit = PCA_MAX_SAMPLES / max(n_structs, 1) * 2**32
        local = [
            xtal.info[self.task_name][0]
            for name, xtal in self.structs.items()
            if zlib.crc32(name.encode()) < limit
        ]
        gathered = self.comm.gather(local, root=0)

        model = None
        if self.is_master:
            features = np.array([row for part in gathered for row in part])
            n_samples, n_features = features.shape
            logger.info(f"PCA input: {n_samples} samples with {n_features} features")
            pca = PCA(
                n_components=self.n_components, whiten=True, random_state=gp.base_seed
            )
            model = pca.fit(features)
            explained_var = np.sum(pca.explained_variance_ratio_)
            logger.info(
                f"PCA compression: {pca.n_components_} components explain "
                f"{explained_var:.4f} of variance"
            )
        model = self.comm.bcast(model, root=0)

        for xtal in self.structs.values():
            compressed = model.transform(xtal.info[self.task_name])
            xtal.info[f"{self.task_name}_pca"] = compressed

    def _clean_full_descriptor(self) -> None:
        """
        Remove the uncompressed descriptor to save memory.
        """
        for xtal in self.structs.values():
            del xtal.info[self.task_name]
