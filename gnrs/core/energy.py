"""
Abstract base class for energy calculators.

This module provides the base class for implementing energy calculators.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import abc
import logging
import math
from collections import deque
from collections.abc import Callable, Collection
from typing import Any

from ase import Atoms
from mpi4py import MPI

import gnrs.output as gout
from gnrs.core.gpu import TAG_SHUTDOWN, TAG_WORK_DATA, TAG_WORK_RESULT, GPUDeviceManager

logger = logging.getLogger(__name__)

_VALID_DFT_MODES = {"serial", "parallel"}


class EnergyCalculatorABC(abc.ABC):
    """
    Abstract base class for energy calculators.
    It supports three execution modes:
    1. Direct mode (default for CPU-only / MLIP calculators):
    Every rank loads the model and computes locally.

    2. Worker/feeder mode (ranks > GPUs, GPU-based calculators):
    Worker ranks (one per GPU) load models.  Feeder ranks send structures
    to workers via MPI.

    3. Serial DFT mode:
    Only rank 0 runs the DFT calculator.  Results are broadcast to all
    ranks afterwards. Use when the DFT binary needs the full allocation.

    All energy calculators should inherit this class.
    """

    requires_gpu: bool = False

    def __init__(self, comm: MPI.Comm, task_settings: dict, energy_name: str) -> None:
        """
        Initialize the energy calculations.

        Args:
            comm: MPI communicator
            task_settings: Task settings
            energy_name: Energy name
        """
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.is_master = True if self.rank == 0 else False
        self.tsk_set = task_settings
        self.energy_name = energy_name
        self.calc = None

        dft_mode = task_settings.get("dft_mode", "parallel")
        if dft_mode not in _VALID_DFT_MODES:
            raise ValueError(
                f"Invalid dft_mode={dft_mode!r}. Must be one of {_VALID_DFT_MODES}."
            )
        self._dft_serial_mode = dft_mode == "serial"

        self._gpu_mgr = None
        self._use_worker_feeder = False

        if self.requires_gpu:
            max_workers = task_settings.get("max_workers_per_gpu", 1)
            self._gpu_mgr = GPUDeviceManager(
                comm,
                max_workers_per_gpu=max_workers,
            )
            self._use_worker_feeder = self._gpu_mgr.num_feeders > 0

    @property
    def device(self) -> str:
        """
        Torch device string for this rank.
        """
        if self._gpu_mgr is not None:
            return self._gpu_mgr.device
        return "cpu"

    def run(self, xtal: Atoms) -> None:
        """
        Run the energy calculation on a single structure (direct mode only).

        Args:
            xtal: Crystal structure
        """
        self.initialize()
        self.compute(xtal)
        self.finalize()

    def _try_run(self, name: str, xtal: Atoms) -> bool:
        """
        Run one structure; a raised exception or a non-finite energy is a
        failure, logged with the structure name.

        Args:
            name: Structure ID
            xtal: Crystal structure

        Returns:
            True if the energy was computed.
        """
        try:
            # DFT calculators run every structure in a folder with this name
            self.name = name
            self.run(xtal)
            energy = xtal.info[self.energy_name]
            if not math.isfinite(energy):
                raise ValueError(f"energy is {energy}")
        except Exception as exc:
            logger.warning("Energy calculation failed for %s: %s", name, exc)
            return False
        return True

    def run_batch(
        self,
        structs: dict[str, Atoms],
        on_structure_done: Callable[[str, Atoms], None] | None = None,
        done: Collection[str] = (),
    ) -> None:
        """
        Run energy calculations on a batch of structures. Structures whose calculation
        failed are removed from ``structs`` and counted; they are not reported
        to ``on_structure_done``.

        Args:
            structs: structure dictionary
            on_structure_done: used for checkpoint saves; called with the
                name and structure of every calculation completed on this
                rank
            done: names of structures already completed by this task (e.g.
                restored from a checkpoint); they are skipped
        """
        if self._dft_serial_mode:
            failed = self._serial_dft_batch(structs, on_structure_done, done)
        elif not self._use_worker_feeder:
            failed = []
            for name, xtal in structs.items():
                if name in done:
                    continue
                if not self._try_run(name, xtal):
                    failed.append(name)
                elif on_structure_done is not None:
                    on_structure_done(name, xtal)
        elif self._gpu_mgr.is_worker:
            failed = self._worker_loop(structs, on_structure_done, done)
        else:
            failed = self._feeder_loop(structs, on_structure_done, done)

        for name in failed:
            del structs[name]
        n_failed = self.comm.allreduce(len(failed))
        if n_failed:
            gout.warning(
                f"{n_failed} structure(s) failed the {self.energy_name} energy "
                "calculation and were removed. Genarris.log lists them."
            )
        self.comm.Barrier()

    def _serial_dft_batch(
        self,
        structs: dict[str, Atoms],
        on_structure_done: Callable[[str, Atoms], None] | None,
        done: Collection[str],
    ) -> list[str]:
        """
        Serial DFT mode: only rank 0 runs the DFT calculator.

        Returns:
            Names of this rank's structures whose calculation failed.
        """
        local_items = [(n, x) for n, x in structs.items() if n not in done]
        all_items = self.comm.gather(local_items, root=0)

        energy_map: dict[str, float] | None = None
        if self.is_master:
            flat = [(n, x) for rank_items in all_items for n, x in rank_items]
            logger.info(
                "dft_mode=serial: rank 0 processing %d structures",
                len(flat),
            )
            energy_map = {}
            for name, xtal in flat:
                if not self._try_run(name, xtal):
                    continue
                energy_map[name] = xtal.info[self.energy_name]
                if on_structure_done is not None:
                    on_structure_done(name, xtal)

        energy_map = self.comm.bcast(energy_map, root=0)

        for name, xtal in structs.items():
            if name in energy_map:
                xtal.info[self.energy_name] = energy_map[name]
        return [n for n, _ in local_items if n not in energy_map]

    def _worker_loop(
        self,
        local_structs: dict[str, Atoms],
        on_structure_done: Callable[[str, Atoms], None] | None,
        done: Collection[str],
    ) -> list[str]:
        """
        GPU worker: interleave local computation with feeder requests

        Returns:
            Names of this rank's structures whose calculation failed.
        """
        my_feeders = set(self._gpu_mgr.assigned_feeders())

        local_queue: deque[tuple[str, Atoms]] = deque(
            (name, xtal) for name, xtal in local_structs.items() if name not in done
        )
        failed = []

        while local_queue or my_feeders:
            served = self._drain_feeder_requests(my_feeders)

            if local_queue:
                name, xtal = local_queue.popleft()
                if not self._try_run(name, xtal):
                    failed.append(name)
                elif on_structure_done is not None:
                    on_structure_done(name, xtal)
                continue

            if my_feeders and not served:
                status = MPI.Status()
                data = self.comm.recv(
                    source=MPI.ANY_SOURCE,
                    tag=MPI.ANY_TAG,
                    status=status,
                )
                self._handle_worker_msg(
                    data,
                    status.Get_source(),
                    status.Get_tag(),
                    my_feeders,
                )
        return failed

    def _drain_feeder_requests(self, active_feeders: set[int]) -> bool:
        """
        Non-blocking: serve all pending feeder messages

        Returns:
            True if at least one message was processed
        """
        served_any = False
        while True:
            status = MPI.Status()
            has_msg = self.comm.iprobe(
                source=MPI.ANY_SOURCE,
                tag=MPI.ANY_TAG,
                status=status,
            )
            if not has_msg:
                break
            data = self.comm.recv(source=status.Get_source(), tag=status.Get_tag())
            self._handle_worker_msg(
                data,
                status.Get_source(),
                status.Get_tag(),
                active_feeders,
            )
            served_any = True
        return served_any

    def _handle_worker_msg(
        self,
        data: Any,
        source: int,
        tag: int,
        active_feeders: set[int],
    ) -> None:
        """
        Process a single message received by a worker
        """
        if tag == TAG_SHUTDOWN:
            active_feeders.discard(source)
            return

        if tag == TAG_WORK_DATA:
            name, xtal = data
            # None reports a failed calculation to the feeder
            energy = xtal.info[self.energy_name] if self._try_run(name, xtal) else None
            self.comm.send((name, energy), dest=source, tag=TAG_WORK_RESULT)

    def _feeder_loop(
        self,
        local_structs: dict[str, Atoms],
        on_structure_done: Callable[[str, Atoms], None] | None,
        done: Collection[str],
    ) -> list[str]:
        """
        CPU feeder: delegate GPU computation to assigned worker

        Returns:
            Names of this rank's structures whose calculation failed.
        """
        worker = self._gpu_mgr.assigned_worker()
        failed = []

        for name, xtal in local_structs.items():
            if name in done:
                continue
            self.comm.send((name, xtal), dest=worker, tag=TAG_WORK_DATA)
            _, energy = self.comm.recv(source=worker, tag=TAG_WORK_RESULT)
            if energy is None:
                failed.append(name)
                continue
            xtal.info[self.energy_name] = energy
            if on_structure_done is not None:
                on_structure_done(name, xtal)

        self.comm.send(None, dest=worker, tag=TAG_SHUTDOWN)
        return failed

    @abc.abstractmethod
    def initialize(self) -> None:
        """
        Initialize the energy calculations.
        """

    def get_calculator(self, xtal: Atoms) -> Any:
        """
        Returns the calculator an ASE optimizer attaches to a structure.

        Args:
            xtal: Structure that is optimized
        """
        return self.calc

    @abc.abstractmethod
    def compute(self, xtal: Atoms) -> None:
        """
        Compute the energy.

        Args:
            xtal: Crystal structure
        """

    @abc.abstractmethod
    def finalize(self) -> None:
        """
        Finalize the energy calculations.
        """
