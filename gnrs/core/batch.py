"""
Run one calculation per structure over a pool, shared by the energy
calculators and the geometry optimizers.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import TYPE_CHECKING, Any

from mpi4py import MPI

import gnrs.output as gout
from gnrs.core.gpu import TAG_SHUTDOWN, TAG_WORK_DATA, TAG_WORK_RESULT

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from ase import Atoms

logger = logging.getLogger(__name__)


class BatchRunner:
    """
    Runs ``_try_run`` on every structure of a pool, in one of three modes:

    1. Direct mode (default): every rank computes its own structures.
    2. Serial mode (``dft_mode = serial``): the structures are gathered to
       rank 0, which computes them one by one, so the DFT binary gets the
       full allocation.
    3. Worker/feeder mode (GPU calculators with more ranks than GPUs): GPU
       ranks compute; the other ranks send their structures to a GPU rank.

    A subclass sets ``comm``, ``is_master``, ``_dft_serial_mode``,
    ``_use_worker_feeder``, ``_gpu_mgr`` and ``_batch_task``, and provides
    ``_try_run``, ``_result`` and ``_apply``.
    """

    # What the batch does, for the warning about failed structures
    _batch_task: str

    def _try_run(self, name: str, xtal: Atoms) -> bool:
        """
        Compute one structure in place.

        Returns:
            False if the calculation failed.
        """
        raise NotImplementedError

    def _result(self, xtal: Atoms) -> Any:
        """
        What a computed structure sends back to the rank that owns it.
        """
        raise NotImplementedError

    def _apply(self, xtal: Atoms, result: Any) -> None:
        """
        Store a received ``_result`` in the structure of the owning rank.
        """
        raise NotImplementedError

    def run_batch(
        self,
        structs: dict[str, Atoms],
        on_structure_done: Callable[[str, Atoms], None] | None = None,
        done: Collection[str] = (),
    ) -> None:
        """
        Compute a batch of structures. Structures whose calculation failed are
        removed from ``structs`` and counted; they are not reported to
        ``on_structure_done``. Collective.

        Args:
            structs: structure dictionary
            on_structure_done: used for checkpoint saves; called with the
                name and structure of every calculation completed on this
                rank
            done: names of structures already completed by this task (e.g.
                restored from a checkpoint); they are skipped
        """
        if self._dft_serial_mode:
            failed = self._serial_batch(structs, on_structure_done, done)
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
                f"{n_failed} structure(s) failed {self._batch_task} and were "
                "removed. Genarris.log lists them."
            )
        self.comm.Barrier()

    def _serial_batch(
        self,
        structs: dict[str, Atoms],
        on_structure_done: Callable[[str, Atoms], None] | None,
        done: Collection[str],
    ) -> list[str]:
        """
        Serial mode: only rank 0 computes.

        Returns:
            Names of this rank's structures whose calculation failed.
        """
        local_items = [(n, x) for n, x in structs.items() if n not in done]
        all_items = self.comm.gather(local_items, root=0)

        results: dict[str, Any] | None = None
        if self.is_master:
            flat = [(n, x) for rank_items in all_items for n, x in rank_items]
            logger.info("dft_mode=serial: rank 0 processing %d structures", len(flat))
            results = {}
            for name, xtal in flat:
                if not self._try_run(name, xtal):
                    continue
                results[name] = self._result(xtal)
                if on_structure_done is not None:
                    on_structure_done(name, xtal)

        results = self.comm.bcast(results, root=0)

        for name, xtal in structs.items():
            if name in results:
                self._apply(xtal, results[name])
        return [n for n, _ in local_items if n not in results]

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
        Process a single message received by a worker from a feeder.
        """
        if tag == TAG_SHUTDOWN:
            active_feeders.discard(source)
            return

        if tag == TAG_WORK_DATA:
            name, xtal = data
            # None reports a failed calculation to the feeder
            result = self._result(xtal) if self._try_run(name, xtal) else None
            self.comm.send((name, result), dest=source, tag=TAG_WORK_RESULT)

    def _feeder_loop(
        self,
        local_structs: dict[str, Atoms],
        on_structure_done: Callable[[str, Atoms], None] | None,
        done: Collection[str],
    ) -> list[str]:
        """
        CPU feeder: delegate the computation to the assigned GPU worker.

        Returns:
            Names of this rank's structures whose calculation failed.
        """
        worker = self._gpu_mgr.assigned_worker()
        failed = []

        for name, xtal in local_structs.items():
            if name in done:
                continue
            self.comm.send((name, xtal), dest=worker, tag=TAG_WORK_DATA)
            _, result = self.comm.recv(source=worker, tag=TAG_WORK_RESULT)
            if result is None:
                failed.append(name)
                continue
            self._apply(xtal, result)
            if on_structure_done is not None:
                on_structure_done(name, xtal)

        self.comm.send(None, dest=worker, tag=TAG_SHUTDOWN)
        return failed
