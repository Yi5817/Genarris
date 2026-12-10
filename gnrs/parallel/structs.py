"""
This module contains the DistributedStructs class, which is used to handle distributed structure dictionaries.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import logging
import os
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import gnrs.output as gout
import gnrs.parallel as gp
from gnrs.parallel.io import decode_struct, encode_struct

if TYPE_CHECKING:
    from ase.atoms import Atoms

logger = logging.getLogger(__name__)


class DistributedStructs:
    """
    Contains functions for handling distributed structure dictionaries.
    """

    def __init__(self, structs: dict):
        """
        Initialize with a dictionary of structures.

        Args:
            structs: Dictionary mapping structure names to ASE Atoms objects

        Raises:
            ValueError: If structs is not a dictionary
        """
        self.structs = structs
        # Names completed by the current task, see ``done``
        self._done: set[str] = set()

    def get_num_structs(self) -> int:
        """
        Get the total number of structures in a distributed
        structures dictionary.

        Returns:
            Total number of structures across all ranks
        """
        # Handle structs = None case
        if self.structs is not None:
            num_each_rank = len(self.structs)
        else:
            num_each_rank = 0

        total_num_list = gp.comm.gather(num_each_rank, root=0)
        if gp.is_master:
            total_num = sum(total_num_list)
            logger.debug(f"xtal distribution across cores: {total_num_list}")
        else:
            total_num = None

        total_num = gp.comm.bcast(total_num, root=0)
        return total_num

    def find_matches(
        self, target: Any, settings: dict | None = None, method: str = "pymatgen"
    ) -> list:
        """
        Compares every structure of a distributed struct dictionary with a
        target structure. Collective.

        Args:
            target: Target structure to be matched: Atoms for ``pymatgen``,
                a CCDC ``Crystal`` for ``ccdc``
            settings: Settings for pymatgen StructureMatcher, or for CCDC
                PackingSimilarity
            method: ``pymatgen`` or ``ccdc``

        Returns:
            List of matching structure IDs
        """
        match_list = []
        if method == "ccdc":
            from gnrs.deduplication.matchers import CCDCMatcher

            ccdc_matcher = CCDCMatcher(settings or {})
            for name, xtal in self.structs.items():
                if ccdc_matcher.match(target, ccdc_matcher.prepare(xtal)):
                    match_list.append(name)
        else:
            from pymatgen.analysis.structure_matcher import StructureMatcher
            from pymatgen.io.ase import AseAtomsAdaptor

            pmg_target = AseAtomsAdaptor.get_structure(target)

            if settings is None:
                settings = {"stol": 0.5, "ltol": 0.5, "angle_tol": 10}
            matcher = StructureMatcher(**settings)

            for name, xtal in self.structs.items():
                pmg_xtal = AseAtomsAdaptor.get_structure(xtal)
                if matcher.fit(pmg_target, pmg_xtal):
                    match_list.append(name)

        # Combine match list and flatten
        match_list = gp.comm.allgather(match_list)
        match_list = [item for sublist in match_list for item in sublist]

        logger.info(f"Matched with {len(match_list)} structures")
        logger.debug(f"Matched structures = {match_list}")

        return match_list

    def collect_property(self, prpty: str, ptype: str = "info") -> list:
        """
        Collects the property of all the structures into a list.

        Args:
            prpty: Property name to collect
            ptype: Property type, either 'info' or 'method'

        Returns:
            List of property values on master rank, None on other ranks
        """
        # Construct property list for each rank
        prpty_list = []
        for xtal in self.structs.values():
            if ptype == "method":
                prop = getattr(xtal, prpty)()
            elif ptype == "info":
                prop = xtal.info.get(prpty)
            prpty_list.append(prop)

        # Combine
        prpty_list = gp.comm.gather(prpty_list)
        if gp.is_master:
            prpty_list = [item for sublist in prpty_list for item in sublist]
        return prpty_list

    def get_statistics(self, prpty: str, ptype: str = "info") -> dict:
        """
        Gets the statistics on a property of interest.

        Args:
            prpty: Property name to analyze
            ptype: Get property from either 'info' or 'method'

        Returns:
            Dictionary with statistics on master rank, None on other ranks.
            Structures without the property are skipped and counted under
            ``Missing``.
        """
        prpty_list = self.collect_property(prpty, ptype)

        if not gp.is_master:
            return None

        prpty_array = np.array([p for p in prpty_list if p is not None], dtype=float)
        stats = {
            "Minimum": np.min(prpty_array),
            "Maximum": np.max(prpty_array),
            "Average": np.average(prpty_array),
            "Std": np.std(prpty_array),
        }
        n_missing = len(prpty_list) - len(prpty_array)
        if n_missing:
            stats["Missing"] = n_missing
        return stats

    @property
    def done(self) -> set[str]:
        """
        Names of the structures already completed by the current task, i.e.
        restored from a checkpoint or checkpointed on this rank.
        """
        return self._done

    def checkpoint_save(self, path: str, name: str, xtal: Atoms) -> None:
        """
        Appends one completed structure to this rank's checkpoint log.
        Does not communicate, so ranks can call it independently.

        The structure is written as one line in the same form used inside
        structures.json (see ``gnrs.parallel.io.encode_struct``). A job
        killed mid-write can therefore damage only the last line.

        Args:
            path: Directory for this rank's checkpoint log
            name: Structure ID
            xtal: The completed structure. Need not belong to this rank's
                pool, e.g. in serial DFT mode rank 0 computes copies of every
                rank's structures.
        """
        if name in self._done:
            return
        with open(os.path.join(path, f"{gp.rank}.ckpt"), "ab") as chk:
            # Leading newline terminates a line cut short by a job kill, so
            # only the damaged entry is lost; the reader skips blank lines
            chk.write(b"\n" + encode_struct(name, xtal).encode())
        self._done.add(name)

    @staticmethod
    def checkpoint_clear(path: str) -> int:
        """
        Removes checkpoint files left under a task's calc directory.
        Call on one rank only; does not communicate.

        Args:
            path: Directory containing rank_* checkpoint folders

        Returns:
            Number of files removed.
        """
        n_removed = 0
        # jobs.pkl: the record of submitted DFT jobs (gnrs.gnrsutil.submit)
        for save_file in [*Path(path).glob("rank_*/*.ckpt"), Path(path) / "jobs.pkl"]:
            if save_file.is_file():
                save_file.unlink(missing_ok=True)
                n_removed += 1
        return n_removed

    @staticmethod
    def _read_checkpoint(checkpoint: Path) -> tuple[dict, int]:
        """
        Read the completed structures of one checkpoint log.

        Args:
            checkpoint: ``.ckpt`` log, one completed structure per line.

        Returns:
            Completed structures in the file and the number of damaged lines
            skipped.
        """
        structs, n_bad = {}, 0
        with open(checkpoint) as chk:
            for line in chk:
                if not line.strip():
                    continue
                try:
                    name, xtal = decode_struct(line)
                except (ValueError, KeyError, TypeError):
                    n_bad += 1
                    continue
                structs[name] = xtal
        return structs, n_bad

    def checkpoint_load(self, path: str) -> int:
        """
        Merges checkpoints of an interrupted run into the current structures
        and spreads the remaining work evenly across ranks. Unlike save, load
        is a collective and blocking operation.

        A checkpointed copy replaces the current copy of the same structure
        and is marked as done (see ``done``); structures that were never
        checkpointed (e.g. held by a rank that was killed before it finished
        its first calculation) are kept as they are. Checkpointed structures
        that are not in the current pool are ignored. Damaged lines and
        unreadable files are skipped with a warning; the affected structures
        are simply recomputed.

        Args:
            path: Directory containing rank_* checkpoint folders

        Returns:
            Number of distinct structures restored from checkpoints.
        """
        checkpoints = None
        if gp.is_master:
            checkpoints = sorted(Path(path).glob("rank_*/*.ckpt"))
        checkpoints = gp.comm.bcast(checkpoints, root=0)
        self._done = set()
        if not checkpoints:
            # Nothing to merge: keep every rank's structures where they are
            return 0

        # Each rank reads its share of the files
        restored, problems = {}, []
        for idx in range(gp.rank, len(checkpoints), gp.size):
            checkpoint = checkpoints[idx]
            try:
                structs, n_bad = self._read_checkpoint(checkpoint)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                problems.append(f"{checkpoint} could not be read ({exc})")
                continue
            if n_bad:
                problems.append(f"{checkpoint}: {n_bad} damaged line(s) skipped")
            restored.update(structs)

        problems = gp.comm.gather(problems, root=0)
        if gp.is_master:
            for problem in chain.from_iterable(problems):
                gout.warning(
                    f"Checkpoint {problem}. The affected structures will be recomputed."
                )

        # Only names go to every rank; the structures stay where they are.
        # The last rank that read a name keeps its checkpointed copy.
        read_names = gp.comm.allgather(list(restored))
        reader = {name: r for r, names in enumerate(read_names) for name in names}
        current = self.structs or {}
        found = gp.comm.allgather([name for name in current if name in reader])
        done = set(chain.from_iterable(found))
        logger.debug(f"Read {len(done)} structures from checkpoints")
        remaining = {n: x for n, x in current.items() if n not in done}
        finished = {
            n: x for n, x in restored.items() if n in done and reader[n] == gp.rank
        }
        # Every rank gets an equal share of the remaining work, not just of
        # the structures
        self.structs = {**_deal(remaining), **_deal(finished)}
        # Restored structures are done and already on disk; only new results
        # get logged
        self._done = done & set(self.structs)
        return len(done)

    def redistribute(self) -> None:
        """
        Redistribute structures such that all ranks have almost
        equal number of structures. Helpful for balancing load
        across cores. Collective.
        """
        self.structs = _deal(self.structs)


def _deal(structs: dict) -> dict:
    """
    Deal the structures of all ranks round robin over the ranks, in pool
    order. Every rank then has an almost equal number, and neighbours in the
    pool (e.g. one space group) are on different ranks. The structures move
    directly between the ranks, not through rank 0. Collective.

    Args:
        structs: Structures of this rank

    Returns:
        Structures of this rank after the deal
    """
    counts = gp.comm.allgather(len(structs))
    parts = [{} for _ in range(gp.size)]
    for i, (name, xtal) in enumerate(structs.items(), sum(counts[: gp.rank])):
        parts[i % gp.size][name] = xtal
    return {n: x for part in gp.comm.alltoall(parts) for n, x in part.items()}
