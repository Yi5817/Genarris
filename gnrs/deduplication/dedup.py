"""
Duplicate structure removal with a similarity check from ``matchers``.

Structures are grouped (by space group, and by parent ASU with
``group_by_asu``) for computational efficiency, then within each group a
reference structure is broadcast to all MPI ranks and compared against the
remaining candidates in parallel. The structures stay on their ranks; rank 0
holds only the name, group and energy of each.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import logging
from collections import defaultdict
from itertools import chain
from typing import TYPE_CHECKING

import gnrs.output as gout
import gnrs.parallel as gp
from gnrs.parallel.structs import DistributedStructs

if TYPE_CHECKING:
    from ase.atoms import Atoms

    from gnrs.deduplication.matchers import Matcher

logger = logging.getLogger(__name__)


def _select(candidates: dict[str, float | None], energy_key: str | None) -> str:
    """
    Select one structure from a set of duplicates.

    If energy_key is provided and every candidate has an energy, the
    lowest-energy structure is chosen. Otherwise, and for equal energies, the
    first one by name is chosen.

    Args:
        candidates: {name: energy or None} duplicates.
        energy_key: Key in Atoms.info for energy, or None.

    Returns:
        Name of the chosen structure.
    """
    if energy_key is not None and None not in candidates.values():
        return min(candidates, key=lambda name: (float(candidates[name]), name))
    return min(candidates)


def _not_none(a: Atoms | None, b: Atoms | None) -> Atoms | None:
    """
    Reduction that returns the structure of the one rank that has it.
    """
    return b if a is None else a


def dedup(
    structs: dict[str, Atoms],
    matcher: Matcher,
    keys: list[str],
    energy_key: str | None,
) -> dict[str, Atoms]:
    """
    Remove duplicates from the pool in parallel. Collective.

    1. Rank 0 gathers the name, group and energy of every structure. The
        structures are dealt over the ranks, so every group is on all ranks.
    2. Per group, each rank converts its share with matcher.prepare.
    3. Master picks the first structure left in the group; the rank that
        has it shares it, and each rank tests matcher.match(reference,
        local_struct) in parallel.
    4. Match results are gathered. Master selects the best structure of the
        duplicate cluster and removes the cluster from the group, until the
        group is empty. The ranks then drop the duplicates of the group.

    Args:
        structs: {name: Atoms} of this rank.
        matcher: The similarity check.
        keys: Keys in ``info`` to group by, e.g. ["asu", "spg"]. Without
            keys the whole pool is one group.
        energy_key: Key in Atoms.info for energy, or None.

    Returns:
        {name: Atoms} — unique structures of this rank, balanced over ranks.
    """

    def group_of(xtal: Atoms) -> tuple:
        return tuple(xtal.info.get(key) for key in keys)

    local = {n: (group_of(x), x.info.get(energy_key)) for n, x in structs.items()}
    gathered = gp.comm.gather(local, root=0)

    # {group: {name: energy}} in pool order; filled on rank 0 only
    groups: dict[tuple, dict[str, float | None]] = defaultdict(dict)
    group_keys = None
    if gp.is_master:
        for name, (group, energy) in chain.from_iterable(map(dict.items, gathered)):
            groups[group][name] = energy
        del gathered
        group_keys = sorted(groups)
        gout.emit(
            f"Deduplicating {sum(map(len, groups.values()))} structures in "
            f"{len(group_keys)} groups by {keys}"
        )
    group_keys = gp.comm.bcast(group_keys, root=0)

    pool = DistributedStructs(structs)
    pool.redistribute()
    structs = pool.structs
    members = defaultdict(list)
    for name, xtal in structs.items():
        members[group_of(xtal)].append(name)

    for group in group_keys:
        left = groups.pop(group, {})
        local = {name: matcher.prepare(structs[name]) for name in members[group]}
        kept = []

        while True:
            ref_name = gp.comm.bcast(next(iter(left), None), root=0)
            if ref_name is None:
                break
            ref_xtal = gp.comm.allreduce(structs.get(ref_name), op=_not_none)

            local.pop(ref_name, None)
            target = matcher.prepare(ref_xtal)
            local_matches = [
                n for n, obj in local.items() if matcher.match(target, obj)
            ]
            for name in local_matches:
                del local[name]

            all_matches = gp.comm.gather(local_matches, root=0)

            if gp.is_master:
                names = [ref_name, *chain.from_iterable(all_matches)]
                kept.append(_select({n: left.pop(n) for n in names}, energy_key))
                logger.debug(f"Group {group}: remaining pool: {len(left)}")

        kept = set(gp.comm.bcast(kept, root=0))
        for name in members[group]:
            if name not in kept:
                del structs[name]

    pool.redistribute()
    return pool.structs
