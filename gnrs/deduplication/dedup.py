"""
Duplicate structure removal with a similarity check from ``matchers``.

Structures are grouped by space group for computational efficiency,
then within each space group a reference structure is broadcast to all MPI ranks
and compared against the remaining candidates in parallel.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import logging
from collections import defaultdict

from ase.atoms import Atoms

import gnrs.parallel as gp
from gnrs.deduplication.matchers import Matcher

logger = logging.getLogger(__name__)


def group_structs(
    structs: dict[str, Atoms], keys: list[str]
) -> dict[tuple, dict[str, Atoms]]:
    """
    Group structures by values in ``info``, e.g. parent ASU and space group.

    Args:
        structs: {name: Atoms}.
        keys: Keys in ``info`` to group by, e.g. ["asu", "spg"].

    Returns:
        {(value, ...): {name: Atoms, ...}}.
    """
    groups: dict[tuple, dict[str, Atoms]] = defaultdict(dict)
    for name, xtal in structs.items():
        groups[tuple(xtal.info.get(key) for key in keys)][name] = xtal
    return groups


def _select(candidates: dict[str, Atoms], energy_key: str | None) -> str:
    """
    Select one structure from a set of duplicates.

    If energy_key is provided, the lowest-energy structure is chosen.
    Otherwise the first one by name is chosen.

    Args:
        candidates: {name: Atoms} duplicates.
        energy_key: Key in Atoms.info for energy, or None.

    Returns:
        Name of the chosen structure.
    """
    if energy_key is not None:
        energies = []
        for name, xtal in candidates.items():
            e = xtal.info.get(energy_key)
            if e is not None:
                energies.append((name, float(e)))
        if len(energies) == len(candidates):
            return min(energies, key=lambda x: x[1])[0]

    return min(candidates)


def _scatter_structs(pool: dict[str, Atoms]) -> dict[str, Atoms]:
    """
    Master scatters a dict of structures evenly across ranks.
    """
    scatter_list = None
    if gp.is_master:
        items = list(pool.items())
        n = len(items)
        per_rank = n // gp.size
        remainder = n % gp.size
        scatter_list = []
        start = 0
        for r in range(gp.size):
            chunk = per_rank + (1 if r < remainder else 0)
            scatter_list.append(dict(items[start : start + chunk]))
            start += chunk
    return gp.comm.scatter(scatter_list, root=0)


def dedup_group(
    pool: dict[str, Atoms],
    matcher: Matcher,
    group: tuple,
    energy_key: str | None,
) -> dict[str, Atoms]:
    """
    Remove duplicates from one group in parallel. Collective.

    1. The structures are scattered across ranks once; each rank converts
        its share with matcher.prepare.
    2. Master picks one candidate from the pool and broadcasts it; each
        rank tests matcher.match(candidate, local_struct) in parallel.
    3. Match results are gathered. Master collects the duplicate
        cluster, selects the best structure, and removes
        duplicates from the pool until the pool is empty.

    Args:
        pool: {name: Atoms} — all structures in this group
            (only meaningful on master; ignored on workers).
        matcher: The similarity check.
        group: Key of the group from ``group_structs``, for the log.
        energy_key: Key in Atoms.info for energy, or None.

    Returns:
        {name: Atoms} — unique structures of the group, on master; empty on
        the other ranks.
    """
    kept = {}
    chunk = _scatter_structs(pool if gp.is_master else {})
    local = {name: matcher.prepare(xtal) for name, xtal in chunk.items()}

    while True:
        ref = None
        if gp.is_master and pool:
            ref_name = next(iter(pool))
            ref = (ref_name, pool.pop(ref_name))
        ref = gp.comm.bcast(ref, root=0)
        if ref is None:
            break
        ref_name, ref_xtal = ref

        local.pop(ref_name, None)
        target = matcher.prepare(ref_xtal)
        local_matches = [n for n, obj in local.items() if matcher.match(target, obj)]
        for name in local_matches:
            del local[name]

        all_matches = gp.comm.gather(local_matches, root=0)

        if gp.is_master:
            cluster = {ref_name: ref_xtal}
            for sublist in all_matches:
                for mn in sublist:
                    cluster[mn] = pool.pop(mn)

            best = _select(cluster, energy_key)
            kept[best] = cluster[best]

            logger.debug(f"Group {group}: remaining pool: {len(pool)}")

    return kept
