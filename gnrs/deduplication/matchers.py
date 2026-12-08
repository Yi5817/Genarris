"""
Similarity checks for duplicate removal.

A matcher is a class built from the ``[dedup]`` settings with two methods:
``prepare`` converts one structure, once, to the object the check works on,
and ``match`` tells whether two such objects are the same structure. To add
a method, write the class, add it to ``MATCHERS``, and name its pool kind
in ``gnrs.core.registry._DEDUP_METHODS``. A matcher of an optional package
imports it in ``__init__``.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from typing import Any, Protocol

from ase.atoms import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds, rdMolAlign


class Matcher(Protocol):
    """
    What ``dedup_group`` needs from a similarity check.
    """

    def __init__(self, settings: dict) -> None: ...

    def prepare(self, atoms: Atoms) -> Any: ...

    def match(self, a: Any, b: Any) -> bool: ...


class PymatgenMatcher:
    """
    Crystals: pymatgen ``StructureMatcher``.
    """

    def __init__(self, settings: dict) -> None:
        """
        Build the matcher.

        Args:
            settings: ``[dedup]`` settings; reads ``stol``, ``ltol``, ``angle_tol``.
        """
        self._matcher = StructureMatcher(
            stol=settings["stol"],
            ltol=settings["ltol"],
            angle_tol=settings["angle_tol"],
        )

    def prepare(self, atoms: Atoms) -> Structure:
        """
        Convert a crystal to a pymatgen structure.
        """
        return AseAtomsAdaptor.get_structure(atoms)

    def match(self, a: Structure, b: Structure) -> bool:
        """
        Whether two crystals are the same structure.
        """
        return self._matcher.fit(a, b)


class RMSDMatcher:
    """
    ASUs: best-fit RMSD over the heavy atoms with RDKit ``GetBestRMS``, which
    tries every mapping of symmetry-equivalent atoms.
    """

    def __init__(self, settings: dict) -> None:
        """
        Build the matcher.

        Args:
            settings: ``[dedup]`` settings; reads ``rmsd_tol`` in Angstrom.
        """
        self._tol = settings["rmsd_tol"]

    def prepare(self, atoms: Atoms) -> Chem.Mol:
        """
        Convert an ASU to an RDKit molecule without hydrogens; bonds come
        from the interatomic distances.
        """
        mol = Chem.RWMol()
        for number in atoms.numbers:
            mol.AddAtom(Chem.Atom(int(number)))
        conformer = Chem.Conformer(len(atoms))
        conformer.SetPositions(atoms.positions)
        mol.AddConformer(conformer)
        rdDetermineBonds.DetermineConnectivity(mol)
        return Chem.RemoveHs(mol, sanitize=False)

    def match(self, a: Chem.Mol, b: Chem.Mol) -> bool:
        """
        Whether two ASUs are the same within the RMSD tolerance.
        """
        try:
            return rdMolAlign.GetBestRMS(a, b) < self._tol
        except RuntimeError:  # the bonds differ, so no atom mapping exists
            return False


MATCHERS: dict[str, type[Matcher]] = {
    "pymatgen": PymatgenMatcher,
    "rmsd": RMSDMatcher,
}
