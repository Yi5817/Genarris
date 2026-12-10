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

from typing import TYPE_CHECKING, Any, Protocol

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds, rdMolAlign

if TYPE_CHECKING:
    from ase.atoms import Atoms
    from pymatgen.core import Structure


class Matcher(Protocol):
    """
    What ``dedup`` needs from a similarity check.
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


class CCDCMatcher:
    """
    Crystals: CCDC ``PackingSimilarity`` (COMPACK) of the CSD Python API,
    which needs a CSD licence. Two crystals match when every molecule of the
    packing shell overlays and the RMSD is below the tolerance.
    """

    def __init__(self, settings: dict) -> None:
        """
        Build the matcher.

        Args:
            settings: Reads ``packing_shell_size`` (default 30),
                ``distance_tolerance`` (0.35), ``angle_tolerance`` (35) and
                ``rmsd_tol`` in Angstrom (1.0).
        """
        from ccdc.crystal import Crystal, PackingSimilarity

        self._from_string = Crystal.from_string
        self._shell = settings.get("packing_shell_size", 30)
        self._tol = settings.get("rmsd_tol", 1.0)
        ie = PackingSimilarity()
        ie.settings.packing_shell_size = self._shell
        ie.settings.distance_tolerance = settings.get("distance_tolerance", 0.35)
        ie.settings.angle_tolerance = settings.get("angle_tolerance", 35)
        ie.settings.ignore_hydrogen_positions = True
        self._similarity = ie

    def prepare(self, atoms: Atoms) -> Any:
        """
        Convert a crystal to a CCDC ``Crystal`` through a CIF string.
        """
        cif = AseAtomsAdaptor.get_structure(atoms).to(fmt="cif")
        return self._from_string(cif, "cif")

    def match(self, a: Any, b: Any) -> bool:
        """
        Whether two CCDC crystals have the same packing.
        """
        h = self._similarity.compare(a, b)
        return (
            h is not None and h.nmatched_molecules == self._shell and h.rmsd < self._tol
        )


MATCHERS: dict[str, type[Matcher]] = {
    "pymatgen": PymatgenMatcher,
    "rmsd": RMSDMatcher,
    "ccdc": CCDCMatcher,
}
