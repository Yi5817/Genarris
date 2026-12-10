# Deduplication

Duplicate removal. Crystals are compared with
[`pymatgen StructureMatcher`](https://pymatgen.org/pymatgen.analysis.html#pymatgen.analysis.structure_matcher.StructureMatcher),
ASUs with the best-fit RMSD of
[RDKit `GetBestRMS`](https://www.rdkit.org/docs/source/rdkit.Chem.rdMolAlign.html#rdkit.Chem.rdMolAlign.GetBestRMS).

```ini
[dedup]
method      = None
rmsd_tol    = 0.5
stol        = 0.5
ltol        = 0.5
angle_tol   = 10
energy_key  = None
group_by_spg = True
```

`method` : `str` | default = `None`.
: Similarity check: `pymatgen` for crystals, `rmsd` for ASUs. `None` takes
  the one for the pool. `ccdc` compares crystals with CCDC `PackingSimilarity`
  (needs the CSD Python API and a CSD licence): a shell of 30 molecules,
  duplicates below an RMSD of `rmsd_tol`. It is much slower than `pymatgen`.

`rmsd_tol` : `float` | default = `0.5`.
: For `rmsd`: two ASUs are duplicates below this RMSD in $\mathrm{\AA}$.
  Hydrogen atoms are ignored and symmetry-equivalent atoms may swap.

`stol` : `float` | default = `0.5`.
: Site tolerance for `StructureMatcher`.

`ltol` : `float` | default = `0.5`.
: Fractional length tolerance for `StructureMatcher`.

`angle_tol` : `float` | default = `10`.
: Angle tolerance in degrees for `StructureMatcher`.

`energy_key` : `str` | default = `None`.
: If set, keep the lowest-energy structure among duplicates using this key
  from `xtal.info`.

`group_by_spg` : `bool` | default = `True`.
: Whether to group structures by space group. If `False`, all structures are
  deduplicated in one group.

`group_by_asu` : `bool` | default = `False`.
: If `True`, compare only crystals built from the same ASU. It combines with
  `group_by_spg`: a group is then one ASU and one space group. It needs
  crystals from a `crystal_generation` task that follows `asu_generation`.
