# Experimental

Optional. Specify a known experimental structure for comparison.
The pool is searched for it after every `dedup` and selection task; a pool of
ASUs is not searched.

```ini
[experimental_structure]
path = ./experimental.cif
```

`path` : `str`.
: Path to the experimental structure file. Omit the whole section if unknown.

`method` : `str` | default = `pymatgen`.
: Comparison with the experimental structure.
  - `pymatgen` -- `pymatgen StructureMatcher`.
  - `ccdc` -- CCDC `PackingSimilarity` (COMPACK) of the
    [CSD Python API](https://downloads.ccdc.cam.ac.uk/documentation/API/modules/crystal_api.html#ccdc.crystal.PackingSimilarity),
    which needs a CSD licence and is not installed with Genarris. The
    experimental structure must be a CIF file. A structure matches when every
    molecule of the packing shell overlays and the RMSD is below `rmsd_tol`.

`settings` : `dict` | default = `None`.
: For `pymatgen`: keyword arguments of `StructureMatcher`
  (default `stol = 0.5`, `ltol = 0.5`, `angle_tol = 10`).
  For `ccdc`: `packing_shell_size` (default `30`), `distance_tolerance`
  (`0.35`), `angle_tolerance` (`35`) and `rmsd_tol` in $\mathrm{\AA}$ (`1.0`).
  Hydrogen positions are ignored.

```ini
[experimental_structure]
path     = ./experimental.cif
method   = ccdc
settings = {"packing_shell_size": 30, "distance_tolerance": 0.35, "angle_tolerance": 35, "rmsd_tol": 1.0}
```

When the pool holds the experimental structure, Genarris prints the IDs of the
matching structures.
