# Experimental

Optional. Specify a known experimental structure for comparison.
The pool is searched for it after every pool-level task (`dedup`, `filter`,
cluster and selection tasks); a pool of ASUs is not searched.

```ini
[experimental_structure]
path = ./experimental.cif
```

`path` : `str`.
: Path to the experimental structure file. Omit the whole section if unknown.

`settings` : `dict` | default = `None`.
: Keyword arguments of `pymatgen StructureMatcher` for the comparison
  (default `stol = 0.5`, `ltol = 0.5`, `angle_tol = 10`).
