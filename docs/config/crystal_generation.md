# Crystal Generation

Random crystal structure generation via `cgenarris`. Add `crystal_generation`
to `[workflow] tasks` and set its options in `[crystal_generation]`.

```{note}
This task was named `generation` in Genarris 3.x. Config files that use
`generation` and `[generation]` still work.
```

```ini
[crystal_generation]
num_structures_per_spg  = 4000
sr                      = 0.95
max_attempts_per_spg    = 10000000
tol                     = 0.1
symprec                 = 0.001
ucv_mean                = predict
ucv_mult                = 1.5
ucv_std                 = 0.05
max_attempts_per_volume = 10000
spg_distribution_type   = standard
natural_cutoff_mult     = 1.1
stoichiometry           = [1]
seed                    = 42
lattice_norm_dev        = 0.4
lattice_angle_std       = 8
```

`num_structures_per_spg` : `int`.
: Number of structures to generate per space group.

`sr` : `float` | default = `0.95`.
: Specific radius proportion. The close-contact cutoff is this fraction of the
  sum of atomic van der Waals radii.

`max_attempts_per_spg` : `int` | default = `10000000`.
: Maximum random attempts per space group before giving up.

`tol` : `float` | default = `0.1`.
: Special-position tolerance in $\mathrm{\AA}$. A molecule may sit on a
  Wyckoff position when, under every site-symmetry operation, each atom lands
  within `tol` of an atom of the same species. The molecule is then averaged
  onto the exact symmetry, so `tol` is also the largest distortion applied.
  Not an spglib parameter.

`symprec` : `float` | default = `0.001`.
: spglib tolerance in $\mathrm{\AA}$ used to label each generated structure
  with its detected space group (`#SPGLIB_detected_spacegroup`, read into
  `Atoms.info["spg"]`). Generation itself does not use it.

`ucv_mean` : `str` | `float` | default = `predict`.
: Mean unit cell volume in $\mathrm{\AA}^3$. Set to `predict` to use the built-in PyMoVE
  ML model.

`ucv_std` : `float` | default = `0.05`.
: Standard deviation of the volume distribution, as a fraction of `ucv_mean`.

`ucv_mult` : `float` | default = `1.5`.
: Multiplier for the predicted unit cell volume. `1.0` uses the raw
  prediction. Larger values produce larger cells; subsequent rigid press
  compresses them.

`max_attempts_per_volume` : `int` | default = `10000`.
: Maximum attempts per volume point.

`spg_distribution_type` : `str` | `list[int]` | default = `standard`.
: Which space groups are generated, out of those compatible with the molecule
  and `z`, and how many structures each gets:

  - `standard`: all compatible space groups. A space group gets
    `num_structures_per_spg` divided by (general position multiplicity / `z`),
    so space groups that need a special position get fewer structures.
  - `uniform`: all compatible space groups, `num_structures_per_spg` each.
  - `chiral`: only the 65 Sohncke space groups (no inversion, mirror or glide),
    for an enantiopure molecule.
  - `racemic`: only the other space groups.
  - `csd`: only the ten most frequent space groups of the CSD:
    14, 2, 19, 15, 3, 61, 62, 33, 9, 1.
  - a list of space group numbers, e.g. `[14, 19]`: only these.

`lattice` : `list[float]` | default = `None`.
: Fixed unit cell `[a, b, c, alpha, beta, gamma]` in $\mathrm{\AA}$ and degrees,
  e.g. `[7.4, 9.5, 6.9, 90, 110.3, 90]`. Every structure is generated in this
  cell instead of a random one, and `ucv_mean`, `ucv_mult`, `ucv_std`,
  `lattice_norm_dev` and `lattice_angle_std` are not used. Only space groups
  whose crystal system fits the cell are generated: monoclinic space groups
  (3-15) take $\alpha = \gamma = 90$ (unique axis b), trigonal and hexagonal
  ones (143-194) take $a = b$, $\gamma = 120$. A space group listed in
  `spg_distribution_type` that does not fit is an error; with a named
  distribution the space groups that do not fit are skipped.

`natural_cutoff_mult` : `float` | default = `1.1`.
: Multiplier for covalent radii used to identify molecular bonds. Based on
  [`ase.neighborlist.natural_cutoffs`](https://docs.ase-lib.org/ase/neighborlist.html#ase.neighborlist.natural_cutoffs).
  Usually no change needed.

`stoichiometry` : `list[int]` | default = `[1]`.
: Molecular stoichiometry. `[1]` for a single-component crystal.

  ```{note}
  For multi-component crystals, give one entry per molecule and run
  `crystal_generation` after {doc}`asu_generation`.
  ```

`seed` : `int` | default = the `--seed` value of the run (`42`).
: Random seed of this task. `0` uses a time-based seed.

`lattice_norm_dev` : `float` | default = `0.4`.
: Standard deviation for lattice norm sampling.

`lattice_angle_std` : `float` | default = `8`.
: Standard deviation (degrees) for lattice angle sampling.
