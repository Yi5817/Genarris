# ASE Optimizers

To use BFGS or LBFGS, combine the optimizer and energy method in the task name
(e.g. `lbfgs_maceoff`), and configure each in its own section.

---

## `lbfgs`

Wrapper around
[`ase.optimize.LBFGS`](https://docs.ase-lib.org/ase/optimize.html#ase.optimize.LBFGS).

```ini
[lbfgs]
energy_method   = maceoff
fmax            = 0.01
steps           = 500
cell_opt        = True
fix_sym         = True
```

`energy_method` : `str`, optional.
: Ignored; kept for 3.x configs. The calculator settings come from the
  section named by the task name suffix (`[maceoff]` for `lbfgs_maceoff`).

`fmax` : `float`.
: Maximum force convergence criterion in eV/A.

`steps` : `int`.
: Maximum number of optimization steps.

`cell_opt` : `bool`.
: Optimize the unit cell using
  [`FrechetCellFilter`](https://docs.ase-lib.org/ase/filters.html#the-frechetcellfilter-class).

`fix_sym` : `bool`.
: Apply
  [`FixSymmetry`](https://docs.ase-lib.org/ase/constraints.html#the-fixsymmetry-class)
  constraint during optimization.

`skip_bond_check` : `bool` | default = `False`.
: Skip the covalent-bond check after the optimization. Structures whose
  bonding changed are dropped otherwise.

`remove_unconverged` : `bool` | default = `False`.
: Remove the structures whose optimization did not reach `fmax` within
  `steps`. With `False` they stay in the pool, marked `unconverged`.

`struct_path` : `str` | default = `None`.
: `structures.json` to read instead of the previous task's pool. Only the
  first task of the workflow with this optimizer reads it.

---

## `native`

Relaxation of the atoms and the unit cell by the DFT code itself, in
submitted SLURM jobs: tasks `native_aims` and `native_vasp`. The DFT settings
come from the section of the code (`[aims]`, `[vasp]`), the relaxation keys
from `gnrs/energy/presets/<code>/relax.yaml`, and the job settings from
`[slurm]`. See [Submitted jobs](energy.md#submitted-jobs). The energy of the
relaxed structure is stored under the task name (e.g. `native_aims`).

```ini
[native]
skip_bond_check = False
```

`skip_bond_check` : `bool` | default = `False`.
: Skip the covalent-bond check after the relaxation. Structures whose
  bonding changed are dropped otherwise.

`struct_path` : `str` | default = `None`.
: `structures.json` to read instead of the previous task's pool. Only the
  first `native` task of the workflow reads it.

---

## `bfgs`

Wrapper around
[`ase.optimize.BFGS`](https://docs.ase-lib.org/ase/optimize.html#ase.optimize.BFGS).
Same options as `lbfgs`.

```ini
[bfgs]
energy_method   = maceoff
fmax            = 0.01
steps           = 500
cell_opt        = True
fix_sym         = True
```

`energy_method` : `str`, optional.
: Ignored; kept for 3.x configs. The calculator settings come from the
  section named by the task name suffix.

`fmax` : `float`.
: Maximum force convergence criterion in eV/A.

`steps` : `int`.
: Maximum number of optimization steps.

`cell_opt` : `bool`.
: Optimize the unit cell using
  [`FrechetCellFilter`](https://docs.ase-lib.org/ase/filters.html#the-frechetcellfilter-class).

`fix_sym` : `bool`.
: Apply
  [`FixSymmetry`](https://docs.ase-lib.org/ase/constraints.html#the-fixsymmetry-class)
  constraint during optimization.

`skip_bond_check` : `bool` | default = `False`.
: Skip the covalent-bond check after the optimization. Structures whose
  bonding changed are dropped otherwise.

`remove_unconverged` : `bool` | default = `False`.
: Remove the structures whose optimization did not reach `fmax` within
  `steps`. With `False` they stay in the pool, marked `unconverged`.

`struct_path` : `str` | default = `None`.
: `structures.json` to read instead of the previous task's pool. Only the
  first task of the workflow with this optimizer reads it.
