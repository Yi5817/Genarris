# Config Reference

Genarris loads settings from an INI (`.conf` / `.ini`), JSON, or YAML file.
Each section maps to a task or module in the workflow. Options not specified
by the user fall back to the defaults in `gnrs/parser/defaults.yaml`.

## Full Example

A complete end-to-end pipeline: generate structures, optimize with
symmetry-preserving rigid press, deduplicate, evaluate energies with
MACE-OFF, compute ACSF descriptors, cluster via Affinity Propagation and
select representatives, relax with BFGS + MACE-OFF, and deduplicate again.

:::{dropdown} `ui.conf`
:icon: file-code
:open:

```ini
[master]
name                        = aspirin
molecule_path               = ["aspirin.xyz"]
Z                           = 4
log_level                   = info

[workflow]
tasks                       = ['crystal_generation', 'symm_rigid_press', 'dedup', 'maceoff', 'acsf', 'ap_center', 'bfgs_maceoff', 'dedup']

[crystal_generation]
num_structures_per_spg      = 4000
sr                          = 0.95
max_attempts_per_spg        = 100000000
tol                         = 0.1
ucv_mean                    = predict
ucv_mult                    = 1.5
max_attempts_per_volume     = 10000000
spg_distribution_type       = standard
natural_cutoff_mult         = 1.2

[symm_rigid_press]
sr                          = 0.85
method                      = BFGS
tol                         = 0.01
natural_cutoff_mult         = 1.2

[dedup]
stol                        = 0.5
ltol                        = 0.5
angle_tol                   = 10

[dedup_2]
stol                        = 0.3
ltol                        = 0.2
angle_tol                   = 10
energy_key                  = maceoff
group_by_spg                = False

[maceoff]
model_size                  = large

[acsf]
r_cut                       = 8.0
g2_params                   = [[1, 1], [1, 2], [1, 3]]
g4_params                   = [[1, 1, 1], [1, 2, 1], [1, 1, -1]]
pca                         = True
n_components                = 0.98

[ap]
feature_name                = acsf_pca
n_clusters                  = 0.1
clusters_tol                = 0.05

[bfgs]
energy_method               = maceoff
fmax                        = 0.01
steps                       = 1000
cell_opt                    = True
fix_sym                     = True
```

:::

## Templates

`gnrs --example NAME` prints a complete config. Save it, change the lines
marked `; <<< edit`, and run it:

```bash
gnrs --example cocrystal > ui.conf
```

```{list-table}
:header-rows: 1
:widths: 25 75

* - Name
  - Workflow
* - `crystal`
  - One molecule: crystal generation and rigid press.
* - `cocrystal`
  - Two molecules (co-crystal, salt, Z' = 2), the workflow of the
    [Genarris 4.0 paper](https://doi.org/10.26434/chemrxiv.15005842):
    ASU generation and selection with FHI-aims, crystals of each selected
    ASU, selection and relaxation with UMA, final relaxation with FHI-aims.
* - `cocrystal_mlip`
  - The same workflow with UMA in place of every FHI-aims step.
```

:::{dropdown} `gnrs --example cocrystal`
:icon: file-code

```{literalinclude} ../../gnrs/parser/examples/cocrystal.conf
:language: ini
```

:::

## Structure info keys

Every task stores its result in the `info` dictionary of each structure, and
`structures.json` keeps it. Keys such as `energy_key`, `cluster_key` and
`feature_name` take these names. A task label does not change the name.

```{list-table}
:header-rows: 1
:widths: 28 22 50

* - Key
  - Written by
  - Value
* - `spg`
  - `crystal_generation`
  - Space group number of the generated crystal.
* - `asu`
  - `crystal_generation` after `asu_generation`
  - Name of the ASU the crystal was built from. `group_by_asu` reads it.
* - `<energy_method>`, e.g. `uma`, `aims`
  - Energy task
  - Energy in eV of the whole structure (the unit cell of a crystal).
* - `<optimizer>_<energy_method>`, e.g. `bfgs_uma`, `native_aims`
  - Optimization task
  - Energy in eV of the relaxed structure.
* - `<optimizer>`, e.g. `bfgs`, `symm_rigid_press`
  - Optimization task
  - `converged` or `unconverged`.
* - `<optimizer>_bonds_intact`
  - Optimization task without `skip_bond_check`
  - `True` if the covalent bonds did not change. Structures with `False`
    are removed by the task.
* - `acsf`, `acsf_pca`
  - `acsf`
  - Descriptor vector. With `pca = True` only `acsf_pca` is kept. The
    clustering task removes the vector it used.
* - `uma_emb`, `uma_emb_pca`
  - `uma_emb`
  - Descriptor vector, as for `acsf`.
* - `ap`, `kmeans`
  - Clustering task
  - Cluster label, e.g. `12`; the cluster centre has `12_center`.
```

`energy_window` in `[window]` is in kJ/mol and is compared with the energy
divided by `z` (see {doc}`selection`).

## SLURM Job Scripts for DFT

To use DFT (FHI-aims / VASP), add the corresponding section to your
config.  See {doc}`energy` for all DFT options and `dft_mode` details.

## Sections

```{toctree}
:maxdepth: 1

master
workflow
crystal_generation
asu_generation
rigidpress
dedup
energy
optimizers
descriptor
clustering
selection
experimental
```
