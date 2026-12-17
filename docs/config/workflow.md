# Workflow

Defines which tasks to run and in what order.

```ini
[workflow]
tasks = ['crystal_generation', 'symm_rigid_press', 'dedup', 'maceoff', 'acsf', 'ap_center']
```

`tasks` : `list[str]`.
: Ordered list of task names to execute. See the table below for all
  recognized names.

## Available tasks

```{list-table}
:header-rows: 1
:widths: 28 72

* - Task name
  - Description
* - `crystal_generation`
  - Random crystal structure generation. See {doc}`crystal_generation`. The Genarris 3.x name `generation` still works.
* - `asu_generation`
  - Random asymmetric unit (ASU) generation for multi-component crystals. See {doc}`asu_generation`.
* - `rigid_press`
  - Rigid press geometry optimization (C implementation, fast but may break symmetry)
* - `symm_rigid_press`
  - Symmetry-preserving rigid press geometry optimization
* - `dedup`
  - Duplicate removal via [`pymatgen StructureMatcher`](https://pymatgen.org/pymatgen.analysis.html#pymatgen.analysis.structure_matcher.StructureMatcher).
* - `bfgs_<energy_method>`
  - BFGS geometry optimization with an energy calculator (e.g. `bfgs_maceoff`)
* - `lbfgs_<energy_method>`
  - LBFGS geometry optimization with an energy calculator (e.g. `lbfgs_aims`)
* - `native_<code>`
  - Relaxation by the DFT code itself (`native_aims`, `native_vasp`), in submitted SLURM jobs. See {doc}`optimizers`.
* - `energy_method`
  - Single-point energy with `energy_method` Available: `maceoff`, `uma`, `aimnet`, `aims`, `vasp`, `dftb`.
* - `acsf`
  - Atom-centered symmetry function descriptor evaluation.
* - `uma_emb`
  - UMA embedding descriptor evaluation (GPU).
* - `ap_center`
  - Affinity Propagation clustering + center selection
* - `ap_window`
  - Affinity Propagation clustering + energy-window selection
* - `kmeans_center`
  - K-Means clustering + center selection
* - `kmeans_window`
  - K-Means clustering + energy-window selection
* - `ap_score`, `kmeans_score`
  - Clustering + selection by an energy and density score
* - `window`, `score`
  - Selection from the whole pool, without clustering. See {doc}`selection`.
```

## Task labels

A workflow can run one task type more than once. Give each run a label:
`type@label`, e.g. `dedup@asu` and `dedup@merged`. A label has lower-case
letters, digits and underscores, and each `type@label` appears once.

```ini
[workflow]
tasks = ['asu_generation', 'dedup@asu', 'uma@asu', 'crystal_generation', 'dedup@per_asu']

[dedup]
rmsd_tol     = 0.5

[dedup@per_asu]
group_by_asu = True
```

The label is a name only. It changes three things:

- **Settings.** The task reads `[type]` first, then `[type@label]`. Put the
  values that all runs share in `[type]` and the values of one run in
  `[type@label]`. For a task of two parts, e.g. `ap_center@asu` or
  `bfgs_uma@asu`, `[type@label]` takes the keys of both parts (`n_clusters`
  and `energy_key`; `fmax` and `task_name`).
- **Output.** The task writes `structures/type@label/structures.json` and
  works in `tmp/type@label/`.
- **Command line.** `--until`, `--from`, `--status` and `--set` take the
  name `type@label`.

The label does not change the keys in `xtal.info`: `uma@asu` and `uma@xtal`
both store the energy under `uma`. See [Structure info keys](index.md#structure-info-keys).

Without labels, duplicate task names are auto-indexed (e.g. two `dedup`
entries become `dedup_1` and `dedup_2`, with sections `[dedup_1]` and
`[dedup_2]`).
