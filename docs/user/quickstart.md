# Quick Start

This guide walks you through running your first crystal structure prediction
workflow with Genarris.

## Overview

Genarris uses a [configuration file](https://docs.python.org/3/library/configparser.html)
to control each step of the CSP pipeline. A typical workflow consists of:

1. **Crystal Generation** – Random crystal structures across space groups
2. **Rigid Press** – Geometry optimization to improve close-packed structures
3. **Energy Evaluation** – Compute energies and relax geometries with MLIPs or DFT
4. **Descriptor Computation** – Calculate fingerprints (ACSF)
5. **Clustering & Selection** – Group similar structures and select representatives

## Step 1: Prepare Conformer

Provide conformer geometry in any format supported by
[`ase.io.read()`](https://docs.ase-lib.org/ase/io/io.html#ase.io.read)
(e.g., `.xyz`, `.mol`, `.in`).

## Step 2: Create Configuration File

Create a file named `ui.conf`:

```ini
[master]
name                        = aspirin
molecule_path               = ["aspirin.xyz"]
Z                           = 4
log_level                   = info

[workflow]
tasks                       = ['crystal_generation', 'symm_rigid_press']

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
debug_flag                  = False
maxiter                     = 5000
```

### Key Parameters

| Parameter | Section | Type | Description |
|:----------|:--------|:-----|:------------|
| `name` | `[master]` | `str` | Project name; a label for the user, not used by the tasks |
| `molecule_path` | `[master]` | `list[str]` | Paths to conformer geometry files |
| `Z` | `[master]` | `int` | Number of asymmetric units per unit cell (molecules per cell for one molecule) |
| `tasks` | `[workflow]` | `list[str]` | Ordered list of pipeline tasks to execute |
| `num_structures_per_spg` | `[crystal_generation]` | `int` | Structures to generate per space group |

For the full list of options (generation, rigid press, energy calculators,
clustering, etc.), see the {doc}`/config/index` reference.

:::{note}
`crystal_generation` was named `generation` in Genarris 3.x. Config files that
use `generation` and `[generation]` still work.
:::

## Step 3: Run Genarris

```bash
mpirun -np <num_processes> gnrs -c ui.conf
```

**CLI flags:**

| Flag | Description | Default |
|:-----|:------------|:--------|
| `-c`, `--config` | Path to the configuration file (required) | — |
| `-d`, `--seed` | Random seed of the run: generation, PCA and clustering. The `seed` option of a generation task overrides it for that task | `42` |
| `--restart` | Resume the previous run in the current directory, skipping completed tasks and structures | — |
| `--overwrite` | Start over in a directory that contains a previous run, discarding its progress | — |
| `--until TASK` | Stop after this task of `[workflow] tasks` (its instance id, e.g. `dedup@asu`); resume later with `--restart` | — |
| `--from TASK` | With `--restart`: rerun from this task on; its results and those of every later task are discarded, every task before it must be completed. For branching: `cp -r run run_b; cd run_b; gnrs -c ui.conf --restart --from crystal_generation` | — |
| `--set SECTION.KEY=VALUE` | Override one config setting (`master.z=4`, `window@xtal.energy_window=20`); repeatable. Stored in `restart.json` and applied again by every `--restart`. Addresses `section.key` only; set a nested method key with a dict literal: `--set 'bfgs_uma@asu.uma={"task_name": "omol"}'` | — |
| `--status [TASK]` | Print the task list with the completion state of each task and exit; with `TASK`, exit 0 if it completed, else 1. Needs no MPI | — |
| `--example NAME` | Print a template config (`crystal`, `cocrystal`, `cocrystal_mlip`) and exit; `-c` is not needed | — |

For example, to run on 8 MPI processes with a specific seed:

```bash
mpirun -np 8 gnrs -c ui.conf -d 42
```

:::{tip}
Use as many MPI processes as available CPU cores. For GPU-accelerated energy
calculators, Genarris automatically manages the GPU worker/feeder pattern.
:::

## Step 4: Results

After running, Genarris creates the following directory structure:

```text
working_directory/
├── structures/
│   ├── crystal_generation/
│   │   └── structures.json
│   └── symm_rigid_press/
│       └── structures.json
├── tmp/
│   ├── crystal_generation/
│   └── symm_rigid_press/
├── restart.json
└── Genarris.log
```

Structures are stored as JSON ASE Atoms objects. Load them with:

```python
from ase.io.jsonio import read_json

xtals = read_json("structures/symm_rigid_press/structures.json")
```

## Multi-Component Crystals: Asymmetric Units

For co-crystals, salts and solvates, the `asu_generation` task builds random
asymmetric units (ASUs): small clusters of the molecules that are in contact
but do not overlap. Provide one geometry file per molecule, and give the
copies of each molecule per ASU in `stoichiometry`:

```ini
[master]
name                        = cocrystal
molecule_path               = ["molecule_a.xyz", "molecule_b.xyz"]

[workflow]
tasks                       = ['asu_generation']

[asu_generation]
stoichiometry               = [1, 1]
num_asus                    = 15000
```

Run Genarris as in Step 3. The ASUs are written to
`structures/asu_generation/structures.json` as non-periodic structures. See
{doc}`/config/asu_generation` for all options.

:::{note}
Add `crystal_generation` after `asu_generation` to build crystals from the
ASUs. See {doc}`/config/asu_generation`.
:::

## Restarting an Interrupted Run

Genarris records its progress so that a run killed by a walltime limit or a
node failure can be resumed instead of started over. From the same directory,
rerun the same command with `--restart`:

```bash
mpirun -np <num_processes> gnrs -c ui.conf --restart
```

On startup Genarris lists which tasks are already completed and which task it
resumes from. Progress is kept at two levels:

- **Completed tasks** are recorded in `restart.json`, written when the run
  starts and updated after each task finishes. They are skipped on restart
  and their results in `structures/` are reused.
- **Completed structures** of the task that was running are logged in
  `tmp/<task>/rank_*/*.ckpt` as they finish. On restart only the remaining
  structures are computed. These checkpoints are the only thing a task
  skips: a repeated task (for example an energy evaluation after a
  relaxation) computes every structure again, even if a value from an
  earlier task is already present.

Things that are safe to change between the original run and the restart:

- **Number of MPI processes.** Checkpointed structures are rebalanced across
  the new process count.
- **Settings of tasks that have not completed yet.** The current config file
  takes precedence; every setting that differs from the original run is listed
  at startup. If the settings of the task that was interrupted changed, its
  checkpoints are discarded and it starts from scratch. Settings of a
  *completed* task are frozen, because its results were produced with the old
  values: its own section (for example `[crystal_generation]` once generation
  finished) and the method sections it reads (`[bfgs]` and `[maceoff]` for
  `bfgs_maceoff`, `[ap]` and `[center]` for `ap_center`). Changing their
  values is refused; restore the previous values, or start over with
  `--overwrite`. To run a later task of the same type with other values, put
  them under that task's own id (for example `[bfgs_maceoff_2]`). A setting that only one of the two runs has, for example a
  default added by a newer Genarris release, is listed but does not block.
  `molecule_path` and `z` in `[master]` define the run and can never change
  on a restart. Other `[master]` settings, such as `log_level`, are free.
- **Tasks after the last completed one** in `[workflow] tasks` may be
  changed, removed or added. Inserting, removing or reordering tasks *before*
  a completed one is refused, because completed tasks are matched by their
  position in the list. Adding or removing a task of a type that appears
  more than once renumbers the others (`dedup_1`, `dedup_2`), which counts as
  such a change.
- **The original molecule files.** Genarris works from the copies it made
  under `tmp/molecule/` and recreates them only if they are missing.

If a restart cannot proceed, Genarris stops with a message explaining why
(for example, no `restart.json` in the current directory, the structure file
of the last completed task was deleted, or the task list changed). A checkpoint
line cut short when the job was killed is skipped with a warning and that
structure is recomputed.

A restart keeps the random seed of the original run, so `--seed` has no effect
together with `--restart`. A run started with an older release did not record
its seed; pass the same `--seed` again for it. A restarted run is still not
guaranteed to be bit-for-bit identical to an uninterrupted one, because the
structures are redistributed over the MPI processes.

### Starting over

Running *without* `--restart` in a directory that already contains
`restart.json` is refused, so a finished run cannot be overwritten by accident.
Every run writes this file when it starts, so this also applies after a run
that failed in its first task. Pass `--overwrite` to discard the previous
progress and start fresh:

```bash
mpirun -np <num_processes> gnrs -c ui.conf --overwrite
```

:::{note}
Runs made with older Genarris releases (they keep their restart file at
`tmp/restart.json`) cannot be resumed with this release. Rerun the workflow
with this release, starting over with `--overwrite`.
:::
