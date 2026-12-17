# Energy Calculation

Each energy calculator has its own config section. Available calculators: `maceoff`, `uma`, `aimnet`, `aims`, `vasp`, `dftb`.

---

## `maceoff`

[MACE-OFF](https://github.com/ACEsuit/mace) machine-learned interatomic
potential. Requires GPU.

```ini
[maceoff]
model_size  = large
```

`model_size` : `str` | default = `large`.
: Model size (`small`, `medium`, `large`).

`max_workers_per_gpu` : `int` | default = `1`.
: MPI ranks per node that share one GPU; the other ranks feed them structures.

`dft_mode` : `str` | default = `parallel`.
: `parallel`: every rank evaluates its own structures. `serial`: rank 0
  evaluates all of them.

`energy_settings_path` : `str` | default = `None`.
: Path to a JSON file with extra calculator settings.

---

## `uma`

[UMA](https://github.com/facebookresearch/fairchem) (Universal Model for
Atoms) from Meta FAIR. Requires GPU.

```ini
[uma]
model_name  = uma-s-1p1
task_name   = omc
```

`model_name` : `str` | default = `uma-s-1p1`.
: Pretrained model name. See [fairchem docs](https://fair-chem.github.io/quickstart/).

`task_name` : `str` | default = `omc`.
: The task specifies the level of theory/DFT calculations to emulate. See [fairchem docs](https://fair-chem.github.io/quickstart/#available-tasks).

`inference_settings` : `str` | `dict` | default = `None`.
: Speed and precision settings of fairchem. Either the name of a fairchem
  preset (`multigpu`, `high-precision`, `batch`, `traineval`, `nitro`,
  `default`) or the fields of a fairchem `InferenceSettings`, e.g.
  `{'tf32': True, 'merge_mole': True}`. `None` uses `multigpu` for
  single-point energies and the fairchem `default` for `bfgs_uma` and
  `lbfgs_uma`; a value set here applies to all three.
  `multigpu` is TF32 with merged MOLE experts and a compiled model: the
  fastest for a pool of one composition, energies repeat to a few meV per
  cell. `high-precision` is FP32. See the [fairchem docs](https://facebookresearch.github.io/fairchem/ase-calculator).

`batch_size` : `int` | default = `0`.
: Structures evaluated per forward pass on the GPU. `0` evaluates one
  structure at a time. Other ranks send their structures to the GPU ranks in
  batches of this size. Memory grows with the atoms in a batch (about 7 MB
  per atom for a crystal); a batch that does not fit is split in two and
  retried. Energies differ from `0` by a few meV per cell (TF32 rounding).
  Not used by `bfgs_uma` and `lbfgs_uma`.

`max_workers_per_gpu` : `int` | default = `1`.
: MPI ranks per node that share one GPU; the other ranks feed them structures.

`dft_mode` : `str` | default = `parallel`.
: `parallel`: every rank evaluates its own structures. `serial`: rank 0
  evaluates all of them.

`energy_settings_path` : `str` | default = `None`.
: Path to a JSON file with extra calculator settings.

---

## `aimnet`

[AIMNet2](https://github.com/isayevlab/aimnetcentral) neural network potential.
Requires GPU.

```ini
[aimnet]
model = aimnet2
```

`model` : `str` | default = `aimnet2`.
: AIMNet2 model name or model path.

`max_workers_per_gpu` : `int` | default = `1`.
: MPI ranks per node that share one GPU; the other ranks feed them structures.

`dft_mode` : `str` | default = `parallel`.
: `parallel`: every rank evaluates its own structures. `serial`: rank 0
  evaluates all of them.

`energy_settings_path` : `str` | default = `None`.
: Path to a JSON file with extra calculator settings.

---

## DFT execution modes

DFT calculators (`aims`, `vasp`) support two execution modes via the
`dft_mode` option:

`parallel` (default)
: Every Genarris MPI rank launches its own DFT subprocess.  This is the
  original behavior, suitable when each rank has dedicated cores for its
  DFT job (e.g. via `use_slurm` host pinning).

`serial`
: Structures from **all** ranks are gathered to rank 0 via MPI.  Rank 0
  runs each DFT calculation sequentially, giving the DFT binary the
  full SLURM / MPI allocation (e.g. `srun -n 256 aims.x`).  Results are
  broadcast back so every rank has the computed energies.  This avoids
  nested-MPI conflicts and is recommended when you have relatively few
  structures but need maximum parallelism per DFT job.

  Works with any number of Genarris ranks -- use many ranks for earlier
  steps (generation, clustering) and the same job transitions seamlessly
  into serial DFT when that task is reached.

:::{dropdown} SLURM script + config for ``dft_mode = serial`` (recommended)
:icon: terminal

```bash
#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=64
#SBATCH --ntasks=256
#SBATCH --time=48:00:00

# 256 ranks for generation/clustering/descriptor steps.
# During DFT tasks, all structures are gathered to rank 0, which
# calls "srun -n 256 aims.x" for each structure one at a time.
mpirun -np 256 gnrs -c ui.conf
```

```ini
[aims]
command               = /path/to/aims.x
species_dir           = /path/to/species_defaults/defaults_2020/light
energy_settings_path  = ./aims_settings.json
num_cores             = 256
mpi_launcher          = srun
dft_mode              = serial
```

With this setup, during DFT steps rank 0 calls
`srun -n 256 /path/to/aims.x` for each structure sequentially.
Other Genarris ranks wait at the MPI gather/broadcast.  `num_cores`
can be set independently of the Genarris rank count -- e.g. 128 Genarris
ranks for generation but `num_cores = 256` to give each DFT job more
cores than Genarris ranks.
:::

:::{dropdown} SLURM script + config for ``dft_mode = parallel``
:icon: terminal

```bash
#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=64
#SBATCH --ntasks=256
#SBATCH --time=48:00:00

# 4 Genarris ranks, each launches its own DFT subprocess with 64 cores.
# Total: 4 parallel DFT jobs * 64 cores = 256 cores.
mpirun -np 4 gnrs -c ui.conf
```

```ini
[aims]
command               = /path/to/aims.x
species_dir           = /path/to/species_defaults/defaults_2020/light
energy_settings_path  = ./aims_settings.json
num_cores             = 64
mpi_launcher          = mpirun
dft_mode              = parallel
use_slurm             = True
```

Each rank runs its own DFT subprocess pinned to a specific SLURM host.
Use this when you have many structures and want parallel DFT jobs.
:::

---

## `aims`

[FHI-aims](https://fhi-aims.org/) all-electron DFT via the ASE calculator.

```ini
[aims]
command               = /path/to/aims.x
species_dir           = /path/to/species_defaults/defaults_2020/light
energy_settings_path  = ./aims_settings.json
num_cores             = 128
mpi_launcher          = mpirun
dft_mode              = parallel
use_slurm             = False
```

`command` : `str`.
: Path to the FHI-aims binary. Do **not** include `mpirun`/`srun` here;
  the MPI launcher is controlled by `mpi_launcher`.

`species_dir` : `str`.
: Path to the FHI-aims `species_defaults` directory.

`xc` : `str` | default = `None`.
: Functional with shipped `control.in` settings: `pbe`. The file is
  `gnrs/energy/presets/aims/xc/pbe.yaml`.

`dispersion` : `str` | default = `None`.
: Dispersion correction added to the settings: `d3` (D3 with zero damping)
  or `mbd` (many-body dispersion). The files are in
  `gnrs/energy/presets/aims/dispersion/`.

`k_length` : `int` | default = `25`.
: Sets the k grid of each crystal: `ceil(k_length / a)` points along a lattice
  vector of length `a` in Angstrom. Use `25` with light and `30` with tight
  species defaults. It has no effect when the settings contain `k_grid`.
  `bfgs_aims` and `lbfgs_aims` set the grid the same way, from the cell
  before the relaxation.

`energy_settings_path` : `str` | default = `None`.
: Path to a JSON file with FHI-aims settings
  (passed to [`ase.calculators.aims.Aims`](https://docs.ase-lib.org/ase/calculators/FHI-aims.html)).
  Its keys override the shipped settings of `xc` and `dispersion`. Give
  `xc`, this file, or both.

:::{dropdown} Example `aims_settings.json`
:icon: file-code

```json
{
  "spin": "none",
  "relativistic": "atomic_zora scalar",
  "charge": 0,
  "occupation_type": "gaussian 0.01",
  "mixer": "pulay",
  "n_max_pulay": 8,
  "charge_mix_param": 0.2,
  "sc_accuracy_etot": 1e-06,
  "sc_accuracy_rho": 1e-05,
  "sc_accuracy_forces": 0.0001,
  "sc_accuracy_eev": 0.001,
  "sc_iter_limit": 10000,
  "KS_method": "parallel",
  "empty_states": 6,
  "basis_threshold": 1e-05,
  "many_body_dispersion": " ",
  "compute_forces": ".true."
}
```
:::

`num_cores` : `int`.
: CPU cores per DFT process. Required when `mpi_launcher` is not `none`.

`mpi_launcher` : `str` | default = `mpirun`.
: MPI launcher to use for DFT runs. One of:
  - `mpirun` -- launch with `mpirun -np {num_cores}`.
  - `srun` -- launch with `srun -n {num_cores}`.
  - `ibrun` -- launch with `ibrun`.
  - `none` -- run the binary directly with no MPI wrapper. Use this when
    the job is already running inside an MPI allocation (e.g. the SLURM
    job script already uses `srun`).

`dft_mode` : `str` | default = `parallel`.
: DFT execution mode. One of:
  - `parallel` -- every Genarris MPI rank runs its own DFT subprocess
    (original behavior).
  - `serial` -- structures are gathered to rank 0, which runs DFT
    sequentially.  Results are broadcast back.  The DFT binary gets the
    full allocation.  Works with any number of Genarris ranks (e.g.
    `mpirun -np 128 gnrs ...` for generation, then serial DFT).

`use_slurm` : `bool` | default = `False`.
: When `mpi_launcher` is `mpirun` and `dft_mode` is `parallel`, parse
  SLURM node list and pin each rank to a specific host. Ignored when
  `mpi_launcher` is `srun` or `none`, or when `dft_mode` is `serial`.

`submit` : `bool` | default = `False`.
: Submit the calculations as SLURM jobs instead of running them inside the
  Genarris job. See [Submitted jobs](#submitted-jobs).

---

## Submitted jobs

With `submit = True` in `[aims]` or `[vasp]`, and always for `native_aims` and
`native_vasp`, Genarris does not
run the DFT code itself. It writes the input files of every structure to
`tmp/<task>/<structure>/`, submits one SLURM job per
structure, or one job array with `[slurm] job_array = True` (through [submitit](https://github.com/facebookincubator/submitit)),
prints the first job id and stops. Run `gnrs` again with `--restart` when the jobs
have ended: it reads the results and continues with the next task. If some
jobs still run, it reports how many and stops again. A structure whose job
failed is removed from the pool with a warning.

Each job runs `mpi_launcher -np num_cores command` in the folder of its
structure. The job scripts and logs are in `tmp/<task>/slurm/`. If no job
gave a result (e.g. a wrong `command`), the next `--restart` submits the jobs
again.

```ini
[aims]
command        = /path/to/aims.x
species_dir    = /path/to/species_defaults/defaults_2020/light
xc             = pbe
dispersion     = mbd
num_cores      = 64
submit         = True

[slurm]
partition      = compute
nodes          = 1
tasks_per_node = 64
time           = 2-00:00:00
setup          = ["module load intel", "module load intelmpi", "ulimit -s unlimited"]
```

`partition` : `str` | default = `None`.
: SLURM partition. `None` uses the default partition of the cluster.

`nodes` : `int` | default = `1`.
: Nodes of each job.

`tasks_per_node` : `int` | default = `None`.
: MPI tasks per node of each job. Set it to match `num_cores`.

`time` : `str`.
: Wall time limit of each job, in a format `sbatch --time` accepts
  (e.g. `2-00:00:00`, or minutes as `120`). Required when a task submits jobs.

`setup` : `list[str]` | default = `None`.
: Shell lines that run in the job before the DFT command, e.g.
  `module load` lines.

`job_array` : `bool` | default = `False`.
: `False` submits one job per structure, with one `sbatch` call each. `True`
  submits all structures as one job array with one `sbatch` call. The cluster
  limits the size of a job array (`MaxArraySize`) and the number of submitted
  jobs per user.

`max_running` : `int` | default = `None`.
: With `job_array = True`: largest number of array jobs that run at the same
  time. `None` uses the submitit default of 256.

Other keys in `[slurm]` go to `sbatch` through submitit, e.g. `account`,
`qos`, `mem`, `constraint`.

---

## `vasp`

[VASP](https://www.vasp.at/) plane-wave DFT. There are two ways to write the
inputs:

- With `xc`: the [atomate2](https://materialsproject.github.io/atomate2/)
  input sets write INCAR, KPOINTS, POSCAR and POTCAR from the shipped INCAR
  tags (the OMC25 settings). Install atomate2 with `pip install -e .[vasp]`
  and set `PMG_VASP_PSP_DIR` to the POTCAR folder
  (see the [pymatgen POTCAR setup](https://pymatgen.org/installation.html#potcar-setup)).
  `submit = True` and `native_vasp` need this way.
- Without `xc` (3.x): the ASE calculator writes the inputs from
  `energy_settings_path`. `bfgs_vasp` and `lbfgs_vasp` need this way.

```ini
[vasp]
command               = /path/to/vasp_std
xc                    = pbe
dispersion            = d3
num_cores             = 64
mpi_launcher          = mpirun
submit                = True
```

`command` : `str`.
: Path to the VASP binary. Do **not** include `mpirun`/`srun` here;
  the MPI launcher is controlled by `mpi_launcher`.

`xc` : `str` | default = `None`.
: Functional with shipped INCAR tags: `pbe`. The file is
  `gnrs/energy/presets/vasp/xc/pbe.yaml`.

`dispersion` : `str` | default = `None`.
: Dispersion correction added to the tags: `d3` (D3 with zero damping,
  `IVDW = 11`). Used with `xc`.

`potcar_functional` : `str` | default = `PBE_54_W_HASH`.
: POTCAR set, a name pymatgen knows (e.g. `PBE_54`). Used with `xc`.

`submit` : `bool` | default = `False`.
: Submit the calculations as SLURM jobs instead of running them inside the
  Genarris job. See [Submitted jobs](#submitted-jobs).

`energy_settings_path` : `str` | default = `None`.
: Path to a JSON file with VASP settings. With `xc`: INCAR tags that
  override the shipped ones (e.g. `{"ENCUT": 600}`). Without `xc`: keywords of
  [`ase.calculators.vasp.Vasp`](https://docs.ase-lib.org/ase/calculators/vasp.html#id2).

`num_cores` : `int`.
: CPU cores per DFT process. Required when `mpi_launcher` is not `none`.

`mpi_launcher` : `str` | default = `mpirun`.
: MPI launcher for DFT runs. One of `mpirun`, `srun`, `ibrun`, or `none`.
  See the `aims` section above for details.

`dft_mode` : `str` | default = `parallel`.
: DFT execution mode (`serial` or `parallel`).
  See the `aims` section above for details.

`use_slurm` : `bool` | default = `False`.
: When `mpi_launcher` is `mpirun` and `dft_mode` is `parallel`, pin
  each rank to a SLURM host. Ignored for `srun`, `none`, or `serial`.

---

## `dftb`

[DFTB+](https://dftbplus.org/) density functional tight-binding via the ASE
calculator.

```ini
[dftb]
command               = dftb+ > dftb.out
sk_files              = ./3ob-3-1/
energy_settings_path  = ./dftb_settings.json
```

`command` : `str`.
: Shell command to run DFTB+.

`sk_files` : `str`.
: Path to the Slater-Koster parameter files.

`energy_settings_path` : `str`.
: Path to a JSON file with DFTB+ settings
  (passed to [`ase.calculators.dftb.Dftb`](https://docs.ase-lib.org/ase/calculators/dftb.html#dftb-calculator-class)).

`dft_mode` : `str` | default = `parallel`.
: DFT execution mode (`serial` or `parallel`). See the `aims` section above.

:::{dropdown} Example `dftb_settings.json`
:icon: file-code

```json
{
    "Hamiltonian_MaxAngularMomentum_": "",
    "Hamiltonian_MaxAngularMomentum_C": "\"p\"",
    "Hamiltonian_MaxAngularMomentum_H": "\"s\"",
    "Hamiltonian_MaxAngularMomentum_O": "\"p\"",
    "Hamiltonian_MaxAngularMomentum_N": "\"p\"",
    "Hamiltonian_SCC": "Yes",
    "Hamiltonian_ThirdOrderFull": "Yes",
    "kpts": "[3, 3, 3, 'gamma']",
    "Hamiltonian_HubbardDerivs_": "",
    "Hamiltonian_HubbardDerivs_C": "-0.1492",
    "Hamiltonian_HubbardDerivs_H": "-0.1857",
    "Hamiltonian_HubbardDerivs_O": "-0.1575",
    "Hamiltonian_HubbardDerivs_N": "-0.1535",
    "Hamiltonian_HCorrection_": "Damping",
    "Hamiltonian_HCorrection_Exponent": "4.000",
    "Hamiltonian_Dispersion_": "DftD3",
    "Hamiltonian_Dispersion_Damping_": "BeckeJohnson",
    "Hamiltonian_Dispersion_Damping_a1": "0.746",
    "Hamiltonian_Dispersion_Damping_a2": "4.191",
    "Hamiltonian_Dispersion_s6": "1.0",
    "Hamiltonian_Dispersion_s8": "3.209"
}
```
:::
