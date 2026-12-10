<h1 align="center"> Genarris </h1>

<p align="center">
  <img width="500" src="assets/Genarris_logo.png" alt="Genarris Logo">
</p>

<p align="center">
  <a href="https://github.com/Yi5817/Genarris/releases"><img src="https://img.shields.io/github/v/release/Yi5817/Genarris?filter=gnrs-*&display_name=release&label=version&color=green" alt="Version"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+"></a>
  <a href="https://github.com/Yi5817/Genarris/actions/workflows/lint.yml"><img src="https://github.com/Yi5817/Genarris/actions/workflows/lint.yml/badge.svg" alt="Code Style"></a>
  <a href="https://yi5817.github.io/Genarris/"><img src="https://github.com/Yi5817/Genarris/actions/workflows/docs.yml/badge.svg" alt="Documentation"></a>
  <a href="https://doi.org/10.1021/acs.jctc.5c01080"><img src="https://img.shields.io/badge/DOI-10.1021%2Facs.jctc.5c01080-blue" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-blue" alt="License"></a>
</p>


Genarris `gnrs` is a random molecular crystal structure generator and a computational workflow for molecular crystal structure prediction (CSP).

## Installation

Clone the repository:

  ```bash
  git clone https://github.com/Yi5817/Genarris.git
  cd Genarris
  git submodule update --init --recursive
  ```

Create and activate the virtual enviornment using your favorite venv tool:

```bash
python3 -m venv gnrs_env
source gnrs_env/bin/activate
```

Or with [uv](https://docs.astral.sh/uv/)

```bash
uv venv --seed --python 3.11 gnrs_env
source gnrs_env/bin/activate
```

### Install Build Dependencies

Install build dependencies, PyTorch, and `mpi4py` with the correct MPI compiler **before** installing the package:

```bash
pip install "setuptools>=61.0" "setuptools-scm>=8" wheel "swig>=4.1,<4.5" "numpy>=2.0,<2.5"
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
MPICC=$(which mpicc) pip install mpi4py --no-binary mpi4py
```

> [!NOTE]
> On high-performance computing machine, C MPI compiler may differ. Please refer to the [mpi4py documentation](https://mpi4py.readthedocs.io/en/stable/install.html) or contact the system administrator.

### Install `gnrs` using pip

   ```bash
   pip install -e . --no-build-isolation
   ```

   > [!NOTE]
   > `mpicc` is used to build the C extensions. To use a specific MPI compiler, modify the `MPICC` variable in [`setup.py`](./setup.py).
   >
   > `rigid_press` extension links against BLAS and LAPACK (`-llapack -lblas` by default). On HPC systems where library names differ (e.g., [TACC Vista](https://docs.tacc.utexas.edu/hpc/vista/#compiler-examples)), edit the `libraries` and `library_dirs` fields of the `rigid_press` extension in [`setup.py`](./setup.py).
   >
   > See the [installation guide](https://yi5817.github.io/Genarris/user/install) for more details.

### Optional Energy Calculators

Genarris supports various energy calculators through the [ASE Calculator](https://ase-lib.org/). These enable energy evaluation and geometry relaxation with machine learning interatomic potentials (MLIPs), force field/semi-empirical methods, and DFT packages.

> [!TIP]
> You can implement additional calculators under [`gnrs/energy/`](./gnrs/energy/).

| Calculator | Type | Install |
|------------|------|---------|
| [UMA](https://github.com/facebookresearch/fairchem) | MLIP | `pip install -e .[fairchem]` |
| [MACE-OFF](https://github.com/ACEsuit/mace) | MLIP | `pip install -e .[mace]` |
| [AIMNet2](https://github.com/isayevlab/aimnetcentral) | MLIP | `pip install git+https://github.com/isayevlab/aimnetcentral.git` |
| [DFTB+](https://dftbplus.org/) | Semi-Empirical | — |
| [FHI-aims](https://fhi-aims.org/) | DFT | — |
| [VASP](https://www.vasp.at/) | DFT | `pip install -e .[vasp]` for the shipped input sets |

> :warning: To access gated UMA models, you need to get a HuggingFace account and request access to the [UMA model repository](https://huggingface.co/facebook/UMA).

### Updating

`git pull` alone does **not** sync submodules. To update an existing clone, run:

```bash
git pull
git submodule sync --recursive
git submodule update --init --recursive
```

`sync` is only required when `.gitmodules` changes (URL, branch, or path), but running it every time is harmless.

## Quick Start

Genarris uses a [configuration file](https://docs.python.org/3/library/configparser.html) to control crystal structure generation and selection.

### Basic Workflow

1. **Create a configuration file** `ui.conf`

   Here's an example with key parameters for `crystal_generation` and `symm_rigid_press` steps:

   ```ini
   [master]
   name                        =
   molecule_path               = [""]
   Z                           =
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
   sr                           = 0.85
   method                       = BFGS
   tol                          = 0.01
   natural_cutoff_mult          = 1.2
   debug_flag                   = False
   maxiter                      = 5000
   ```
2. **Prepare your input molecule geometry file** (any format supported by [`ase.io.read()`](https://docs.ase-lib.org/ase/io/io.html#ase.io.read))
3. **Run Genarris with MPI parallelization**:

   ```bash
   mpirun -np <num_processes> gnrs --config <config_file>
   ```

   For example, to run with 8 processes:
   ```bash
   mpirun -np 8 gnrs --config ui.conf
   ```

> [!NOTE]
> `crystal_generation` was named `generation` in Genarris 3.x. Config files that use `generation` and `[generation]` still work.

### Multi-Component Crystals: Asymmetric Units

For co-crystals, salts and solvates, the `asu_generation` task builds random asymmetric units (ASUs): small clusters of the molecules that are in contact but do not overlap.

1. **Prepare one geometry file per molecule.**
2. **Create a configuration file.** `stoichiometry` gives the copies of each molecule per ASU, in the order of `molecule_path`:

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
3. **Run Genarris** as above. The ASUs are written to `structures/asu_generation/structures.json`.

See the [ASU generation reference](https://yi5817.github.io/Genarris/config/asu_generation.html) for all options, and for crystal generation from the ASUs.

## Citation

If you use Genarris, please cite:

> Chen, X., Yang, Y., Huang, J., Wu, X., & Marom, N.
> Structure Prediction of Multi-Component Molecular Crystals with Genarris 4.0.
> *ChemRxiv* (2026). https://doi.org/10.26434/chemrxiv.15005842/v1

```bibtex
@article{genarrisv4,
  title   = {Structure Prediction of Multi-Component Molecular Crystals with Genarris 4.0},
  author  = {Chen, Xuyan and Yang, Yi and Huang, Jiayi and Wu, Xinyu and Marom, Noa},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15005842/v1}
}
```

> Yang, Y., Tom, R., Wui, J. A., Moussa, J. E., & Marom, N.
> Genarris 3.0: Generating Close-Packed Molecular Crystal Structures with Rigid Press.
> *J. Chem. Theory Comput.*, **21**, 11318–11332 (2025).

```bibtex
@article{genarrisv3,
  title     = {Genarris 3.0: Generating Close-Packed Molecular Crystal Structures with Rigid Press},
  author    = {Yang, Yi and Tom, Rithwik and Wui, Jose AGL and Moussa, Jonathan E and Marom, Noa},
  journal   = {J. Chem. Theory Comput.},
  volume    = {21},
  number    = {21},
  pages     = {11318--11332},
  year      = {2025},
  publisher = {ACS Publications}
}
```

For the full list of related papers, see the [Citation](https://yi5817.github.io/Genarris/about/citation.html) page.

## Applications

Genarris has been applied to a wide range of molecular crystal studies:

| Project | Description | Links |
|---------|-------------|-------|
| **FastCSP** | Accelerated Molecular Crystal Structure Prediction with Universal Model for Atoms | [![arXiv](https://img.shields.io/badge/arXiv-2508.02641-b31b1b)](https://arxiv.org/abs/2508.02641) [![Code](https://img.shields.io/badge/Code-fairchem-blue)](https://github.com/facebookresearch/fairchem) |
| **OMC25** | Open Molecular Crystals 2025 — 27M+ molecular crystal structures for training ML interatomic potentials | [![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41597--026--06628--2-blue)](https://doi.org/10.1038/s41597-026-06628-2) [![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/facebook/OMC25) |

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Feedback and Support

We would appreciate it if you could share any feedback about performance and improvements.

## LICENSE

Genarris is available under the [BSD-3-Clause License](LICENSE).
