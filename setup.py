from __future__ import annotations

import importlib
import os

from setuptools import Extension, setup
from setuptools.command.build_py import build_py

# Set location of MPI C compiler (mpicc) here:
MPICC = os.environ.get("MPICC", "mpicc")
os.environ.setdefault("CC", MPICC)

# Layout of the cgenarris submodule
CGENARRIS_INCLUDE_DIR = "./gnrs/cgenarris/include"
CGENARRIS_PYTHON_DIR = "./gnrs/cgenarris/python"
SPGLIB_DIR = "./gnrs/cgenarris/third_party/spglib"


# Cgenarris Extension (aka pygenarris)
def get_pygenarris_sources():
    src_spglib = [
        "arithmetic.c",
        "cell.c",
        "delaunay.c",
        "determination.c",
        "hall_symbol.c",
        "kgrid.c",
        "kpoint.c",
        "mathfunc.c",
        "niggli.c",
        "overlap.c",
        "pointgroup.c",
        "primitive.c",
        "refinement.c",
        "sitesym_database.c",
        "site_symmetry.c",
        "spacegroup.c",
        "spin.c",
        "spg_database.c",
        "spglib.c",
        "symmetry.c",
    ]

    src_pygenarris = [
        "algebra.c",
        "check_structure.c",
        "combinatorics.c",
        "crystal_utils.c",
        "lattice_generator.c",
        "lattice_generator_layer.c",
        "molecule_placement.c",
        "molecule_utils.c",
        "pygenarris_mpi.c",
        "pygenarris_mpi_utils.c",
        "randomgen.c",
        "read_input.c",
        "spg_generation.c",
        "asu_generation.c",
        "asu_utils.c",
    ]

    pygenarris_src_dir = "./gnrs/cgenarris/src/"
    spglib_src_dir = SPGLIB_DIR

    if not os.path.exists(pygenarris_src_dir):
        raise SystemExit(
            "Unable to find genarris C extension. Please initialize the cgenarris submodule."
        )

    # Create __init__.py files if missing
    inits = [
        os.path.join(CGENARRIS_PYTHON_DIR, "__init__.py"),
        os.path.join(CGENARRIS_PYTHON_DIR, "..", "__init__.py"),
    ]
    for init in inits:
        if not os.path.isfile(init):
            open(init, "a").close()

    sources = [os.path.join(CGENARRIS_PYTHON_DIR, "pygenarris_mpi.i")]
    sources += [os.path.join(pygenarris_src_dir, src) for src in src_pygenarris]
    sources += [os.path.join(spglib_src_dir, src) for src in src_spglib]

    include = [CGENARRIS_INCLUDE_DIR, pygenarris_src_dir, spglib_src_dir]

    # Get numpy and mpi4py include
    required_mods = ["numpy", "mpi4py"]
    for mod in required_mods:
        try:
            loaded_mod = importlib.import_module(mod)
            include.append(loaded_mod.get_include())
        except ModuleNotFoundError:
            raise SystemExit(
                f"Please install {mod} before installing Genarris!"
            ) from None

    return sources, include


# Rigid_press C Extension (aka rpack)
def get_rigid_press_sources():
    src_rpress = [
        "rigid_press.i",
        "rigid_press.c",
        "symmetrization.c",
        "d_algebra.c",
    ]

    src_spglib = [
        "arithmetic.c",
        "cell.c",
        "delaunay.c",
        "determination.c",
        "hall_symbol.c",
        "kgrid.c",
        "kpoint.c",
        "mathfunc.c",
        "niggli.c",
        "overlap.c",
        "pointgroup.c",
        "primitive.c",
        "refinement.c",
        "sitesym_database.c",
        "site_symmetry.c",
        "spacegroup.c",
        "spin.c",
        "spg_database.c",
        "spglib.c",
        "symmetry.c",
    ]

    rpress_source_dir = os.path.join(CGENARRIS_PYTHON_DIR, "rpack", "rigid_press")
    spglib_src_dir = SPGLIB_DIR

    sources = [os.path.join(rpress_source_dir, src) for src in src_rpress]
    sources += [os.path.join(spglib_src_dir, src) for src in src_spglib]

    include_rpress = [
        rpress_source_dir,
        CGENARRIS_INCLUDE_DIR,
        "./gnrs/cgenarris/src",
        spglib_src_dir,
    ]

    required_mods = ["numpy"]
    for mod in required_mods:
        try:
            loaded_mod = importlib.import_module(mod)
            include_rpress.append(loaded_mod.get_include())
        except ModuleNotFoundError:
            raise SystemExit(
                f"Please install {mod} before installing Genarris!"
            ) from None

    return sources, include_rpress


sources_pygenarris, include_pygenarris = get_pygenarris_sources()
mpi4py_include = importlib.import_module("mpi4py").get_include()
with open("./gnrs/cgenarris/VERSION") as version_file:
    cgenarris_version = version_file.read().strip()
pygenarris_mpi = Extension(
    "gnrs.cgenarris.python._pygenarris_mpi",
    include_dirs=include_pygenarris,
    sources=sources_pygenarris,
    extra_compile_args=["-std=gnu99", "-O3"],
    swig_opts=[
        f"-I{CGENARRIS_PYTHON_DIR}",
        f"-I{CGENARRIS_INCLUDE_DIR}",
        "-I./gnrs/cgenarris/src/",
        f"-I{mpi4py_include}",
    ],
    define_macros=[("CGENARRIS_VERSION", f'"{cgenarris_version}"')],
)

# Add rigid_press extension
sources_rigid_press, include_rigid_press = get_rigid_press_sources()
rigid_press = Extension(
    "gnrs.cgenarris.python.rpack.rigid_press._rigid_press",
    include_dirs=include_rigid_press,
    sources=sources_rigid_press,
    extra_compile_args=["-std=gnu99", "-O3"],
    libraries=["lapack", "blas"],
    swig_opts=[f"-I{CGENARRIS_INCLUDE_DIR}"],
)


class BuildPy(build_py):
    """
    SWIG writes the Python modules of the extensions, so they must exist
    before the Python files are collected.
    """

    def run(self) -> None:
        self.run_command("build_ext")
        super().run()


setup(
    ext_modules=[pygenarris_mpi, rigid_press],
    cmdclass={"build_py": BuildPy},
    zip_safe=False,
)
