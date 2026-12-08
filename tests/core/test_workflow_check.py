"""
``check_workflow``: key table, types, required keys, files, GPU, rank count
and the state walk over the task list. Pure functions, no MPI.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnrs.core.registry import WorkflowError, check_workflow, gpu_tasks

DATA = Path(__file__).parents[1] / "data"
MOL1 = str(DATA / "BEDQAG_mol1.xyz")
MOL2 = str(DATA / "BEDQAG_mol2.xyz")


def config(
    tasks: list[str],
    molecules: tuple[str, ...] = (MOL1,),
    z: int | None = 2,
    sections: dict | None = None,
) -> dict:
    cfg = {
        "master": {"molecule_path": list(molecules), "z": z},
        "workflow": {"tasks": tasks},
        "crystal_generation": {"num_structures_per_spg": 1},
        "asu_generation": {"stoichiometry": [1, 1], "num_asus": 5},
    }
    for section, options in (sections or {}).items():
        cfg.setdefault(section, {}).update(options)
    return cfg


def error(cfg: dict, **kwargs: object) -> str:
    with pytest.raises(WorkflowError) as excinfo:
        check_workflow(cfg, **kwargs)
    return str(excinfo.value)


def test_valid_workflow_returns_specs_kinds_and_no_warnings() -> None:
    cfg = config(["crystal_generation", "symm_rigid_press", "dedup@a"])
    specs, kinds, warnings = check_workflow(cfg, size=2)
    assert [spec.instance_id for spec in specs] == cfg["workflow"]["tasks"]
    assert kinds == ["crystal", "crystal", "crystal"]
    assert warnings == []


def test_defaults_are_filled_into_read_sections_and_base_of_instances() -> None:
    cfg = config(["crystal_generation", "dedup@asu"], sections={"dedup@asu": {}})
    check_workflow(cfg)
    assert cfg["dedup"]["stol"] == 0.5
    assert cfg["dedup@asu"] == {}
    assert cfg["crystal_generation"]["sr"] == 0.95
    assert cfg["master"]["log_level"] == "info"
    assert "ap" not in cfg


def test_unknown_key_is_an_error_with_suggestion() -> None:
    cfg = config(
        ["crystal_generation"],
        sections={"crystal_generation": {"num_structure_per_spg": 1}},
    )
    assert error(cfg) == (
        "[crystal_generation] num_structure_per_spg is not an option. "
        "Did you mean num_structures_per_spg?"
    )


def test_instance_section_is_checked_against_its_base_and_nested_tables() -> None:
    cfg = config(
        ["crystal_generation", "dedup@asu"], sections={"dedup@asu": {"stoll": 0.1}}
    )
    assert error(cfg) == "[dedup@asu] stoll is not an option. Did you mean stol?"
    cfg = config(
        ["crystal_generation", "acsf", "ap_center@x"],
        sections={
            "acsf": {"r_cut": 6.0},
            "ap": {"feature_name": "acsf", "n_clusters": 2},
            "center": {"cluster_name": "ap"},
            "ap_center@x": {"ap": {"n_cluster": 3}},
        },
    )
    assert (
        error(cfg)
        == "[ap_center@x] ap.n_cluster is not an option. Did you mean n_clusters?"
    )
    cfg["ap_center@x"] = {"ap": {"n_clusters": 3}, "damping": 0.7}
    check_workflow(cfg)


def test_open_section_accepts_extra_keys() -> None:
    cfg = config(
        ["crystal_generation", "aims"],
        sections={"aims": {"command": "aims.x", "species_dir": "/sd", "xc": "pbe"}},
    )
    check_workflow(cfg)


def test_unknown_section_warns() -> None:
    cfg = config(["crystal_generation"], sections={"crystal_generatoin": {}})
    _, _, warnings = check_workflow(cfg)
    assert warnings == [
        "[crystal_generatoin] is not a section Genarris reads. "
        "Did you mean [crystal_generation]?"
    ]


def test_wrong_type_is_an_error() -> None:
    cfg = config(["crystal_generation"])
    cfg["master"]["z"] = "4 ; molecules per cell"
    assert error(cfg) == (
        "[master] z must be an int, got '4 ; molecules per cell' (str)."
    )
    cfg = config(["crystal_generation"], sections={"crystal_generation": {"sr": True}})
    assert error(cfg) == "[crystal_generation] sr must be a float, got True (bool)."
    cfg = config(["crystal_generation"], sections={"crystal_generation": {"sr": 1}})
    check_workflow(cfg)  # int for float
    cfg = config(
        ["crystal_generation"], sections={"crystal_generation": {"ucv_mean": 500}}
    )
    check_workflow(cfg)  # str or float


def test_required_key_missing_is_an_error() -> None:
    cfg = config(["crystal_generation"])
    del cfg["crystal_generation"]["num_structures_per_spg"]
    assert error(cfg) == "[crystal_generation] num_structures_per_spg is required."
    cfg = config(["asu_generation"], molecules=(MOL1, MOL2), z=None)
    del cfg["asu_generation"]["stoichiometry"]
    assert error(cfg) == "[asu_generation] stoichiometry is required."
    cfg = config(["crystal_generation", "ap_center"], sections={"ap": {}})
    assert error(cfg) == "[ap] feature_name is required."


def test_molecule_path_must_be_a_list_of_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config(["crystal_generation"])
    cfg["master"]["molecule_path"] = MOL1
    assert error(cfg) == (
        '[master] molecule_path must be a list of file paths, e.g. ["aspirin.xyz"].'
    )
    del cfg["master"]["molecule_path"]
    assert error(cfg) == "[master] molecule_path is required."
    monkeypatch.chdir(tmp_path)
    cfg["master"]["molecule_path"] = ["asprin.xyz"]
    assert error(cfg) == (
        f"[master] molecule_path: file not found: asprin.xyz (relative to {tmp_path})."
    )
    check_workflow(cfg, restart=True)  # the run's own copies are used


def test_experimental_structure_path_is_checked(tmp_path: Path) -> None:
    cfg = config(["crystal_generation"], sections={"experimental_structure": {}})
    assert error(cfg) == "[experimental_structure] path is required."
    missing = tmp_path / "exp.cif"
    cfg["experimental_structure"]["path"] = str(missing)
    assert error(cfg) == f"[experimental_structure] path: file not found: {missing}."
    cfg["experimental_structure"]["path"] = MOL1
    check_workflow(cfg)


def test_gpu_tasks_lists_the_tasks_that_need_a_gpu() -> None:
    cfg = config(["crystal_generation", "uma@asu", "bfgs_maceoff", "symm_rigid_press"])
    cfg["bfgs"] = {
        "energy_method": "maceoff",
        "fmax": 0.1,
        "steps": 1,
        "fix_sym": True,
        "cell_opt": True,
    }
    specs, _, _ = check_workflow(cfg)
    assert gpu_tasks(cfg, specs) == ["uma@asu", "bfgs_maceoff"]
    cfg["symm_rigid_press"]["batch_size"] = 100
    assert gpu_tasks(cfg, specs)[-1] == "symm_rigid_press"


def test_one_rank_with_a_generation_task_warns() -> None:
    cfg = config(["crystal_generation"])
    assert check_workflow(cfg, size=1)[2] == [
        "Running on 1 MPI process. Use mpirun -np N for a real run."
    ]
    assert check_workflow(cfg, size=2)[2] == []
    cfg = config(["rigid_press"], sections={"rigid_press": {"struct_path": "in.json"}})
    assert check_workflow(cfg, size=1)[2] == []


def test_first_task_must_make_a_pool() -> None:
    cfg = config(["dedup", "crystal_generation"])
    assert error(cfg) == (
        "[workflow] tasks must start with crystal_generation or asu_generation, "
        "got 'dedup'."
    )
    cfg = config(["rigid_press"], sections={"rigid_press": {"struct_path": "in.json"}})
    assert check_workflow(cfg)[1] == ["crystal"]


def test_generation_tasks_set_the_pool_kind() -> None:
    cfg = config(["asu_generation", "crystal_generation", "dedup"], (MOL1, MOL2))
    cfg["crystal_generation"]["stoichiometry"] = [1, 1]
    assert check_workflow(cfg)[1] == ["asu", "crystal", "crystal"]
    cfg = config(["crystal_generation", "crystal_generation"])
    assert error(cfg) == (
        "crystal_generation_2 (task 2) cannot generate crystals from a crystal "
        "pool. Put it first or after asu_generation."
    )


def test_rigid_press_needs_crystals() -> None:
    cfg = config(["asu_generation", "symm_rigid_press"], (MOL1, MOL2), z=None)
    assert error(cfg) == (
        "symm_rigid_press (task 2) needs crystals, but the pool holds ASUs from "
        "asu_generation. Move it after crystal_generation."
    )


def test_group_by_asu_needs_crystals_from_asus() -> None:
    sections = {"dedup@per_asu": {"group_by_asu": True}}
    cfg = config(["crystal_generation", "dedup@per_asu"], sections=sections)
    assert error(cfg) == (
        "[dedup@per_asu] group_by_asu = True, but no crystals from ASUs exist at "
        "task 2. Put the task after a crystal_generation that follows "
        "asu_generation."
    )
    tasks = ["asu_generation", "crystal_generation", "dedup@per_asu"]
    cfg = config(tasks, (MOL1, MOL2), sections=sections)
    cfg["crystal_generation"]["stoichiometry"] = [1, 1]
    check_workflow(cfg)


def test_consumed_info_keys_must_be_written_before() -> None:
    sections = {
        "acsf": {"r_cut": 6.0},
        "ap": {"feature_name": "acsf", "n_clusters": 2},
        "window": {
            "cluster_name": "ap",
            "filter": "bfgs_uma",
            "energy_window": 10.0,
            "z": 2,
        },
    }
    cfg = config(["crystal_generation", "acsf", "ap_window@asu"], sections=sections)
    assert error(cfg) == (
        "[window] filter = bfgs_uma, but no bfgs_uma task runs before ap_window@asu."
    )
    tasks = ["crystal_generation", "bfgs_uma", "acsf", "ap_window@asu"]
    cfg = config(
        tasks,
        sections={
            **sections,
            "bfgs": {
                "energy_method": "uma",
                "fmax": 0.1,
                "steps": 10,
                "fix_sym": True,
                "cell_opt": True,
            },
        },
    )
    check_workflow(cfg)

    cfg = config(
        ["crystal_generation", "ap_center"],
        sections={
            "ap": {"feature_name": "acsf_pca", "n_clusters": 2},
            "center": {"cluster_name": "ap"},
        },
    )
    assert error(cfg) == (
        "[ap] feature_name = acsf_pca, but no acsf_pca task runs before ap_center."
    )

    cfg = config(
        ["crystal_generation", "dedup"], sections={"dedup": {"energy_key": "uma"}}
    )
    assert error(cfg) == "[dedup] energy_key = uma, but no uma task runs before dedup."
    cfg = config(
        ["crystal_generation", "uma", "dedup"],
        sections={"dedup": {"energy_key": "uma"}},
    )
    check_workflow(cfg)


def test_z_is_required_for_crystals_only() -> None:
    cfg = config(["crystal_generation"], z=None)
    assert error(cfg) == (
        "[master] z is required for crystal_generation: the number of ASUs per "
        "unit cell."
    )
    cfg = config(["asu_generation"], (MOL1, MOL2), z=None)
    assert check_workflow(cfg)[1] == ["asu"]


def test_asu_stoichiometry_needs_one_entry_per_molecule() -> None:
    cfg = config(["asu_generation"], (MOL1, MOL2), z=None)
    cfg["asu_generation"]["stoichiometry"] = [1]
    assert error(cfg) == (
        "[asu_generation] stoichiometry needs one entry per molecule in [master] "
        "molecule_path, e.g. [1, 1]."
    )


def test_two_molecules_need_asu_generation_first() -> None:
    cfg = config(["crystal_generation"], (MOL1, MOL2))
    cfg["crystal_generation"]["stoichiometry"] = [1, 1]
    assert error(cfg) == (
        "[master] molecule_path lists 2 molecules, but crystal_generation does not "
        "follow asu_generation. Put asu_generation before crystal_generation."
    )
