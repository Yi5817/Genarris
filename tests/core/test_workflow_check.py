"""
``check_workflow``: key table, types, required keys and the state walk over
the task list. Pure functions, no MPI.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnrs.core.registry import (
    WorkflowError,
    check_workflow,
    gpu_tasks,
    merge_settings,
)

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
            "center": {"cluster_key": "ap"},
            "ap_center@x": {"ap": {"n_cluster": 3}},
        },
    )
    assert (
        error(cfg)
        == "[ap_center@x] ap.n_cluster is not an option. Did you mean n_clusters?"
    )
    cfg["ap_center@x"] = {"ap": {"n_clusters": 3}, "damping": 0.7}
    check_workflow(cfg)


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
    cfg = config(
        ["crystal_generation", "dedup"],
        sections={
            "crystal_generation": {"lattice_angle_std": 7.5},
            "dedup": {"angle_tol": 7.5},
        },
    )
    check_workflow(cfg)  # float for a real-valued key with a whole default


def test_section_named_after_a_two_part_task_overrides_its_method_sections() -> None:
    cfg = config(
        ["crystal_generation", "bfgs_maceoff"],
        sections={
            "bfgs": {"steps": 10, "fmax": 0.05, "fix_sym": True, "cell_opt": True},
            "bfgs_maceoff": {"steps": 999, "maceoff": {"model_size": "small"}},
        },
    )
    specs, _, _ = check_workflow(cfg)
    assert merge_settings(cfg, specs[1], "bfgs")["steps"] == 999
    assert merge_settings(cfg, specs[1], "maceoff")["model_size"] == "small"


def test_crystal_generation_stoichiometry_needs_one_entry_per_molecule() -> None:
    tasks = ["asu_generation", "crystal_generation"]
    assert error(config(tasks, molecules=(MOL1, MOL2))) == (
        "[crystal_generation] stoichiometry needs one entry per molecule in "
        "[master] molecule_path, e.g. [1, 1]."
    )
    cfg = config(
        tasks,
        molecules=(MOL1, MOL2),
        sections={"crystal_generation": {"stoichiometry": [1, 1]}},
    )
    check_workflow(cfg)


def test_required_key_missing_is_an_error() -> None:
    cfg = config(["crystal_generation"])
    del cfg["crystal_generation"]["num_structures_per_spg"]
    assert error(cfg) == "[crystal_generation] num_structures_per_spg is required."
    cfg = config(["asu_generation"], molecules=(MOL1, MOL2), z=None)
    del cfg["asu_generation"]["stoichiometry"]
    assert error(cfg) == "[asu_generation] stoichiometry is required."
    cfg = config(["crystal_generation", "ap_center"], sections={"ap": {}})
    assert error(cfg) == "[ap] feature_name is required."


def test_consumed_info_keys_must_be_written_before() -> None:
    sections = {
        "acsf": {"r_cut": 6.0},
        "ap": {"feature_name": "acsf", "n_clusters": 2},
        "window": {
            "cluster_key": "ap",
            "energy_key": "bfgs_uma",
            "energy_window": 10.0,
            "z": 2,
        },
    }
    cfg = config(["crystal_generation", "acsf", "ap_window@asu"], sections=sections)
    assert error(cfg) == (
        "[window] energy_key = bfgs_uma, but no bfgs_uma task runs before "
        "ap_window@asu."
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
            "center": {"cluster_key": "ap"},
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


def test_uma_emb_feeds_clustering_and_needs_a_gpu() -> None:
    cfg = config(
        ["crystal_generation", "uma_emb", "ap_center"],
        sections={
            "ap": {"feature_name": "uma_emb", "n_clusters": 2},
            "center": {"cluster_key": "ap"},
        },
    )
    specs, _, _ = check_workflow(cfg)
    assert gpu_tasks(cfg, specs) == ["uma_emb"]


def test_unknown_key_of_a_dft_section_is_an_error() -> None:
    cfg = config(
        ["crystal_generation", "aims"],
        sections={"aims": {"command": "aims.x", "species_dir": ".", "dispertion": 1}},
    )
    assert "Did you mean dispersion?" in error(cfg)


@pytest.mark.parametrize("spg", ["chiral", "csd", [2, 14]])
def test_spg_distribution_names_and_lists_are_accepted(spg: object) -> None:
    cfg = config(
        ["crystal_generation"],
        sections={"crystal_generation": {"spg_distribution_type": spg}},
    )
    check_workflow(cfg)


@pytest.mark.parametrize("spg", ["custom", "chirall", [0, 14], []])
def test_unknown_spg_distribution_is_an_error(spg: object) -> None:
    cfg = config(
        ["crystal_generation"],
        sections={"crystal_generation": {"spg_distribution_type": spg}},
    )
    assert "spg_distribution_type" in error(cfg)


def lattice_config(lattice: object, spg: object) -> dict:
    section = {"lattice": lattice, "spg_distribution_type": spg}
    return config(["crystal_generation"], sections={"crystal_generation": section})


def test_fixed_lattice_must_fit_the_listed_space_groups() -> None:
    monoclinic = [7.4, 9.5, 6.9, 90, 110.3, 90]
    check_workflow(lattice_config(monoclinic, [2, 14]))
    check_workflow(lattice_config([5, 5, 9, 90, 90, 120], [143, 194]))

    assert "orthorhombic" in error(lattice_config(monoclinic, [14, 19]))
    check_workflow(lattice_config(monoclinic, "standard"))
    assert "give [a, b, c" in error(lattice_config([7.4, 9.5, 6.9], [14]))
