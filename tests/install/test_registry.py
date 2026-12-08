"""
Task names from a config file resolve to task classes without needing any
optional calculator packages.
"""

from __future__ import annotations

import sys

import pytest

from gnrs.core.registry import (
    UnknownTaskError,
    WorkflowError,
    check_tasks,
    resolve_tasks,
)


def test_core_task_names_resolve() -> None:
    names = [
        "crystal_generation",
        "asu_generation",
        "generation",
        "rigid_press",
        "symm_rigid_press",
        "dedup",
        "acsf",
        "ap_center",
        "kmeans_window",
    ]
    specs = resolve_tasks(names)
    assert [spec.instance_id for spec in specs] == names
    assert all(isinstance(spec.cls, type) for spec in specs)


def test_energy_tasks_resolve_without_optional_calculators() -> None:
    """
    Resolving an energy task must load only the task class. The calculator
    module (and its optional dependency such as fairchem or mace) is imported
    when the task runs, so a core install can still parse such workflows.
    """
    names = ["maceoff", "uma", "aimnet", "aims", "vasp", "dftb", "bfgs_uma"]
    specs = resolve_tasks(names)
    assert [spec.instance_id for spec in specs] == names
    calculators = [
        name
        for name in sys.modules
        if name.startswith("gnrs.energy.") and name != "gnrs.energy.energy_task"
    ]
    assert not calculators, f"calculator modules imported too early: {calculators}"


def test_repeated_tasks_get_unique_ids() -> None:
    specs = resolve_tasks(["generation", "dedup", "symm_rigid_press", "dedup"])
    assert [spec.instance_id for spec in specs] == [
        "generation",
        "dedup_1",
        "symm_rigid_press",
        "dedup_2",
    ]


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown task"):
        resolve_tasks(["generation", "not_a_task"])


def test_labels_resolve_and_unlabeled_entries_are_numbered() -> None:
    specs = resolve_tasks(["generation", "dedup", "dedup@asu", "dedup", "uma@xtal"])
    assert [spec.instance_id for spec in specs] == [
        "generation",
        "dedup_1",
        "dedup@asu",
        "dedup_2",
        "uma@xtal",
    ]
    assert [spec.task_type for spec in specs][2:] == ["dedup", "dedup", "uma"]
    assert specs[2].sections == ("dedup", "dedup@asu")
    assert specs[4].sections == ("uma", "uma@xtal")


@pytest.mark.parametrize("name", ["dedup@ASU", "dedup@", "dedup@a@b", "dedup@a-b"])
def test_invalid_label_is_rejected(name: str) -> None:
    with pytest.raises(WorkflowError, match="has an invalid label"):
        resolve_tasks([name])


def test_duplicate_label_is_rejected() -> None:
    with pytest.raises(WorkflowError, match="'dedup@asu' appears twice"):
        resolve_tasks(["dedup@asu", "dedup@asu"])


def test_unknown_task_message_names_the_label_form() -> None:
    with pytest.raises(UnknownTaskError, match="'type' or 'type@label'"):
        resolve_tasks(["nope@asu"])


def test_check_tasks_requires_a_task_list() -> None:
    with pytest.raises(WorkflowError, match=r"\[workflow\] tasks is required"):
        check_tasks({"master": {}})
    with pytest.raises(WorkflowError, match=r"got a str"):
        check_tasks({"workflow": {"tasks": "['dedup'] ; broken"}})


def test_instance_section_without_task_is_an_error_with_suggestion() -> None:
    config = {"workflow": {"tasks": ["dedup@per_asu"]}, "dedup@per_asus": {}}
    with pytest.raises(WorkflowError) as excinfo:
        check_tasks(config)
    assert str(excinfo.value) == (
        "[dedup@per_asus] matches no task in [workflow] tasks. "
        "Did you mean [dedup@per_asu]?"
    )


def test_until_must_name_a_task() -> None:
    config = {"workflow": {"tasks": ["generation", "dedup@asu"]}}
    assert check_tasks(config, until="dedup@asu") == []
    with pytest.raises(WorkflowError) as excinfo:
        check_tasks(config, until="dedup@xtal")
    assert str(excinfo.value) == (
        "--until dedup@xtal is not a task in [workflow] tasks. "
        "Tasks: generation, dedup@asu"
    )


def test_mixed_labeled_and_unlabeled_repeats_warn() -> None:
    config = {"workflow": {"tasks": ["dedup", "dedup@asu", "dedup"]}}
    assert check_tasks(config) == [
        "dedup appears both labeled and unlabeled; the unlabeled ones are "
        "numbered dedup_1, dedup_2. Label every repeated task."
    ]
