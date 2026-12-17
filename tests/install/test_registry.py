"""
Task names from a config file resolve to task classes without needing any
optional calculator packages.
"""

from __future__ import annotations

import sys

import pytest

from gnrs.core.registry import WorkflowError, resolve_tasks


def test_core_task_names_resolve() -> None:
    names = [
        "crystal_generation",
        "asu_generation",
        "generation",
        "rigid_press",
        "symm_rigid_press",
        "dedup",
        "acsf",
        "uma_emb",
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
    # Other tests of the session may have imported a calculator already
    before = set(sys.modules)
    specs = resolve_tasks(names)
    assert [spec.instance_id for spec in specs] == names
    calculators = [
        name
        for name in set(sys.modules) - before
        if name.startswith("gnrs.energy.") and name != "gnrs.energy.energy_task"
    ]
    assert not calculators, f"calculator modules imported too early: {calculators}"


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


def test_duplicate_label_is_rejected() -> None:
    with pytest.raises(WorkflowError, match="'dedup@asu' appears twice"):
        resolve_tasks(["dedup@asu", "dedup@asu"])
