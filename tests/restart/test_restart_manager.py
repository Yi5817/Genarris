"""
Unit tests for the restart manager. Run in a single process (no mpirun).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI

from gnrs.core.restart import RESTART_VERSION, Restart, RestartError

pytestmark = pytest.mark.skipif(
    MPI.COMM_WORLD.Get_size() != 1, reason="single-process unit test"
)

WORKFLOW = ["generation", "symm_rigid_press"]


def _manager(
    tmp_path: Path,
    current_tasks: list[str] = WORKFLOW,
    completed: list[str] = (),
    config: dict | None = None,
) -> Restart:
    config = {"workflow": {"tasks": current_tasks}, **(config or {})}
    gnrs_info = {"work_dir": str(tmp_path), "tmp_dir": str(tmp_path / "tmp")}
    gnrs_info.update({task: {"status": "completed"} for task in completed})
    return Restart(MPI.COMM_WORLD, config, gnrs_info)


def _saved(tasks: list[str] = WORKFLOW, **sections: dict) -> dict:
    return {"workflow": {"tasks": tasks}, **sections}


def _write(
    tmp_path: Path,
    saved: dict,
    gnrs_info: dict | None = None,
    version: int | None = RESTART_VERSION,
) -> None:
    data = {"config": saved, "gnrs_info": gnrs_info or {}}
    if version is not None:
        data["version"] = version
    (tmp_path / "restart.json").write_text(json.dumps(data))


def _apply(manager: Restart, saved: dict, gnrs_info: dict | None = None) -> None:
    """
    Load a restart file holding the saved config into the manager.
    """
    work_dir = manager.gnrs_info["work_dir"]
    _write(Path(work_dir), saved, {"work_dir": work_dir, **(gnrs_info or {})})
    assert manager.load() is not None


def _checkpoint(tmp_path: Path, task: str) -> Path:
    ckpt = tmp_path / "tmp" / task / "rank_0" / "0.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("")
    return ckpt


# --- task list -------------------------------------------------------------


def test_task_list_unchanged_is_fine(tmp_path: Path) -> None:
    manager = _manager(tmp_path, completed=["generation"])
    _apply(manager, _saved())
    assert manager.is_task_completed("generation")
    assert not manager.is_task_completed("symm_rigid_press")


def test_appending_tasks_is_fine(tmp_path: Path) -> None:
    manager = _manager(tmp_path, WORKFLOW + ["dedup"], completed=WORKFLOW)
    _apply(manager, _saved())
    assert not manager.is_task_completed("dedup")


def test_inserting_before_completed_task_is_refused(tmp_path: Path) -> None:
    manager = _manager(
        tmp_path, ["generation", "dedup", "symm_rigid_press"], completed=WORKFLOW
    )
    with pytest.raises(RestartError, match="task list changed"):
        _apply(manager, _saved())


# --- config ----------------------------------------------------------------


def test_changing_settings_of_pending_task_is_allowed(tmp_path: Path) -> None:
    manager = _manager(
        tmp_path,
        completed=["generation"],
        config={"generation": {"sr": 0.95}, "symm_rigid_press": {"sr": 0.9}},
    )
    _apply(manager, _saved(generation={"sr": 0.95}, symm_rigid_press={"sr": 0.85}))


def test_changing_settings_of_completed_task_is_refused(tmp_path: Path) -> None:
    manager = _manager(
        tmp_path, completed=["generation"], config={"generation": {"sr": 0.9}}
    )
    with pytest.raises(RestartError, match=r"generation.sr: 0.95 -> 0.9"):
        _apply(manager, _saved(generation={"sr": 0.95}))


def test_instance_overrides_of_completed_task_are_frozen(tmp_path: Path) -> None:
    tasks = ["generation", "dedup", "dedup"]
    manager = _manager(
        tmp_path,
        tasks,
        completed=["generation", "dedup_1"],
        config={"dedup": {"tol": 0.1}, "dedup_1": {"tol": 0.3}},
    )
    with pytest.raises(RestartError, match=r"dedup_1.tol: 0.2 -> 0.3"):
        _apply(manager, _saved(tasks, dedup={"tol": 0.1}, dedup_1={"tol": 0.2}))


def test_method_sections_of_completed_task_are_frozen(tmp_path: Path) -> None:
    tasks = ["generation", "bfgs_maceoff"]
    manager = _manager(
        tmp_path,
        tasks,
        completed=tasks,
        config={"bfgs": {"maxiter": 100}, "maceoff": {"model_size": "small"}},
    )
    saved = _saved(tasks, bfgs={"maxiter": 100}, maceoff={"model_size": "large"})
    with pytest.raises(RestartError, match=r"maceoff.model_size: 'large' -> 'small'"):
        _apply(manager, saved)


def test_run_settings_are_frozen_even_without_completed_tasks(tmp_path: Path) -> None:
    manager = _manager(tmp_path, config={"master": {"z": 4, "log_level": "debug"}})
    with pytest.raises(RestartError, match=r"master.z: 2 -> 4") as info:
        _apply(manager, _saved(master={"z": 2, "log_level": "info"}))
    assert "log_level" not in str(info.value)


# --- checkpoints of pending tasks -----------------------------------------


def test_checkpoints_of_unchanged_pending_task_are_kept(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path, "symm_rigid_press")
    manager = _manager(
        tmp_path, completed=["generation"], config={"symm_rigid_press": {"sr": 0.85}}
    )
    _apply(manager, _saved(symm_rigid_press={"sr": 0.85}))
    assert ckpt.is_file()


def test_refused_restart_leaves_checkpoints_alone(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path, "symm_rigid_press")
    manager = _manager(
        tmp_path, completed=["generation"], config={"symm_rigid_press": {"sr": 0.8}}
    )
    saved = _saved(symm_rigid_press={"sr": 0.85})
    with pytest.raises(RestartError, match="no longer exists"):
        _apply(manager, saved, gnrs_info={"last_struct_path": str(tmp_path / "gone")})
    assert ckpt.is_file()


def test_checkpoints_of_changed_pending_task_are_discarded(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path, "symm_rigid_press")
    manager = _manager(
        tmp_path, completed=["generation"], config={"symm_rigid_press": {"sr": 0.8}}
    )
    _apply(manager, _saved(symm_rigid_press={"sr": 0.85}))
    assert not ckpt.exists()


def test_checkpoints_after_an_inserted_task_are_discarded(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path, "symm_rigid_press")
    manager = _manager(
        tmp_path, ["generation", "dedup", "symm_rigid_press"], completed=["generation"]
    )
    _apply(manager, _saved())
    assert not ckpt.exists()


# --- file round trip -------------------------------------------------------


def test_write_then_load_round_trip(tmp_path: Path) -> None:
    manager = _manager(tmp_path, completed=["generation"])
    manager.gnrs_info["energy_list"] = [np.float64(1.5)]
    manager.write()

    fresh = _manager(tmp_path)
    assert fresh.load() == []
    assert fresh.is_task_completed("generation")
    assert fresh.gnrs_info["energy_list"] == [1.5]
    assert not (tmp_path / "restart.json.tmp").exists()


def test_moved_run_directory_rebases_the_saved_paths(tmp_path: Path) -> None:
    result = tmp_path / "structures" / "generation" / "structures.json"
    result.parent.mkdir(parents=True)
    result.write_text("{}")
    old = "/old/run/structures/generation/structures.json"
    saved_info = {
        "work_dir": "/old/run",
        "last_struct_path": old,
        "generation": {"status": "completed", "results": old},
    }
    _write(tmp_path, _saved(), gnrs_info=saved_info)
    manager = _manager(tmp_path)
    assert manager.load() == []
    assert manager.gnrs_info["work_dir"] == str(tmp_path)
    assert manager.gnrs_info["last_struct_path"] == str(result)
    assert manager.gnrs_info["generation"]["results"] == str(result)


def test_load_rejects_file_of_older_release(tmp_path: Path) -> None:
    _write(tmp_path, _saved(), version=None)
    with pytest.raises(RestartError, match=r"older Genarris release.*--overwrite"):
        _manager(tmp_path).load()


def test_load_rejects_corrupt_file(tmp_path: Path) -> None:
    (tmp_path / "restart.json").write_text("{not json")
    with pytest.raises(RestartError, match=r"corrupted.*--overwrite"):
        _manager(tmp_path).load()
