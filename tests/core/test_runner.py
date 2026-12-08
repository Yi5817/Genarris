"""
In-process runs of the workflow driver with fake tasks: task order, --until,
--restart, --from, --set, refused edits of a completed task, a copied run and
the run-directory lock. Runs with and without mpirun.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from ase import Atoms
from mpi4py import MPI

import gnrs.core.registry as registry
from gnrs.core.registry import WorkflowError
from gnrs.core.restart import RestartError
from gnrs.core.task import TaskABC
from gnrs.workflow import Genarris

MOLECULE = Path(__file__).parents[1] / "data" / "BEDQAG_mol1.xyz"
TASKS = ["generation", "dedup@a", "dedup@b"]
CONFIG = f"""[master]
name = fake
molecule_path = ["{MOLECULE}"]
z = 2
log_level = info

[workflow]
tasks = {TASKS}

[generation]
num_structures_per_spg = 1

[dedup@a]
stol = 0.1

[dedup@b]
dedup = {{"stol": 0.3}}
"""
CALLS: list[str] = []
SETTINGS: dict[str, dict] = {}
INPUTS: dict[str, str | None] = {}


class FakeTask(TaskABC):
    """
    Records its run and writes one structure per rank.
    """

    def __init__(
        self,
        comm: MPI.Comm,
        config: dict,
        gnrs_info: dict,
        *extra_args: str,
        instance_id: str | None = None,
    ) -> None:
        super().__init__(comm, config, gnrs_info, instance_id)

    def initialize(self) -> None:
        super().initialize(self._instance_id, self._instance_id)

    def pack_settings(self) -> dict:
        SETTINGS[self._instance_id] = self.settings(self._instance_id.partition("@")[0])
        return {}

    def print_settings(self, task_set: dict) -> None:
        pass

    def create_folders(self) -> None:
        super().create_folders()

    def perform_task(self, task_set: dict) -> None:
        CALLS.append(self._instance_id)
        INPUTS[self._instance_id] = self.gnrs_info.get("last_struct_path")
        name = f"{self._instance_id}_{self.rank}"
        self.structs = {name: Atoms("H", cell=[3.0] * 3, pbc=True)}

    def collect_results(self) -> None:
        super().collect_results()

    def analyze(self) -> None:
        pass

    def finalize(self) -> None:
        super().finalize(self._instance_id)


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """
    ``gnrs -c ui.conf`` run in process in a directory shared by all ranks.
    """
    comm = MPI.COMM_WORLD
    workdir = Path(comm.bcast(str(tmp_path), root=0))
    monkeypatch.chdir(workdir)
    monkeypatch.setattr(registry, "_import_class", lambda module, name: FakeTask)
    if comm.Get_rank() == 0:
        (workdir / "ui.conf").write_text(CONFIG)
    comm.barrier()
    CALLS.clear()
    handlers = list(logging.getLogger().handlers)

    def _run(**flags: object) -> None:
        args = argparse.Namespace(
            config="ui.conf",
            seed=42,
            restart=False,
            overwrite=False,
            until=None,
            from_task=None,
            set=[],
        )
        vars(args).update(flags)
        try:
            Genarris(args).run()
        finally:
            comm.barrier()

    yield _run
    for handler in logging.getLogger().handlers:
        if handler not in handlers:
            logging.getLogger().removeHandler(handler)
            handler.close()


def record() -> dict:
    with open("restart.json") as rfile:
        return json.load(rfile)


def completed() -> list[str]:
    info = record()["gnrs_info"]
    return [t for t in TASKS if info.get(t, {}).get("status") == "completed"]


def edit_config(old: str, new: str) -> None:
    if MPI.COMM_WORLD.Get_rank() == 0:
        Path("ui.conf").write_text(Path("ui.conf").read_text().replace(old, new))
    MPI.COMM_WORLD.barrier()


def test_tasks_run_in_order(run: Callable[..., None]) -> None:
    run()
    assert CALLS == TASKS
    assert completed() == TASKS


def test_until_stops_and_restart_resumes(run: Callable[..., None]) -> None:
    run(until="dedup@a")
    assert CALLS == ["generation", "dedup@a"]
    assert completed() == ["generation", "dedup@a"]

    CALLS.clear()
    run(restart=True)
    assert CALLS == ["dedup@b"]
    assert completed() == TASKS


def test_unknown_until_is_refused_on_every_rank(run: Callable[..., None]) -> None:
    with pytest.raises(WorkflowError, match="--until nope is not a task"):
        run(until="nope")


def test_edit_of_a_completed_task_is_refused(run: Callable[..., None]) -> None:
    run(until="dedup@a")
    edit_config("stol = 0.1", "stol = 0.2")
    with pytest.raises(RestartError, match=r"dedup@a\.stol: 0\.1 -> 0\.2"):
        run(restart=True)


def test_flat_and_nested_instance_overrides_reach_the_task(
    run: Callable[..., None],
) -> None:
    run()
    assert SETTINGS["dedup@a"]["stol"] == 0.1
    assert SETTINGS["dedup@b"]["stol"] == 0.3
    assert SETTINGS["dedup@b"]["ltol"] == 0.5  # default of [dedup]


def test_from_reruns_the_tail_with_the_edited_section(
    run: Callable[..., None],
) -> None:
    run()
    edit_config("stol = 0.1", "stol = 0.2")
    ckpt = Path("tmp/dedup@b/rank_0/0.ckpt")
    if MPI.COMM_WORLD.Get_rank() == 0:
        ckpt.parent.mkdir(parents=True)
        ckpt.write_text("")
    MPI.COMM_WORLD.barrier()
    CALLS.clear()

    run(restart=True, from_task="dedup@a")

    assert CALLS == ["dedup@a", "dedup@b"]
    assert INPUTS["dedup@a"] == record()["gnrs_info"]["generation"]["results"]
    assert SETTINGS["dedup@a"]["stol"] == 0.2
    assert not ckpt.exists()


def test_from_keeps_a_base_section_of_a_completed_task_frozen(
    run: Callable[..., None],
) -> None:
    run()
    edit_config("[dedup@a]", "[dedup]\nstol = 0.9\n\n[dedup@a]")
    with pytest.raises(RestartError, match=r"dedup\.stol: 0\.5 -> 0\.9"):
        run(restart=True, from_task="dedup@b")


def test_from_needs_every_earlier_task_completed(run: Callable[..., None]) -> None:
    run(until="generation")
    with pytest.raises(RestartError, match="--from dedup@b: task dedup@a before it"):
        run(restart=True, from_task="dedup@b")


def test_set_is_stored_and_reapplied_on_restart(run: Callable[..., None]) -> None:
    with pytest.raises(WorkflowError, match="--set master.z: expected"):
        run(set=["master.z"])
    run(until="generation", set=["master.z=4", "dedup@a.stol=0.7"])
    saved = record()
    assert saved["config"]["master"]["z"] == 4
    assert saved["gnrs_info"]["set_overrides"] == {"master.z": 4, "dedup@a.stol": 0.7}

    run(restart=True)  # z = 4 still applies, so master.z is not a refused change
    assert completed() == TASKS
    assert SETTINGS["dedup@a"]["stol"] == 0.7
    with pytest.raises(RestartError, match="generation.num_structures_per_spg: 1 -> 2"):
        run(restart=True, set=["generation.num_structures_per_spg=2"])


def test_copied_run_resumes_in_the_copy(
    run: Callable[..., None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run(until="dedup@a")
    comm = MPI.COMM_WORLD
    copy = Path(comm.bcast(str(tmp_path / "copy"), root=0))
    if comm.Get_rank() == 0:
        shutil.copytree(Path.cwd(), copy)
    comm.barrier()
    monkeypatch.chdir(copy)
    CALLS.clear()

    run(restart=True)

    assert CALLS == ["dedup@b"]
    info = record()["gnrs_info"]
    assert info["work_dir"] == str(copy)
    assert info["dedup@a"]["results"].startswith(str(copy))
    assert INPUTS["dedup@b"] == str(copy / "structures" / "dedup@a" / "structures.json")


def test_second_run_in_the_same_directory_is_refused(
    run: Callable[..., None],
) -> None:
    run(until="generation")
    comm = MPI.COMM_WORLD
    if comm.Get_rank() == 0:
        holder = open(".gnrs.lock", "a+")
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    comm.barrier()
    try:
        with pytest.raises(WorkflowError, match="Another Genarris run holds this"):
            run(restart=True)
    finally:
        if comm.Get_rank() == 0:
            holder.close()
