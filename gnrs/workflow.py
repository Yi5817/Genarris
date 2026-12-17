"""
This module provides the workflow orchestration for Genarris.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import fcntl
import json
import logging
import os
import shlex
import socket
import sys
import time
from contextlib import suppress
from typing import TYPE_CHECKING

from mpi4py import MPI

import gnrs.output as gout
import gnrs.parallel as gp
from gnrs import __version__
from gnrs.core import folders
from gnrs.core.logging import GenarrisLogger
from gnrs.core.registry import (
    TaskPending,
    WorkflowError,
    check_workflow,
    gpu_tasks,
    not_a_task,
    resolve_tasks,
)
from gnrs.core.restart import RESTART_FILE, Restart, RestartError
from gnrs.gnrsutil.core import check_if_exp_found
from gnrs.parser import UserSettingsParser
from gnrs.parser.parser import apply_overrides, parse_value

if TYPE_CHECKING:
    import argparse

# Task types after which the pool is searched for the experimental structure
_POOL_LEVEL = ("dedup", "ap_", "kmeans_", "window", "score")


class Genarris:
    """
    Defines the flow of control in Genarris for crystal structure
    generation and optimization.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        """
        Initialize Genarris.
        """

        self.config = {}
        self.gnrs_info = {}
        self.seed = args.seed
        self.restart = args.restart
        self.overwrite = args.overwrite
        self.until = args.until
        self.from_task = args.from_task

        self._mpi_init()
        self._log_init()
        self._gnrs_info_init()
        self._config_init(args)
        self._lock_init()
        self._output_init()
        self.logger.info(
            f"Host {socket.gethostname()}, SLURM job "
            f"{os.environ.get('SLURM_JOB_ID')}: {shlex.join(sys.argv)}"
        )
        self.task_specs = resolve_tasks(self.config["workflow"]["tasks"])
        self.restart_manager = Restart(self.comm, self.config, self.gnrs_info)
        if self.restart:
            self.attempt_restart()
        else:
            self._check_previous_run()
        # A completed GPU task does not stop a later job on CPU nodes
        gpu = [
            task
            for task in self.gpu_tasks
            if not self.restart_manager.is_task_completed(task)
        ]
        if gpu:
            import torch

            visible = self.comm.allgather(torch.cuda.is_available())
            if not any(visible):
                raise WorkflowError(f"{gpu[0]} needs a GPU; none visible.")
            # The GPU rigid press runs its batches on rank 0 only
            press = [task for task in gpu if task.startswith("symm_rigid_press")]
            if press and not visible[0]:
                raise WorkflowError(
                    f"{press[0]} with batch_size > 0 needs a GPU on rank 0; "
                    "rank 0 sees none."
                )

        gp.base_seed = self.gnrs_info["seed"]
        gout.emit(f"Random seed: {gp.base_seed}")
        self._folders_init()
        self.restart_manager.write()

        self.comm.barrier()
        self.Genlogger.sync()
        self.logger.info("Genarris initialized successfully")

    def run(self) -> None:
        """
        Execute Genarris with the configured tasks.
        """
        self.logger.info("Starting Genarris Tasks")
        self._run_tasks(self.task_specs)

    def _log_init(self) -> None:
        """
        Initialize logger with MPI communicator.
        """
        self.Genlogger = GenarrisLogger(self.comm)
        self.logger = logging.getLogger(__name__)

    def _mpi_init(self) -> None:
        """
        Initialize MPI and the package communicator.
        """
        gp.init_parallel(MPI.COMM_WORLD)
        self.comm = gp.comm
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        self.is_master = self.rank == 0

    def _output_init(self) -> None:
        """
        Display the welcome message and the validated config.
        """
        gout.welcome_message()
        gout.print_title("Parsing User Config File")
        gout.emit(f"Reading {self.config_path}.")
        for message in self.config_warnings:
            gout.warning(message)
        gout.print_configs(self.config)

    def _config_init(self, args: argparse.Namespace) -> None:
        """
        Parse and validate the config file. Collective: the master rank
        parses, every rank gets the config or raises the same error.

        Raises:
            WorkflowError: If the file cannot be read or the workflow is invalid.
        """
        self.config_path = os.path.abspath(args.config)
        self.gnrs_info["config_path"] = self.config_path

        config, warnings, error, gpu, overrides = {}, [], None, [], {}
        if self.is_master:
            try:
                config = UserSettingsParser(self.config_path).load_config()
                overrides = self._overrides(args.set)
                apply_overrides(config, overrides)
                specs, _, warnings = check_workflow(
                    config, self.until, self.size, restart=self.restart
                )
                ids = [spec.instance_id for spec in specs]
                if self.from_task is not None and self.from_task not in ids:
                    raise WorkflowError(not_a_task("--from", self.from_task, ids))
                # Tasks after --until do not run in this job
                last = ids.index(self.until) + 1 if self.until else len(ids)
                gpu = gpu_tasks(config, specs[:last])
                # In the try: a wrong log_level is a config error
                self.Genlogger.reset_loglevel(config["master"]["log_level"])
            except Exception as exc:
                self.logger.debug("config check failed", exc_info=True)
                error = str(exc)
        config, warnings, error, gpu, overrides = self.comm.bcast(
            (config, warnings, error, gpu, overrides), root=0
        )
        if error is not None:
            raise WorkflowError(error)
        self.gnrs_info["set_overrides"] = overrides
        self.gpu_tasks = gpu
        self.config = config
        self.config_warnings = warnings

    def _overrides(self, flags: list[str]) -> dict:
        """
        ``--set`` overrides as ``{"section.key": value}``: the ones the
        previous run stored (on --restart) updated by the flags of this run.

        Raises:
            WorkflowError: If a flag is not ``SECTION.KEY=VALUE``.
        """
        overrides = {}
        if self.restart:
            with (
                suppress(OSError, ValueError, KeyError),
                open(os.path.join(self.work_dir, RESTART_FILE)) as rfile,
            ):
                overrides = json.load(rfile)["gnrs_info"].get("set_overrides", {})
        for flag in flags:
            key, sep, value = flag.partition("=")
            if not sep or "." not in key:
                raise WorkflowError(f"--set {flag}: expected SECTION.KEY=VALUE.")
            overrides[key] = parse_value(value)
        return overrides

    def _lock_init(self) -> None:
        """
        Hold ``.gnrs.lock`` in the run directory for the life of the process
        on the master rank (the OS releases it on exit). Collective.

        Raises:
            WorkflowError: If another run holds it.
        """
        error = None
        if self.is_master:
            path = os.path.join(self.work_dir, ".gnrs.lock")
            self._lock = open(path, "a+")  # noqa: SIM115 (held until exit)
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self._lock.seek(0)
                error = (
                    "Another Genarris run holds this directory "
                    f"({self._lock.read().strip()})"
                )
            except OSError as exc:
                gout.warning(
                    f"Cannot lock {path}: {exc}. The run continues without the lock."
                )
            else:
                self._lock.truncate(0)
                self._lock.write(
                    f"job {os.environ.get('SLURM_JOB_ID', 'none')} on "
                    f"{socket.gethostname()}, started "
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                self._lock.flush()
        error = self.comm.bcast(error, root=0)
        if error is not None:
            raise WorkflowError(error)

    def _gnrs_info_init(self) -> None:
        """
        Initialize Genarris information with paths and execution metadata.
        """
        self.logger.debug("Setting runtime values")

        # Set working directories
        self.work_dir = os.getcwd()
        self.gnrs_info["work_dir"] = self.work_dir
        self.gnrs_info["struct_dir"] = os.path.join(self.work_dir, "structures")
        self.gnrs_info["tmp_dir"] = os.path.join(self.work_dir, "tmp")

        # Initialize data containers
        self.gnrs_info["genarris_start_time"] = time.time()
        self.gnrs_info["size"] = self.size
        self.gnrs_info["restart"] = self.restart
        self.gnrs_info["seed"] = self.seed
        self.gnrs_info["version"] = __version__

    def attempt_restart(self) -> None:
        """
        Load restart data if restart flag is set.

        Raises:
            RestartError: If no restart file exists in the current directory.
        """
        gout.print_title("Restarting Genarris")
        discarded = self.restart_manager.load(self.from_task)
        if discarded is None:
            raise RestartError(
                "--restart was requested, but no restart file was found at "
                f"{self.restart_manager.restart_file}. "
                "Run from the directory of a previous Genarris run, or start "
                "a new run without --restart."
            )
        self._print_restart_summary()
        for task in discarded:
            gout.emit(
                f"NOTE: The checkpoints of task '{task}' from the previous "
                "run are discarded, because the task or one before it "
                "changed; it starts from scratch."
            )
        gout.double_separator()

    def _check_previous_run(self) -> None:
        """
        Refuse to start over on top of a previous run unless --overwrite
        was given; with it, discard the previous run's progress record. A
        fresh run never keeps checkpoints of an earlier one.

        Raises:
            RestartError: If a previous run exists and --overwrite is not set.
        """
        found = self.restart_manager.find_records()
        if found and not self.overwrite:
            if found[0] == self.restart_manager.restart_file:
                hint = "Rerun with --restart to resume it, or --overwrite to start over"
            else:
                hint = "It is from an older release; start over with --overwrite"
            raise RestartError(
                f"This directory already contains a Genarris run ({found[0]}). {hint}."
            )
        if found:
            gout.emit(
                "NOTE: --overwrite given. The previous run's progress record is "
                "discarded; every task starts from scratch and overwrites its "
                "results in structures/."
            )
            gout.emit("")
            if self.is_master:
                self.logger.warning("Discarding previous run record (--overwrite)")
                for restart_file in found:
                    os.remove(restart_file)
        self.restart_manager.discard_checkpoints()

    def _print_restart_summary(self) -> None:
        """
        Report which tasks are already completed and where the run resumes.
        """
        ids = [spec.instance_id for spec in self.task_specs]
        completed = [i for i in ids if self.restart_manager.is_task_completed(i)]
        pending = [i for i in ids if i not in completed]
        gout.emit(
            f"Restart file loaded: {len(completed)} of {len(ids)} tasks "
            "already completed."
        )
        if completed:
            gout.emit(f"Completed tasks (will be skipped): {', '.join(completed)}")
        if pending:
            gout.emit(f"Resuming from task: {pending[0]}")
        else:
            gout.emit("All tasks were already completed. Nothing to do.")

    def _folders_init(self) -> None:
        """
        Initialize folder structure for execution.

        Creates tmp and structures directories and copies molecule data.
        Runs in restart mode too, so a cleaned tmp/ dir is recreated.
        """
        folders.init_folders(self.is_master)
        self.logger.debug("Setting up folders: structures and tmp")
        folders.setup_main_folders(self.gnrs_info)
        folders.copy_molecule(self.config, self.gnrs_info)

    def _run_tasks(self, task_specs: list) -> None:
        """
        Run specific tasks in config file

        Args:
            task_specs: Resolved specs of the tasks to execute
        """
        self.logger.info(
            f"Running configured tasks: {[s.instance_id for s in task_specs]}"
        )
        gout.emit(f"Executing {len(task_specs)} configured tasks")

        for spec in task_specs:
            if not self.restart_manager.is_task_completed(spec.instance_id):
                task = spec.cls(
                    self.comm,
                    self.config,
                    self.gnrs_info,
                    *spec.extra_args,
                    instance_id=spec.instance_id,
                )
                try:
                    task.run()
                except TaskPending as pending:
                    gout.emit(f"Stopped at task {spec.instance_id}: {pending}")
                    return
                self.restart_manager.write()
                if spec.task_type.startswith(_POOL_LEVEL):
                    check_if_exp_found(self.config, task)
            else:
                self.logger.info(
                    f"{spec.instance_id} task was completed before restart"
                )
                gout.skip_task(spec.instance_id)
            self.Genlogger.sync()
            if spec.instance_id == self.until:
                gout.emit(
                    f"Stopped after task {spec.instance_id} (--until). Resume "
                    f"with: gnrs -c {os.path.relpath(self.config_path)} --restart"
                )
                return
        gout.emit("All tasks completed successfully.\nHave a nice day! :-)")
