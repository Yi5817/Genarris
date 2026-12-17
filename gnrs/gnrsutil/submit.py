"""
Run a DFT code for every structure as one SLURM job each, with submitit.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import logging
import pickle
import shlex
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import submitit

import gnrs.output as gout
from gnrs.core.registry import TaskPending
from gnrs.parser.parser import load_defaults

if TYPE_CHECKING:
    from collections.abc import Callable

    from ase import Atoms
    from mpi4py import MPI

logger = logging.getLogger(__name__)

# [slurm] keys with another name in submitit
_RENAMES = {"tasks_per_node": "ntasks_per_node", "max_running": "array_parallelism"}


def make_executor(
    log_dir: Path, slurm: dict, cluster: str | None = None
) -> submitit.AutoExecutor:
    """
    Executor that submits with the ``[slurm]`` settings.

    Args:
        log_dir: Folder of the submission scripts and the job logs
        slurm: The ``[slurm]`` section of the config
        cluster: submitit cluster; None is SLURM where sbatch exists
    """
    params = {**load_defaults()["slurm"], **slurm}
    del params["job_array"]  # read by run_submitted, not an sbatch option
    params = {_RENAMES.get(k, k): v for k, v in params.items() if v is not None}
    # The DFT command starts MPI itself
    params.setdefault("use_srun", False)
    executor = submitit.AutoExecutor(folder=log_dir, cluster=cluster)
    executor.update_parameters(**{f"slurm_{k}": v for k, v in params.items()})
    return executor


def run_submitted(
    comm: MPI.Comm,
    structs: dict[str, Atoms],
    task_dir: str,
    slurm: dict,
    command: str,
    write_inputs: Callable[[Atoms, str], None],
    read_output: Callable[[str], Atoms],
    cluster: str | None = None,
) -> dict[str, Atoms]:
    """
    Run one job per structure in ``<task_dir>/<name>/``. The first call
    writes the inputs and submits the jobs. A later call returns the results
    when every job has ended. Collective.

    Args:
        comm: MPI communicator
        structs: Structures of this rank; a structure whose job failed is removed
        task_dir: Folder of the task
        slurm: The ``[slurm]`` section of the config
        command: Command that runs the DFT code in the folder of a structure
        write_inputs: Writes the input files of a structure to a folder
        read_output: Reads the last geometry and energy from a folder
        cluster: submitit cluster; None is SLURM where sbatch exists

    Returns:
        The output of every finished structure of this rank

    Raises:
        TaskPending: The jobs were submitted or have not all ended.
    """
    task_dir = Path(task_dir)
    jobs_file = task_dir / "jobs.pkl"
    jobs = {}
    if comm.rank == 0 and jobs_file.exists():
        jobs = pickle.loads(jobs_file.read_bytes())
    # Only the structures without a job are sent to rank 0 and submitted
    known = comm.bcast(set(jobs), root=0)
    pool = comm.gather(
        {name: xtal for name, xtal in structs.items() if name not in known}, root=0
    )
    message = None
    if comm.rank == 0:
        pool = {name: xtal for part in pool for name, xtal in part.items()}
    if comm.rank == 0 and pool:
        folders = [str(task_dir / name) for name in pool]
        for xtal, folder in zip(pool.values(), folders, strict=True):
            shutil.rmtree(folder, ignore_errors=True)
            write_inputs(xtal, folder)
        executor = make_executor(task_dir / "slurm", slurm, cluster)
        # The job imports only submitit: no MPI starts before the DFT command
        run = submitit.helpers.CommandFunction(["bash", "-c"])
        scripts = [f"cd {shlex.quote(f)} && {command}" for f in folders]
        try:
            if slurm.get("job_array"):
                # One sbatch call; the cluster limits the size of an array
                jobs.update(zip(pool, executor.map_array(run, scripts), strict=True))
            else:
                # One sbatch call per structure
                for name, script in zip(pool, scripts, strict=True):
                    jobs[name] = executor.submit(run, script)
                    # A killed run must find the jobs it has submitted
                    jobs_file.write_bytes(pickle.dumps(jobs))
        finally:
            # A failed sbatch call must not lose the jobs already submitted:
            # the next run submits only the structures without a job
            if jobs:
                jobs_file.write_bytes(pickle.dumps(jobs))
        first = jobs[next(iter(pool))].job_id
        message = f"Submitted {len(pool)} jobs, first job id {first}."
    elif comm.rank == 0:
        running = sum(not job.done() for job in jobs.values())
        if running:
            message = f"{running} of {len(jobs)} jobs have not ended."
    message = comm.bcast(message, root=0)
    if message is not None:
        raise TaskPending(f"{message} Rerun with --restart to collect the results.")

    results = {}
    n_structs = len(structs)
    for name in list(structs):
        try:
            results[name] = read_output(str(task_dir / name))
        except Exception as exc:
            logger.warning("The job of %s gave no result: %s", name, exc)
            del structs[name]
    n_failed = comm.allreduce(n_structs - len(results))
    if n_failed:
        gout.warning(
            f"{n_failed} job(s) gave no result; the structures were removed. "
            "Genarris.log lists them."
        )
    # No result at all: the next run submits again, e.g. with a fixed command
    if comm.allreduce(len(results)) == 0 and comm.rank == 0:
        jobs_file.unlink(missing_ok=True)
    return results
