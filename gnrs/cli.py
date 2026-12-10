"""
This module provides the command line interface for Genarris.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import argparse
import logging
import sys
import time
import traceback
import warnings
from importlib.resources import files

from gnrs import __version__

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def print_example(name: str) -> None:
    """
    Print a template config shipped with the package.

    Args:
        name: Template name, the stem of a file in ``gnrs/parser/examples``.
    """
    examples = files("gnrs.parser") / "examples"
    names = sorted(
        p.name.removesuffix(".conf")
        for p in examples.iterdir()
        if p.name.endswith(".conf")
    )
    if name not in names:
        sys.exit(f"ERROR: {name} is not an example. Examples: {', '.join(names)}")
    print((examples / f"{name}.conf").read_text(), end="")


def main():
    """
    Main CLI for Genarris workflow.
    """
    parser = argparse.ArgumentParser(description="Genarris")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "-c", "--config", type=str, help="Path to the configuration file"
    )
    parser.add_argument("-d", "--seed", type=int, help="Random seed", default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--restart",
        action="store_true",
        help="Resume the previous run in the current directory, "
        "skipping completed tasks and structures",
    )
    mode.add_argument(
        "--overwrite",
        action="store_true",
        help="Start over in a directory that contains a previous run, "
        "discarding its progress",
    )
    parser.add_argument(
        "--until",
        metavar="TASK",
        help="Stop after this task of [workflow] tasks; resume later with --restart",
    )
    parser.add_argument(
        "--from",
        dest="from_task",
        metavar="TASK",
        help="With --restart: rerun from this task on, discarding its results "
        "and those of every later task",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override a config setting (e.g. master.z=4); repeatable, "
        "kept by --restart",
    )
    parser.add_argument(
        "--status",
        nargs="?",
        const="",
        metavar="TASK",
        help="Print the task list with the completion state of each task and exit; "
        "with TASK, exit 0 if it completed, else 1. Needs no MPI",
    )
    parser.add_argument(
        "--example",
        metavar="NAME",
        help="Print a template config and exit (e.g. crystal)",
    )
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must be between 0 and 2**31 - 1")
    if args.from_task and not args.restart:
        parser.error("--from needs --restart")
    if args.example:
        print_example(args.example)
        return
    if args.config is None:
        sys.exit("ERROR: -c/--config is required")
    if args.status is not None:
        from gnrs.status import print_status

        try:
            sys.exit(print_status(args.config, args.status))
        except Exception as exc:
            sys.exit(f"ERROR: {exc}")

    from mpi4py import MPI

    from gnrs.core.registry import UnknownTaskError, WorkflowError
    from gnrs.core.restart import RestartError

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    logger = logging.getLogger(__name__)
    aborted = False
    try:
        # Initialize and run Genarris
        from gnrs.workflow import Genarris

        gnrs_workflow = Genarris(args)
        gnrs_workflow.run()
    except KeyboardInterrupt:
        logger.warning("Genarris interrupted by user")
        if rank == 0:
            print("\nInterrupted by user.", file=sys.stderr, flush=True)
        aborted = True
        comm.Abort(130)
    except (RestartError, UnknownTaskError, WorkflowError) as exc:
        logger.error(f"Cannot run: {exc}")
        if rank == 0:
            print(f"\nERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)  # after the finally block finalizes MPI
    except Exception as exc:
        logger.exception("Genarris exiting due to error")
        if rank > 0:
            time.sleep(1 + 0.01 * rank)
        print(
            f"\nERROR: Genarris rank {rank} failed with "
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            file=sys.stderr,
            flush=True,
        )
        aborted = True
        comm.Abort(1)
    finally:
        if not aborted:
            comm.Barrier()
            MPI.Finalize()


if __name__ == "__main__":
    main()
