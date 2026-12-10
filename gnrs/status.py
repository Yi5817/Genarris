"""
``gnrs --status``: the resolved task list and the completion state of each
task, read from ``restart.json`` without MPI.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import json
import os

from gnrs.core.registry import WorkflowError, check_workflow, not_a_task
from gnrs.parser.parser import UserSettingsParser, apply_overrides


def print_status(config_path: str, task: str = "") -> int:
    """
    Print one line per task: position, instance id, type, pool kind and state.

    Args:
        config_path: Path to the config file.
        task: Instance id to query; empty prints every task.

    Returns:
        Exit code: with ``task``, 0 if it completed, else 1.
    """
    info = {}
    if os.path.isfile("restart.json"):
        with open("restart.json") as rfile:
            info = json.load(rfile).get("gnrs_info", {})
    config = UserSettingsParser(config_path).load_config()
    apply_overrides(config, info.get("set_overrides", {}))
    # A run that started keeps its own copy of the molecule files
    specs, kinds, warnings = check_workflow(config, restart=bool(info))
    ids = [spec.instance_id for spec in specs]
    if task and task not in ids:
        raise WorkflowError(not_a_task("--status", task, ids))

    for message in warnings:
        print(f"WARNING: {message}")
    code = 0
    for pos, (spec, kind) in enumerate(zip(specs, kinds, strict=True), 1):
        if task and spec.instance_id != task:
            continue
        record = info.get(spec.instance_id)
        done = isinstance(record, dict) and record.get("status") == "completed"
        state = "completed" if done else "pending"
        print(
            f"{pos:3d}  {spec.instance_id:<24} {spec.task_type:<20} {kind:<8} {state}"
        )
        if task:
            code = 0 if done else 1
    return code
