"""
The ``gnrs`` command line entry point is installed and parses its options.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def test_console_script_is_installed(mpi_free_env: dict[str, str]) -> None:
    gnrs_cmd = shutil.which("gnrs")
    assert gnrs_cmd, "the gnrs command is not on PATH; install with pip"

    proc = subprocess.run(
        [gnrs_cmd, "--help"],
        env=mpi_free_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--config", "--seed", "--restart", "--overwrite"):
        assert flag in proc.stdout


def test_restart_and_overwrite_are_exclusive(mpi_free_env: dict[str, str]) -> None:
    proc = subprocess.run(
        [shutil.which("gnrs"), "-c", "ui.conf", "--restart", "--overwrite"],
        env=mpi_free_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "not allowed with" in proc.stderr


def _gnrs(
    mpi_free_env: dict[str, str], *flags: str, cwd=None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [shutil.which("gnrs"), *flags],
        cwd=cwd,
        env=mpi_free_env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_help_lists_the_new_flags(mpi_free_env: dict[str, str]) -> None:
    proc = _gnrs(mpi_free_env, "--help")
    for flag in ("--until", "--status", "--example", "--from", "--set"):
        assert flag in proc.stdout


def test_example_prints_a_config(mpi_free_env: dict[str, str]) -> None:
    proc = _gnrs(mpi_free_env, "--example", "crystal")
    assert proc.returncode == 0, proc.stderr
    assert "[workflow]" in proc.stdout


def test_unknown_example_lists_the_names(mpi_free_env: dict[str, str]) -> None:
    proc = _gnrs(mpi_free_env, "--example", "nope")
    assert proc.returncode == 1
    assert proc.stderr.strip().splitlines() == [
        "ERROR: nope is not an example. Examples: crystal"
    ]


def test_config_or_example_is_required(mpi_free_env: dict[str, str]) -> None:
    proc = _gnrs(mpi_free_env)
    assert proc.returncode == 1
    assert proc.stderr.strip().splitlines() == ["ERROR: -c/--config is required"]


def test_status_without_restart_file(
    mpi_free_env: dict[str, str], tmp_path: Path
) -> None:
    molecule = Path(__file__).parents[1] / "data" / "BEDQAG_mol1.xyz"
    (tmp_path / "ui.conf").write_text(
        f'[master]\nmolecule_path = ["{molecule}"]\nz = 2\n'
        "[workflow]\ntasks = ['generation', 'dedup@a']\n"
        "[generation]\nnum_structures_per_spg = 1\n"
    )
    proc = _gnrs(mpi_free_env, "-c", "ui.conf", "--status", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    lines = [line.split() for line in proc.stdout.splitlines()]
    assert lines == [
        ["1", "generation", "generation", "crystal", "pending"],
        ["2", "dedup@a", "dedup", "crystal", "pending"],
    ]
    proc = _gnrs(mpi_free_env, "-c", "ui.conf", "--status", "dedup@a", cwd=tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.split() == ["2", "dedup@a", "dedup", "crystal", "pending"]


def test_status_applies_the_stored_set_overrides(
    mpi_free_env: dict[str, str], tmp_path: Path
) -> None:
    # z was given only by --set; the stored override must satisfy the check
    molecule = Path(__file__).parents[1] / "data" / "BEDQAG_mol1.xyz"
    (tmp_path / "ui.conf").write_text(
        f'[master]\nmolecule_path = ["{molecule}"]\n'
        "[workflow]\ntasks = ['generation']\n"
        "[generation]\nnum_structures_per_spg = 1\n"
    )
    record = {
        "version": 1,
        "config": {},
        "gnrs_info": {"set_overrides": {"master.z": 4}},
    }
    (tmp_path / "restart.json").write_text(json.dumps(record))
    proc = _gnrs(mpi_free_env, "-c", "ui.conf", "--status", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == [
        "1",
        "generation",
        "generation",
        "crystal",
        "pending",
    ]


def test_status_and_example_import_no_mpi(
    mpi_free_env: dict[str, str], tmp_path: Path
) -> None:
    (tmp_path / "ui.conf").write_text("[workflow]\ntasks = ['generation']\n")
    code = (
        "import sys\n"
        "from gnrs.cli import main\n"
        "for argv in (['gnrs', '--example', 'crystal'], "
        "['gnrs', '-c', 'ui.conf', '--status']):\n"
        "    sys.argv = argv\n"
        "    try:\n"
        "        main()\n"
        "    except SystemExit:\n"
        "        pass\n"
        "assert 'mpi4py' not in sys.modules, 'mpi4py imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=mpi_free_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr


def test_status_reports_a_malformed_config_in_one_line(
    mpi_free_env: dict[str, str], tmp_path: Path
) -> None:
    (tmp_path / "ui.conf").write_text("[master\nz = 2\n")
    proc = _gnrs(mpi_free_env, "-c", "ui.conf", "--status", cwd=tmp_path)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    # configparser's own message spans three lines
    assert proc.stderr.count("ERROR: ") == 1
    assert proc.stderr.startswith("ERROR: File contains no section headers")
