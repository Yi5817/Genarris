"""
User config parsing: inline comments, booleans and option-name case.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import yaml

from gnrs.parser import UserSettingsParser

if TYPE_CHECKING:
    from pathlib import Path

UMA = {"K_grid": [1, 2, 3], "mode": "no"}
SETTINGS = {
    "master": {"Z": 2, "skip_bond_check": False, "Molecule_Path": "mol.xyz", "uma": UMA}
}


def write_config(tmp_path: Path, fmt: str) -> str:
    path = tmp_path / f"ui.{fmt}"
    if fmt == "conf":
        path.write_text(
            "[master]\nZ = 2 ; ASUs per cell\nskip_bond_check = false\n"
            "Molecule_Path = mol.xyz # not a literal\n"
            f"uma = {UMA}\n"
        )
    elif fmt == "yaml":
        path.write_text(yaml.safe_dump(SETTINGS))
    else:
        path.write_text(json.dumps(SETTINGS))
    return str(path)


@pytest.mark.parametrize("fmt", ["conf", "yaml", "json"])
def test_keys_lower_cased_and_values_typed(tmp_path: Path, fmt: str) -> None:
    master = UserSettingsParser(write_config(tmp_path, fmt)).load_config()["master"]

    assert master["z"] == 2
    assert master["skip_bond_check"] is False
    assert master["molecule_path"] == "mol.xyz"
    assert master["uma"] == UMA
    assert "Z" not in master
    assert "Molecule_Path" not in master


@pytest.mark.parametrize(
    ("text", "expected"),
    [("True", True), ("yes", True), ("OFF", False), ("No", False), ("maybe", "maybe")],
)
def test_ini_boolean_states(tmp_path: Path, text: str, expected: object) -> None:
    path = tmp_path / "ui.conf"
    path.write_text(f"[master]\nskip_bond_check = {text}\n")

    master = UserSettingsParser(str(path)).load_config()["master"]

    assert master["skip_bond_check"] == expected
    assert type(master["skip_bond_check"]) is type(expected)


def test_ini_percent_sign_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "ui.conf"
    path.write_text("[slurm]\noutput = job-%j.out\n")

    assert (
        UserSettingsParser(str(path)).load_config()["slurm"]["output"] == "job-%j.out"
    )
