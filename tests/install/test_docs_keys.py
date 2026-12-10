"""
Every key documented in ``docs/config`` is in ``defaults.yaml`` and the
reverse, so the docs and the key table cannot drift.
"""

from __future__ import annotations

import re
from pathlib import Path

from gnrs.parser.parser import load_defaults

DOCS = Path(__file__).parents[2] / "docs" / "config"
SECTION = re.compile(r"^\[(\w+)\]$")
KEY = re.compile(r"^`(\w+)` : ")


def documented_keys() -> set[tuple[str, str]]:
    """
    ``(section, key)`` pairs: a key line belongs to the last ``[section]``
    line above it.
    """
    keys = set()
    for page in DOCS.glob("*.md"):
        section = None
        for line in page.read_text().splitlines():
            if match := SECTION.match(line):
                section = match.group(1)
            elif match := KEY.match(line):
                keys.add((section, match.group(1).lower()))
    return keys


def test_docs_and_defaults_list_the_same_keys() -> None:
    defaults = load_defaults()
    del defaults["generation"]  # 3.x alias of crystal_generation
    expected = {(section, key) for section, keys in defaults.items() for key in keys}
    assert sorted(documented_keys() - expected) == [], "documented but not in defaults"
    assert sorted(expected - documented_keys()) == [], "in defaults but not documented"
