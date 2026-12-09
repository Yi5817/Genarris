"""
Shipped DFT settings, one folder per DFT code:

    <code>/xc/<xc>.yaml                  functional and numerical settings
    <code>/dispersion/<dispersion>.yaml  dispersion correction
    <code>/relax.yaml                    keys that a relaxation by the code
                                         itself adds (``native_<code>`` tasks)

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from importlib.resources import files

import yaml


def load_settings(
    code: str, xc: str | None, dispersion: str | None, relax: bool = False
) -> dict:
    """
    Shipped settings of one DFT code, merged in the order functional,
    dispersion correction, relaxation.

    Args:
        code: DFT code, e.g. "aims"
        xc: Functional, e.g. "pbe"; None adds nothing
        dispersion: Dispersion correction, e.g. "d3"; None adds nothing
        relax: Add the keys of a relaxation by the code itself

    Returns:
        Settings for the input file of the code
    """
    folder = files("gnrs.energy.presets") / code
    settings = {}
    for key, value in (("xc", xc), ("dispersion", dispersion)):
        if value is None:
            continue
        path = folder / key / f"{value}.yaml"
        if not path.is_file():
            valid = sorted(p.name[:-5] for p in (folder / key).iterdir())
            raise ValueError(f"[{code}] {key} = {value}; use one of {valid}.")
        settings.update(yaml.safe_load(path.read_text()))
    if relax:
        settings.update(yaml.safe_load((folder / "relax.yaml").read_text()))
    return settings
