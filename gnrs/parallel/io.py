"""
This module provides functionality for reading and writing parallel data.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import errno
import hashlib
import logging
import os
from contextlib import suppress
from itertools import islice
from typing import TYPE_CHECKING, TextIO

from ase import Atoms
from ase.io.jsonio import decode, encode

import gnrs.parallel as gp

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)


def read_geometry_out(file_path: str) -> dict:
    """
    Master process reads geometry file and scatters data to other processes.

    Args:
        file_path: Path to the geometry output file

    Returns:
        Dictionary mapping IDs to Atoms objects.
    """
    str_data = _scatter_file(file_path, _geometry_blocks)
    struct_dict = {}
    for str_geo in str_data:
        xtal = str2atoms(str_geo.split("\n"))
        if xtal is not None:
            name = hashlib.blake2b(str_geo.encode(), digest_size=8).hexdigest()
            struct_dict[name] = xtal

    return struct_dict


def str2atoms(geometry_str: list) -> Atoms | None:
    """
    Constructs Atoms object from aims geometry format.

    Args:
        geometry_string: List of strings containing geometry data

    Returns:
        ASE Atoms object representing the crystal structure
    """
    species, cell, pos, spg, asu = [], [], [], None, None

    for line in geometry_str:
        sline = line.split()
        if not sline:
            continue

        if "lattice_vector" in line:
            cell.append([float(x) for x in sline[1:4]])
        elif sline[0] == "atom":
            pos.append([float(x) for x in sline[1:4]])
            species.append(sline[4])
        elif "SPGLIB_detected_spacegroup" in line:
            spg = int(sline[-1])
            if spg == 0:
                return None
        elif sline[0] == "#asu":
            asu = sline[-1]

    # Asymmetric units have no lattice vectors
    xtal = Atoms(symbols=species, positions=pos, cell=cell or None, pbc=bool(cell))
    if spg is not None:
        xtal.info["spg"] = spg
    if asu is not None:
        xtal.info["asu"] = asu

    return xtal


def encode_struct(name: str, xtal: Atoms) -> str:
    """
    Serialize one structure as a line of a structures.json file.

    Args:
        name: Structure ID
        xtal: Structure

    Returns:
        ``"name": <ase json>,`` followed by a newline
    """
    return f'"{name}": {encode(xtal)},\n'


def decode_struct(line: str) -> tuple[str, Atoms]:
    """
    Parse a line written by ``encode_struct``.

    Args:
        line: One structure line, with or without the trailing comma

    Returns:
        Structure ID and structure
    """
    name, xtal = line.split(":", 1)
    return name.strip().strip('"'), decode(xtal.strip().rstrip(","))


def write_parallel(file_path: str, struct_dict: dict) -> None:
    """
    Convert structures to JSON strings, gather and store to file.

    The file is written to ``<file_path>.tmp`` and then renamed, so a crash
    mid-write never leaves a truncated file. An empty pool writes ``{}``.

    Args:
        file_path: Path to output file
        struct_dict: Dictionary of structures to write
    """
    str_list = [encode_struct(k, v) for k, v in struct_dict.items()]
    if not gp.is_master:
        gp.comm.send(str_list, dest=0)
        return

    tmp_path = file_path + ".tmp"
    try:
        with open(tmp_path, "w") as wfile:
            wfile.write("{\n")
            # One rank at a time, so rank 0 never holds the whole pool
            last, n_structs = "", 0
            for rank in range(gp.size):
                if rank:
                    str_list = gp.comm.recv(source=rank)
                if str_list:
                    wfile.write(last)
                    wfile.writelines(str_list[:-1])
                    last = str_list[-1]
                    n_structs += len(str_list)
            # The last structure has no trailing comma
            wfile.write(last[:-2] + "\n" if last else "")
            wfile.write("}")
            logger.info(f"Wrote {n_structs} structures to file")
            wfile.flush()
            os.fsync(wfile.fileno())
        os.replace(tmp_path, file_path)
    except OSError as exc:
        with suppress(OSError):
            os.remove(tmp_path)
        if exc.errno == errno.ENOSPC:
            exc.add_note(f"No space left to write {file_path}; ")
        raise


def read_parallel(file_path: str) -> dict:
    """
    Reads JSON database of structures and scatters it to all processes.

    Args:
        file_path: Path to JSON file

    Returns:
        Dictionary mapping IDs to Atoms objects
    """
    logger.info(f"Reading structures from {file_path}")

    str_list = _scatter_file(file_path, _struct_lines)
    return dict(decode_struct(str_struct) for str_struct in str_list)


def _struct_lines(rfile: TextIO) -> Iterator[str]:
    """
    Structure lines of a structures.json file: all but the two brace lines.
    """
    next(rfile)
    for line in rfile:
        if line.strip() != "}":
            yield line


def _geometry_blocks(gfile: TextIO) -> Iterator[str]:
    """
    Structure blocks of a geometry.out file: the text before every end mark.
    """
    block = ""
    for line in gfile:
        before, mark, after = line.partition("#######  END  STRUCTURE #######")
        block += before
        if mark:
            yield block
            block = after


def _scatter_file(
    file_path: str, items: Callable[[TextIO], Iterator[str]]
) -> list[str]:
    """
    Read the items of a file on rank 0 and share them evenly, in file order,
    between the ranks. Rank 0 reads the file twice, first to count the items,
    and holds the items of one rank at a time. Collective.

    Args:
        file_path: Path to the file
        items: Yields the items of the open file

    Returns:
        Items of this rank
    """
    if not gp.is_master:
        return gp.comm.recv(source=0)
    with open(file_path) as rfile:
        ave, res = divmod(sum(1 for _ in items(rfile)), gp.size)
        rfile.seek(0)
        stream = items(rfile)
        # The first ``res`` ranks get one extra item
        mine = list(islice(stream, ave + (res > 0)))
        for rank in range(1, gp.size):
            gp.comm.send(list(islice(stream, ave + (rank < res))), dest=rank)
    return mine
