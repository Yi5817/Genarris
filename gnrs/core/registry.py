"""
Task registry for Genarris.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import bisect
import difflib
import importlib
import math
import os
import re
from collections import Counter
from typing import NamedTuple

from gnrs.parser.parser import fill_defaults, load_defaults

_TASK_TYPES = {
    "generation": ("gnrs.generation", "StructureGenerationTask"),
    "energy": ("gnrs.energy", "EnergyCalculationTask"),
    "optimize": ("gnrs.optimize", "GeometryOptimizationTask"),
    "descriptor": ("gnrs.descriptor", "DescriptorEvaluationTask"),
    "cluster": ("gnrs.cluster", "ClusterSelectionTask"),
    "dedup": ("gnrs.deduplication", "DuplicateRemovalTask"),
}

_GENERATORS = {"crystal_generation", "asu_generation", "generation"}

_ENERGY_METHODS = {"maceoff", "uma", "aimnet", "aims", "vasp", "dftb"}

_OPTIMIZERS = {"bfgs", "lbfgs"}

# Codes with their own relaxation: native_aims, native_vasp (submitted jobs)
_NATIVE_CODES = {"aims", "vasp"}

_RIGID_PRESS_OPTIMIZERS = {"rigid_press", "symm_rigid_press"}

_CLUSTERERS = {"ap", "kmeans"}

_SELECTORS = {"center", "window", "score"}

_DESCRIPTORS = {"acsf", "uma_emb"}

_LABEL = re.compile(r"[a-z0-9_]+")


class UnknownTaskError(ValueError):
    """
    Raised for a task name in ``[workflow] tasks`` that no task type handles.
    """


class WorkflowError(ValueError):
    """
    Raised for a config or run state the workflow cannot continue from.
    """


class TaskPending(Exception):
    """
    Raised by a task that waits for submitted jobs. The workflow stops
    without an error and the task runs again on the next ``--restart``.
    """


class TaskSpec(NamedTuple):
    """
    Specification for a single task.

    Args:
        task_type: Task type name (e.g. "dedup", "acsf").
        instance_id: Unique ID for folders and restart tracking.
        module: Module of the task class.
        class_name: Name of the task class.
        extra_args: Extra args for the task constructor.
        sections: Config sections the task reads its settings from: its own
            type and the method sections named by ``extra_args`` (e.g.
            ``bfgs`` and ``maceoff`` for ``bfgs_maceoff``), plus per-instance
            overrides under ``instance_id``.
    """

    task_type: str
    instance_id: str
    module: str
    class_name: str
    extra_args: tuple
    sections: tuple[str, ...]

    @property
    def cls(self) -> type:
        """
        Task class, imported on first use so that resolving needs no MPI.
        """
        return _import_class(self.module, self.class_name)


def resolve_tasks(task_list: list[str]) -> list[TaskSpec]:
    """
    Resolve a full workflow task list into `TaskSpec` objects.

    A labeled entry ``type@label`` keeps that as its id. Unlabeled duplicates
    are auto-indexed (e.g. "dedup_1", "dedup_2").

    Args:
        task_list: Raw task names from `config["workflow"]["tasks"]`.

    Returns:
        List of TaskSpec objects.

    Raises:
        WorkflowError: For an invalid or repeated label.
    """
    counts = Counter(name.strip().lower() for name in task_list if "@" not in name)
    seen = {}
    specs = []

    for raw_name in task_list:
        (module, class_name), extra_args = resolve_task(raw_name)
        task_type, labeled, label = raw_name.strip().partition("@")
        task_type = task_type.lower()

        if labeled:
            if not _LABEL.fullmatch(label):
                raise WorkflowError(
                    f"Task '{raw_name.strip()}' has an invalid label. Labels are "
                    "lower-case letters, digits and underscores, e.g. dedup@asu."
                )
            instance_id = f"{task_type}@{label}"
            if any(spec.instance_id == instance_id for spec in specs):
                raise WorkflowError(
                    f"Task '{instance_id}' appears twice in [workflow] tasks. "
                    "Labels must be unique."
                )
        elif counts[task_type] > 1:
            idx = seen.get(task_type, 0) + 1
            seen[task_type] = idx
            instance_id = f"{task_type}_{idx}"
        else:
            instance_id = task_type

        sections = tuple(dict.fromkeys((task_type, *extra_args, instance_id)))
        specs.append(
            TaskSpec(task_type, instance_id, module, class_name, extra_args, sections)
        )

    return specs


def check_tasks(config: dict, until: str | None = None) -> list[str]:
    """
    Validate ``[workflow] tasks`` and the sections that refer to its entries.

    Args:
        config: Parsed config.
        until: Instance id given with ``--until``, if any.

    Returns:
        Warnings to show the user.

    Raises:
        WorkflowError: If the task list, a label, an instance section or
            ``until`` is invalid.
    """
    tasks = config.get("workflow", {}).get("tasks")
    if not tasks:
        raise WorkflowError(
            "[workflow] tasks is required: the ordered list of tasks, "
            "e.g. ['crystal_generation', 'symm_rigid_press']."
        )
    if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
        raise WorkflowError(
            "[workflow] tasks is not a list of task names (got a "
            f"{type(tasks).__name__}). Put comments on their own line, not after "
            "a value."
        )
    specs = resolve_tasks(tasks)
    ids = [spec.instance_id for spec in specs]

    for section in config:
        if "@" in section and section not in ids:
            message = f"[{section}] matches no task in [workflow] tasks."
            for hint in difflib.get_close_matches(section, ids, n=1):
                message += f" Did you mean [{hint}]?"
            raise WorkflowError(message)
    if until is not None and until not in ids:
        raise WorkflowError(not_a_task("--until", until, ids))

    labeled = {spec.task_type for spec in specs if "@" in spec.instance_id}
    numbered = Counter(
        spec.task_type
        for spec in specs
        if "@" not in spec.instance_id and spec.instance_id != spec.task_type
    )
    return [
        f"{task_type} appears both labeled and unlabeled; the unlabeled ones are "
        f"numbered {', '.join(f'{task_type}_{i}' for i in range(1, n + 1))}. "
        "Label every repeated task."
        for task_type, n in sorted(numbered.items())
        if task_type in labeled
    ]


def not_a_task(flag: str, name: str, ids: list[str]) -> str:
    """
    Message for a CLI flag that names no task of the workflow.

    Args:
        flag: The flag, e.g. ``--until``.
        name: The value given.
        ids: Instance ids of the workflow.
    """
    return f"{flag} {name} is not a task in [workflow] tasks. Tasks: {', '.join(ids)}"


def resolve_task(task_name: str) -> tuple[tuple[str, str], tuple]:
    """
    Resolve a config task name into ((module, class_name), extra_args).

    Args:
        task_name: Task name from the config file, with or without a label.
    """
    name = task_name.strip().lower().partition("@")[0]

    # 1) generation: crystal_generation, asu_generation, generation (3.x name)
    if name in _GENERATORS:
        return _TASK_TYPES["generation"], (name,)

    # 2) rigid press optimizers: rigid_press, symm_rigid_press
    if name in _RIGID_PRESS_OPTIMIZERS:
        return _TASK_TYPES["optimize"], (name,)

    # duplicate removal
    if name == "dedup":
        return _TASK_TYPES["dedup"], ()

    # selection on the whole pool: window, score (center needs clusters)
    if name in _SELECTORS - {"center"}:
        return _TASK_TYPES["cluster"], (name,)

    # 3) optimizer + energy: bfgs_maceoff, lbfgs_uma, ...
    for opt in _OPTIMIZERS:
        prefix = opt + "_"
        if name.startswith(prefix):
            energy_method = name[len(prefix) :]
            if energy_method in _ENERGY_METHODS:
                return _TASK_TYPES["optimize"], (opt, energy_method)

    # relaxation by the DFT code itself: native_aims, native_vasp
    if name.startswith("native_") and name[7:] in _NATIVE_CODES:
        return _TASK_TYPES["optimize"], ("native", name[7:])

    # 4) SPE: maceoff, uma, vasp, ...
    if name in _ENERGY_METHODS:
        return _TASK_TYPES["energy"], (name,)

    # 5) descriptor: acsf, ...
    if name in _DESCRIPTORS:
        return _TASK_TYPES["descriptor"], (name,)

    # 6) cluster + selection: ap_center, kmeans_window, ...
    for cm in _CLUSTERERS:
        prefix = cm + "_"
        if name.startswith(prefix):
            selection = name[len(prefix) :]
            if selection in _SELECTORS:
                return _TASK_TYPES["cluster"], (cm, selection)

    raise UnknownTaskError(
        f"Unknown task: {task_name}. Could not resolve to any registered task "
        "type. Task names are 'type' or 'type@label'."
    )


def _import_class(module_path: str, class_name: str):
    """
    Import and return a class from the given module path.
    """
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


# Sections that forward extra keys to a library; listed keys are still checked.
OPEN_SECTIONS = (
    "experimental_structure",
    "bfgs",
    "lbfgs",
    "kmeans",
    "slurm",
)

# Types of required keys; other keys take the type of their default.
_REQUIRED_TYPES = {
    ("master", "z"): int,
    ("crystal_generation", "num_structures_per_spg"): int,
    ("generation", "num_structures_per_spg"): int,
    ("asu_generation", "num_asus"): int,
    ("asu_generation", "stoichiometry"): list,
    ("window", "energy_window"): float,
    ("window", "z"): int,
}

# Method section -> keys whose value names an info key an earlier task writes
_CONSUMES = {
    "dedup": ("energy_key",),
    "ap": ("feature_name",),
    "kmeans": ("feature_name",),
    "center": ("cluster_key", "energy_key"),
    "window": ("cluster_key", "energy_key"),
    "score": ("cluster_key", "energy_key"),
}

_GPU_METHODS = {"uma", "maceoff", "aimnet", "uma_emb"}

# [crystal_generation] spg_distribution_type names that cgenarris knows
_SPG_DISTRIBUTIONS = ("standard", "uniform", "chiral", "racemic", "csd")

# [dedup] method -> pool kind it compares (classes: gnrs.deduplication.matchers)
_DEDUP_METHODS = {"pymatgen": "crystal", "rmsd": "asu", "ccdc": "crystal"}


def check_workflow(
    config: dict,
    until: str | None = None,
    size: int | None = None,
    restart: bool = False,
) -> tuple[list[TaskSpec], list[str], list[str]]:
    """
    Validate the config before anything runs: the task list (``check_tasks``),
    every key against ``defaults.yaml`` (which also fills the defaults),
    required keys and files, and a walk over the task list that tracks the
    pool kind (``asu`` or ``crystal``) and the info keys written.

    Args:
        config: Parsed config, updated in place with the defaults.
        until: Instance id given with ``--until``, if any.
        size: Number of MPI processes; ``None`` skips the check.
        restart: A restart reads the molecule copies of the previous run, so
            the molecule files need not exist.

    Returns:
        The task specs, the pool kind each task gets, and warnings.

    Raises:
        WorkflowError: With the first problem found.
    """
    warnings = check_tasks(config, until)
    specs = resolve_tasks(config["workflow"]["tasks"])
    sections = ["master", *(s for spec in specs for s in spec.sections)]
    defaults = fill_defaults(config, sections)
    warnings += _check_keys(config, specs, defaults)
    if "experimental_structure" in config:
        sections.append("experimental_structure")
    for section in dict.fromkeys(sections):
        # Every task that reads the section must get the key, base or instance
        settings = [
            merge_settings(config, spec, section)
            for spec in specs
            if section in spec.sections
        ] or [config[section]]
        for key, value in defaults.get(section, {}).items():
            if value == "required" and any(s.get(key) is None for s in settings):
                raise WorkflowError(f"[{section}] {key} is required.")
    _check_files(config, restart)
    if size == 1 and any(spec.task_type in _GENERATORS for spec in specs):
        warnings.append("Running on 1 MPI process. Use mpirun -np N for a real run.")
    return specs, _walk_pools(config, specs), warnings


def gpu_tasks(config: dict, specs: list[TaskSpec]) -> list[str]:
    """
    Instance ids of the tasks that need a GPU.
    """
    return [
        spec.instance_id
        for spec in specs
        if _GPU_METHODS & {spec.task_type, *spec.extra_args}
        or (
            spec.task_type == "symm_rigid_press"
            and merge_settings(config, spec, "symm_rigid_press").get("batch_size", 0)
            > 0
        )
    ]


def merge_settings(config: dict, spec: TaskSpec, section: str) -> dict:
    """
    Settings of one section a task reads: ``[section]`` (defaults filled)
    updated by the instance section's flat keys that belong to it (keys of
    its table; for an open section also keys of no other table of the task)
    and then by its nested dict there. The instance section is the one named
    after the task (``[dedup@asu]``, ``[bfgs_maceoff]``), unless that name is
    itself a method section (``[dedup]``).
    """
    tables = load_defaults()
    override = {}
    if spec.instance_id not in tables:
        override = config.get(spec.instance_id, {})
    others = {k for s in spec.sections if s != section for k in tables.get(s, {})}
    flat = {
        k: v
        for k, v in override.items()
        if not (k in spec.sections and isinstance(v, dict))
        and (
            k in tables.get(section, {})
            or (section in OPEN_SECTIONS and k not in others)
        )
    }
    return {**config.get(section, {}), **flat, **override.get(section, {})}


def _check_keys(config: dict, specs: list[TaskSpec], defaults: dict) -> list[str]:
    """
    Reject unknown keys and wrong types in every section; warn about an
    unknown section. An instance section is checked against the tables of
    the method sections of its task, nested dicts against their own table.
    """
    by_id = {spec.instance_id: spec for spec in specs}
    warnings = []
    for section, options in config.items():
        if section in defaults:
            _check_section(section, options, [section], defaults)
        elif section in by_id:
            tables = [s for s in by_id[section].sections if s in defaults]
            flat = {}
            for key, value in options.items():
                if key in tables and isinstance(value, dict):
                    _check_section(section, value, [key], defaults, f"{key}.")
                else:
                    flat[key] = value
            _check_section(section, flat, tables, defaults)
        else:
            message = f"[{section}] is not a section Genarris reads."
            for hint in difflib.get_close_matches(section, [*defaults, *by_id], n=1):
                message += f" Did you mean [{hint}]?"
            warnings.append(message)
    return warnings


def _check_section(
    label: str, options: dict, tables: list[str], defaults: dict, prefix: str = ""
) -> None:
    """
    Check the keys of one section against the key tables of ``tables``.
    """
    known = {k: (t, v) for t in tables for k, v in defaults[t].items()}
    is_open = any(t in OPEN_SECTIONS for t in tables)
    for key, value in options.items():
        if key not in known:
            if is_open:
                continue
            message = f"[{label}] {prefix}{key} is not an option."
            for hint in difflib.get_close_matches(key, known, n=1):
                message += f" Did you mean {hint}?"
            raise WorkflowError(message)
        table, default = known[key]
        expected = _REQUIRED_TYPES.get((table, key))
        if expected is None and default not in ("required", None):
            expected = type(default)
        if expected in (None, str) or value is None:
            continue
        accepted = (expected, int) if expected is float else (expected,)
        ok = (
            expected is bool if isinstance(value, bool) else isinstance(value, accepted)
        )
        if not ok:
            article = "an" if expected.__name__[0] in "aeiou" else "a"
            raise WorkflowError(
                f"[{label}] {prefix}{key} must be {article} {expected.__name__}, got "
                f"{value!r} ({type(value).__name__})."
            )


def _check_dft(config: dict, spec: TaskSpec) -> None:
    """
    Check the settings of a task that runs FHI-aims or VASP.
    """
    code = spec.extra_args[-1] if spec.extra_args else None
    if code not in _NATIVE_CODES:
        return
    iid = spec.instance_id
    settings = merge_settings(config, spec, code)
    if settings["mpi_launcher"] != "none" and settings.get("num_cores") is None:
        raise WorkflowError(
            f"[{code}] num_cores is required for {iid} unless mpi_launcher = none."
        )
    optimizer = spec.extra_args[0] if spec.module == "gnrs.optimize" else None
    submits = optimizer == "native" or (optimizer is None and settings["submit"])
    if submits and config.get("slurm", {}).get("time") is None:
        raise WorkflowError(f"[slurm] time is required: {iid} submits SLURM jobs.")
    if code == "vasp" and settings.get("xc") and optimizer in _OPTIMIZERS:
        raise WorkflowError(
            f"{iid} takes the VASP settings from [vasp] energy_settings_path, not "
            "from xc. Use native_vasp, or remove xc."
        )
    if code == "vasp" and submits and not settings.get("xc"):
        raise WorkflowError(f"[vasp] xc is required: {iid} submits SLURM jobs.")


def _check_files(config: dict, restart: bool) -> None:
    """
    ``molecule_path`` is a list of files that exist (unless restarting), and
    so is the experimental structure.
    """
    paths = config["master"]["molecule_path"]
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        raise WorkflowError(
            '[master] molecule_path must be a list of file paths, e.g. ["aspirin.xyz"].'
        )
    files = [] if restart else [("master", "molecule_path", p) for p in paths]
    if "experimental_structure" in config:
        files.append(
            ("experimental_structure", "path", config["experimental_structure"]["path"])
        )
    for section, key, path in files:
        if not os.path.isfile(path):
            where = "" if os.path.isabs(path) else f" (relative to {os.getcwd()})"
            raise WorkflowError(f"[{section}] {key}: file not found: {path}{where}.")


def _lattice_error(lattice: object, spg: object) -> str | None:
    """
    Why the fixed cell ``[a, b, c, alpha, beta, gamma]`` cannot hold the
    space groups ``spg``; None if it can.
    """
    if not (
        isinstance(lattice, list)
        and len(lattice) == 6
        and all(isinstance(v, (int, float)) and v > 0 for v in lattice)
    ):
        return "give [a, b, c, alpha, beta, gamma] in Angstrom and degrees."
    if not isinstance(spg, list):
        # cgenarris skips the space groups of a distribution that do not fit
        return None
    a, b, c, alpha, beta, gamma = lattice

    def eq(x: float, y: float) -> bool:
        return math.isclose(x, y, rel_tol=1e-3)

    right = eq(alpha, 90) and eq(beta, 90) and eq(gamma, 90)
    # Cell settings of cgenarris, by space group number
    families = (
        ("triclinic", True),
        ("monoclinic (alpha = gamma = 90)", eq(alpha, 90) and eq(gamma, 90)),
        ("orthorhombic (all angles 90)", right),
        ("tetragonal (a = b, all angles 90)", right and eq(a, b)),
        (
            "trigonal or hexagonal (a = b, alpha = beta = 90, gamma = 120)",
            eq(a, b) and eq(alpha, 90) and eq(beta, 90) and eq(gamma, 120),
        ),
        ("cubic (a = b = c, all angles 90)", right and eq(a, b) and eq(b, c)),
    )
    for number in spg:
        name, fits = families[bisect.bisect_left((2, 15, 74, 142, 194), number)]
        if not fits:
            return f"space group {number} needs a {name} cell."
    return None


def _walk_pools(config: dict, specs: list[TaskSpec]) -> list[str]:
    """
    Walk the task list with the pool kind and the info keys written so far
    (design 5.2). Returns the kind each task gets.
    """
    molecules = len(config["master"]["molecule_path"])
    kind, keys, kinds = None, set(), []
    for pos, spec in enumerate(specs, 1):
        task_type, iid = spec.task_type, spec.instance_id
        task = f"{iid} (task {pos})"
        if task_type == "asu_generation":
            stoic = merge_settings(config, spec, task_type)["stoichiometry"]
            if len(stoic) != molecules:
                raise WorkflowError(
                    "[asu_generation] stoichiometry needs one entry per molecule in "
                    "[master] molecule_path, e.g. [1, 1]."
                )
            kind, keys = "asu", set()
        elif task_type in _GENERATORS:
            if kind == "crystal":
                raise WorkflowError(
                    f"{task} cannot generate crystals from a crystal pool. Put it "
                    "first or after asu_generation."
                )
            if molecules > 1 and kind != "asu":
                raise WorkflowError(
                    f"[master] molecule_path lists {molecules} molecules, but "
                    f"{task_type} does not follow asu_generation. Put asu_generation "
                    f"before {task_type}."
                )
            stoic = merge_settings(config, spec, task_type)["stoichiometry"]
            if len(stoic) != molecules:
                raise WorkflowError(
                    f"[{task_type}] stoichiometry needs one entry per molecule in "
                    "[master] molecule_path, e.g. [1, 1]."
                )
            spg = merge_settings(config, spec, task_type)["spg_distribution_type"]
            if isinstance(spg, list):
                valid = all(isinstance(n, int) and 1 <= n <= 230 for n in spg) and spg
            else:
                valid = spg in _SPG_DISTRIBUTIONS
            if not valid:
                raise WorkflowError(
                    f"[{task_type}] spg_distribution_type = {spg!r}: use "
                    f"{', '.join(_SPG_DISTRIBUTIONS)}, or a list of space group "
                    "numbers from 1 to 230, e.g. [2, 14]."
                )
            lattice = merge_settings(config, spec, task_type).get("lattice")
            error = None if lattice is None else _lattice_error(lattice, spg)
            if error:
                raise WorkflowError(f"[{task_type}] lattice = {lattice}: {error}")
            keys = {"spg"} | ({"asu"} if kind == "asu" else set())
            kind = "crystal"
        elif kind is None:
            optimizer = spec.extra_args[0] if spec.module == "gnrs.optimize" else None
            if optimizer and merge_settings(config, spec, optimizer).get("struct_path"):
                kind = "crystal"
            else:
                raise WorkflowError(
                    "[workflow] tasks must start with crystal_generation or "
                    f"asu_generation, got '{iid}'."
                )
        if task_type in _RIGID_PRESS_OPTIMIZERS and kind == "asu":
            raise WorkflowError(
                f"{task} needs crystals, but the pool holds ASUs from "
                "asu_generation. Move it after crystal_generation."
            )
        if "score" in spec.extra_args and kind == "asu":
            raise WorkflowError(
                f"{task} scores by density, but the pool holds ASUs from "
                "asu_generation. Use window, or move it after crystal_generation."
            )
        _check_dft(config, spec)
        if task_type == "dedup":
            method = merge_settings(config, spec, task_type).get("method")
            if method is not None and _DEDUP_METHODS.get(method) != kind:
                valid = ", ".join(m for m, k in _DEDUP_METHODS.items() if k == kind)
                raise WorkflowError(
                    f"[{iid}] method = {method} is not a dedup method for a pool "
                    f"of {kind}s. Use: {valid}."
                )
        for section in spec.sections:
            if section not in _CONSUMES:
                continue
            settings = merge_settings(config, spec, section)
            if settings.get("group_by_asu") and "asu" not in keys:
                raise WorkflowError(
                    f"[{section}] group_by_asu = True, but the pool of {task} "
                    "holds no crystals built from ASUs. Put it after a "
                    "crystal_generation that follows asu_generation."
                )
            for key in _CONSUMES[section]:
                value = settings.get(key)
                if value is not None and value not in keys:
                    raise WorkflowError(
                        f"[{section}] {key} = {value}, but no {value} task runs "
                        f"before {iid}."
                    )
            if section in _CLUSTERERS:
                keys.add(section)
                # The cluster task deletes the feature after it has the labels
                keys.discard(settings.get("feature_name"))
        if spec.module == "gnrs.energy" or (
            len(spec.extra_args) == 2 and spec.module == "gnrs.optimize"
        ):
            keys.add(task_type)
        elif spec.module == "gnrs.descriptor":
            # With pca the task deletes the full descriptor
            pca = merge_settings(config, spec, task_type).get("pca")
            keys.add(f"{task_type}_pca" if pca else task_type)
        kinds.append(kind)

    if "crystal" in kinds and config["master"].get("z") is None:
        raise WorkflowError(
            "[master] z is required for crystal_generation: the number of ASUs "
            "per unit cell."
        )
    return kinds
