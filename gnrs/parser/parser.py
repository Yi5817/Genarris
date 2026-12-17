"""
This module provides functionality for parsing user settings from config files.

This source code is licensed under the BSD-3-Clause license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

__author__ = ["Yi Yang", "Rithwik Tom"]
__email__ = "yiy5@andrew.cmu.edu"
__group__ = "https://www.noamarom.com/"

import json
import logging
import os
from ast import literal_eval
from configparser import ConfigParser
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)

# Genarris 3.x names of the [center] and [window] keys
_ALIASES = {
    "filter": "energy_key",
    "cluster_name": "cluster_key",
    "n_structs_per_cluster": "max_structs",
}


class UserSettingsParser:
    """
    Parser for loading and validating user settings from config files.
    """

    def __init__(self, config_path: str) -> None:
        """
        Initialize parser with path to config file.

        Args:
            config_path: Path to configuration file
        """
        logger.debug("Parsing Genarris input file")
        self.config_path = config_path
        self.config = {}

        if not os.path.exists(self.config_path):
            raise FileNotFoundError(
                f"Input configuration file was not found: {self.config_path}"
            )

    def load_config(self) -> dict:
        """
        Load and validate user settings from config file.

        Returns:
            Dictionary containing user settings.
        """
        # Load from conf/ini file
        if self.config_path.endswith(("conf", "ini")):
            logger.debug("Reading input from conf/ini file")
            self.config = self.load_settings_config_parser()

        # Load from json file
        elif self.config_path.endswith("json"):
            logger.debug("Reading input from json file")
            self.config = self.load_settings_from_json()

        # Load from yaml file
        elif self.config_path.endswith(("yaml", "yml")):
            logger.debug("Reading input from yaml file")
            self.config = self.load_settings_from_yaml()

        else:
            raise ValueError(
                "Genarris supports only json/yaml/config file. "
                "File extension should be json/yaml/yml/conf/ini"
            )

        self.config = {
            section: {
                str(option).lower(): value for option, value in (options or {}).items()
            }
            for section, options in self.config.items()
        }
        for section in ("center", "window"):
            options = self.config.get(section, {})
            for old, new in _ALIASES.items():
                if old in options:
                    options.setdefault(new, options.pop(old))
        # 3.x: [center] filter = center selected the exemplar; now energy_key unset
        if self.config.get("center", {}).get("energy_key") == "center":
            del self.config["center"]["energy_key"]
        return self.config

    def load_settings_config_parser(self) -> dict:
        """
        Load settings from conf/ini file using ConfigParser.

        Returns:
            Dictionary containing parsed settings
        """
        settings_dict: dict = {}
        config = ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
        # Read config
        with open(self.config_path) as config_file:
            config.read_file(config_file)

        # Convert to dict, handling type conversion
        for section in config.sections():
            section_dict = {}
            for option in config.options(section):
                section_dict[option] = parse_value(config.get(section, option))
            settings_dict[section] = section_dict

        return settings_dict

    def load_settings_from_json(self) -> dict:
        """
        Load settings from JSON file.

        Returns:
            Dictionary containing parsed settings
        """
        with open(self.config_path) as config_file:
            return json.load(config_file)

    def load_settings_from_yaml(self) -> dict:
        """
        Load settings from YAML file.

        Returns:
            Dictionary containing parsed settings
        """
        with open(self.config_path) as config_file:
            return yaml.safe_load(config_file)


def parse_value(text: str) -> object:
    """
    Value of one INI option or ``--set`` flag: a Python literal, else a
    boolean word, else the raw string.
    """
    try:
        return literal_eval(text)
    except (SyntaxError, ValueError):
        return ConfigParser.BOOLEAN_STATES.get(text.lower(), text)


def apply_overrides(config: dict, overrides: dict) -> None:
    """
    Apply ``--set`` overrides, ``{"section.key": value}``, to the config.
    """
    for key, value in overrides.items():
        section, _, option = key.partition(".")
        config.setdefault(section, {})[option] = value


@cache
def load_defaults() -> dict:
    """
    Load the default settings from the package ``defaults.yaml``.
    """
    return yaml.safe_load(files("gnrs.parser").joinpath("defaults.yaml").read_text())


def fill_defaults(config: dict, sections: Iterable[str]) -> dict:
    """
    Fill the defaults into the sections the run reads and into every section
    the user wrote, creating missing sections. ``null`` keys are not written:
    the code that reads them supplies the default.

    Args:
        config: Parsed config, updated in place.
        sections: Sections the tasks of the workflow read.

    Returns:
        The defaults, by section.
    """
    defaults = load_defaults()
    for section in dict.fromkeys((*sections, *config)):
        if section not in defaults:
            continue
        options = config.setdefault(section, {})
        for option, value in defaults[section].items():
            if option not in options and value not in ("required", None):
                options[option] = value
    return defaults
