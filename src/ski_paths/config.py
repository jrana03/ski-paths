"""Load settings from configs/. Learning step 0.4."""

from __future__ import annotations


def load_config(path: str) -> dict:
    """Return the settings in a YAML file.

    Pseudocode:
        open the file
        parse it with a YAML library
        return the nested dictionary
    """
    raise NotImplementedError("Step 0.4")


def load_styles(path: str) -> dict:
    """Return per-style planner preferences, keyed by SkiStyle.

    Pseudocode:
        parsed = parse the YAML file
        check every SkiStyle has an entry
        return a dictionary from SkiStyle to its weights
    """
    raise NotImplementedError("Step 0.4")
