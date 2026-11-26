"""Save slow per-frame model outputs so that later stages can iterate quickly.

Learning step 1.7.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path


def cache_key(video_id: str, stage_name: str, settings: dict) -> str:
    """A short hash that changes whenever anything affecting the result changes."""
    # sort_keys makes the JSON identical for equal dicts; default=str handles non-JSON values such as paths.
    payload = json.dumps({"video": video_id, "stage": stage_name, "settings": settings}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def cached_stage(cache_dir: str, video_id: str, stage_name: str, settings: dict, compute):
    """Return a saved result if one exists, otherwise compute and save it."""
    key = cache_key(video_id, stage_name, settings)
    # One folder per video, one pickle file per stage and settings hash.
    path = Path(cache_dir) / video_id / f"{stage_name}-{key}.pkl"
    if path.exists():
        with open(path, "rb") as file:
            return pickle.load(file)

    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so an interrupted run never leaves half a cache file.
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as file:
        pickle.dump(result, file)
    os.replace(temporary, path)
    return result
