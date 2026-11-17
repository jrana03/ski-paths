"""Save slow per-frame model outputs so that later stages can iterate quickly.

Learning step 1.7.
"""

from __future__ import annotations


def cached_stage(cache_dir: str, video_id: str, stage_name: str, settings: dict, compute):
    """Return a saved result if one exists, otherwise compute and save it.

    Pseudocode:
        key = hash of (video_id, stage_name, settings)
        file = cache_dir / video_id / stage_name-key
        if file exists:
            return its contents
        result = compute()
        save result to file
        return result
    """
    raise NotImplementedError("Step 1.7")
