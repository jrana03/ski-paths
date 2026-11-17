"""Create the skier movement dataset from videos. Learning step 4.6."""

from __future__ import annotations


def main() -> None:
    """Pseudocode:
        for each development video:
            for each usable shot:
                run perception, geometry, detection and tracking
                keep only high-confidence ground trajectories
                save them with their source video name
        print counts of tracks, total seconds and rejected tracks
    """
    raise NotImplementedError("Step 4.6")


if __name__ == "__main__":
    main()
