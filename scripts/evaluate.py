"""Run the final evaluation with every boost off. Learning step 7.3."""

from __future__ import annotations


def main() -> None:
    """Pseudocode:
        turn off all boosts
        for each held-out clip:
            render it with run_pipeline
            calculate perception, prediction, terrain and avoidance metrics
        for each stress clip:
            confirm it finishes and record confidence
        write a results table to outputs/
    """
    raise NotImplementedError("Step 7.3")


if __name__ == "__main__":
    main()
