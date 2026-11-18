"""Run the final evaluation with every boost off. Learning step 6.3."""

from __future__ import annotations


def main() -> None:
    """Pseudocode:
        turn off all boosts
        for each held-out clip:
            render the terrain view and all three styles
            calculate prediction, perception and path metrics
        for each stress clip:
            confirm it finishes and record confidence
        write a results table to outputs/
    """
    raise NotImplementedError("Step 6.3")


if __name__ == "__main__":
    main()
