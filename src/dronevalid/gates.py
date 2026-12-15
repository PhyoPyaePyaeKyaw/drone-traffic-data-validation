"""Step 3 - keep through-corridor vehicles and split them by direction.

A vehicle is kept for a direction only when its entry and exit gates match
that direction's gate pair (e.g. Entry Gate R -> Exit Gate R). Turning
vehicles, U-turns and other gate pairs are dropped. Whole vehicles are kept
or dropped; rows are never changed.
"""

from __future__ import annotations

import pandas as pd


def split_by_direction(
    df: pd.DataFrame, gates: dict[str, tuple[str, str]]
) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """Return ({direction: rows}, dropped vehicle counts by gate pair)."""
    kept = pd.Series(False, index=df.index)
    by_direction = {}
    for direction, (entry, exit_) in gates.items():
        mask = (df["Entry Gate"] == entry) & (df["Exit Gate"] == exit_)
        kept |= mask
        by_direction[direction] = df[mask]

    dropped = df[~kept].groupby("Track ID")[["Entry Gate", "Exit Gate"]].first()
    pairs = (dropped["Entry Gate"] + " -> " + dropped["Exit Gate"]).value_counts()
    return by_direction, pairs
