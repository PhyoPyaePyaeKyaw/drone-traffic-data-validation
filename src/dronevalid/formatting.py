"""Step 1 - reshape DataFromSky trajectory exports from wide to long.

A raw DataFromSky (DFS) row holds 8 vehicle-level columns (Track ID, Type,
Entry Gate, Entry Time [s], Exit Gate, Exit Time [s], Traveled Dist. [m],
Avg. Speed [km/h]) followed by one 6-field block per trajectory point
(x, y, Speed, Tan. Acc., Lat. Acc., Time). Rows have different lengths, so
the file is read with ``csv.reader`` instead of pandas.

The output has one row per vehicle per trajectory point. The only rule
applied is that a point is kept when Entry Time <= Time <= Exit Time of its
own vehicle: DFS stores a few points before the entry gate and after the
exit gate. No vehicle is removed at this step.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

BASE_COL_COUNT = 8
BLOCK_SIZE = 6
BLOCK_FIELDS = [
    "x [m]",
    "y [m]",
    "Speed [km/h]",
    "Tan. Acc. [m/s2]",
    "Lat. Acc. [m/s2]",
    "Time [s]",
]


def _clean(value: str) -> str:
    return value.strip().strip('"').strip()


def iter_long_rows(path: Path) -> Iterator[tuple[list[str], list[str], list[str]]]:
    """Yield (base column names, vehicle fields, point fields) for each kept point."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader)
        base_cols = [_clean(c) for c in header[:BASE_COL_COUNT]]

        for row in reader:
            if len(row) < BASE_COL_COUNT:
                continue
            base = [_clean(v) for v in row[:BASE_COL_COUNT]]
            points = row[BASE_COL_COUNT:]

            entry_time: float | None
            exit_time: float | None
            try:
                entry_time, exit_time = float(base[3]), float(base[5])
            except ValueError:
                entry_time = exit_time = None

            for i in range(0, len(points), BLOCK_SIZE):
                block = points[i : i + BLOCK_SIZE]
                if len(block) < BLOCK_SIZE or all(v.strip() == "" for v in block):
                    continue
                block = [v.strip() for v in block]

                if entry_time is not None and exit_time is not None:
                    try:
                        t = float(block[5])
                    except ValueError:
                        continue
                    if t < entry_time or t > exit_time:
                        continue

                yield base_cols, base, block


def format_file(raw_path: Path, out_path: Path) -> tuple[int, int]:
    """Write the long-format CSV. Returns (vehicles, points)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_points, tracks = 0, set()
    with open(out_path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        header_written = False
        for base_cols, base, block in iter_long_rows(raw_path):
            if not header_written:
                writer.writerow(base_cols + BLOCK_FIELDS)
                header_written = True
            writer.writerow(base + block)
            n_points += 1
            tracks.add(base[0])
    return len(tracks), n_points
