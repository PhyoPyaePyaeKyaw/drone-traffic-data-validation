"""Generate a small synthetic sample in DataFromSky (DFS) export format.

No real survey data is used. Vehicles travel along a straight 120 m
corridor: eastbound (Entry Gate R -> Exit Gate R) and westbound
(Entry Gate L -> Exit Gate L). Some vehicles stop at a red signal halfway
along, and a few U-turn (Entry Gate L -> U Turn) so the gate filter has
something to drop.

    uv run python examples/make_synthetic.py

writes examples/raw/site_a/video_1_trajectory.csv (30 min) and
video_2_trajectory.csv (15 min), which config/example.json points to.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

LENGTH_M = 120.0
DT = 0.5  # 2 points per second (real DFS exports are ~30 per second)
CYCLE_S, RED_S = 90.0, 40.0  # signal cycle at the stop line (60 m)
OUT = Path(__file__).parent / "raw" / "site_a"
HEADER = (
    "Track ID, Type, Entry Gate, Entry Time [s], Exit Gate, Exit Time [s], "
    "Traveled Dist. [m], Avg. Speed [km/h], Trajectory(x [m], y [m], Speed [km/h], "
    "Tan. Acc. [ms-2], Lat. Acc. [ms-2], Time [s]"
)


def simulate(rng: np.random.Generator, t_entry: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance along the corridor and speed (m/s) at each time step."""
    v_free = rng.uniform(6.0, 12.0)
    s, t = 0.0, t_entry
    times, dist, speed = [], [], []
    while s < LENGTH_M:
        red = (t % CYCLE_S) < RED_S
        v = 0.0 if (red and 50.0 <= s < 60.0) else v_free
        times.append(t)
        dist.append(s)
        speed.append(v)
        s += v * DT
        t += DT
    return np.array(times), np.column_stack([dist, speed])


def make_video(path: Path, duration_s: float, seed: int) -> int:
    rng = np.random.default_rng(seed)
    rows, track = [], 0
    for direction, entry_gate, exit_gate, y0, sign in [
        ("E", "Entry Gate R", "Exit Gate R", 0.0, 1.0),
        ("W", "Entry Gate L", "Exit Gate L", 8.0, -1.0),
    ]:
        t = rng.exponential(8.0)
        while t < duration_s - 60.0:
            track += 1
            times, ds = simulate(rng, t)
            x = (0.0 if sign > 0 else LENGTH_M) + sign * ds[:, 0]
            x += rng.normal(0, 0.15, len(x))  # tracking noise
            y = y0 + rng.normal(0, 0.15, len(x))
            exit_ = exit_gate
            if direction == "W" and rng.random() < 0.05:
                exit_ = "U Turn"
            kmh = ds[:, 1] * 3.6
            dist = ds[-1, 0]
            travel = times[-1] - times[0]
            base = [
                track,
                "Car" if rng.random() < 0.7 else "Motorcycle",
                entry_gate,
                f"{times[0]:.6f}",
                exit_,
                f"{times[-1]:.6f}",
                f"{dist:.2f}",
                f"{dist / travel * 3.6:.6f}",
            ]
            pts = []
            for xi, yi, vi, ti in zip(x, y, kmh, times, strict=True):
                pts += [f"{xi:.2f}", f"{yi:.2f}", f"{vi:.4f}", "0.0000", "0.0000", f"{ti:.6f}"]
            rows.append(base + pts)
            t += rng.exponential(8.0)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(HEADER + "\n")
        for r in rows:
            f.write(", ".join(str(v) for v in r) + "\n")
    return track


if __name__ == "__main__":
    for name, minutes, seed in [
        ("video_1_trajectory.csv", 30, 1),
        ("video_2_trajectory.csv", 15, 2),
    ]:
        n = make_video(OUT / name, minutes * 60.0, seed)
        print(f"{name}: {n} vehicles")
