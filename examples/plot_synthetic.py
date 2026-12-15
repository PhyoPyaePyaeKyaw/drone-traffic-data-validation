"""Time-space diagram of the synthetic sample (README figure).

    uv run dronevalid --config config/example.json
    uv run python examples/plot_synthetic.py

Reads the eastbound gate output of video 1 and writes docs/time_space_synthetic.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "Site A" / "gate" / "Eastbound_video_1_trajectory.csv"
OUT = ROOT / "docs" / "time_space_synthetic.png"

BLUE, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
CYCLE_S, RED_S = 90.0, 40.0  # same signal as examples/make_synthetic.py
T0, T1 = 0, 600  # first 10 minutes of the first 15-minute bin


def main() -> None:
    traj = pd.read_csv(SRC)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)

    t = 0.0
    while t < T1:
        ax.axvspan(t, min(t + RED_S, T1), color="#f2f2f2", lw=0, zorder=0)
        t += CYCLE_S
    for _, veh in traj.groupby("Track ID"):
        if veh["Time [s]"].max() < T0 or veh["Time [s]"].min() > T1:
            continue
        ax.plot(veh["Time [s]"], veh["cumulative_distance"], color=BLUE, lw=1.1, alpha=0.85)

    ax.set_xlim(T0, T1)
    ax.set_ylim(0, 125)
    ax.set_xlabel("Time since start of bin (s)", color=MUTED)
    ax.set_ylabel("Distance along corridor (m)", color=MUTED)
    fig.suptitle(
        "Synthetic eastbound trajectories (simulated data, not survey data)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=11,
    )
    ax.set_title(
        "Grey bands: red signal. Flat segments: vehicles queueing at the stop line.",
        loc="left",
        color=MUTED,
        fontsize=9,
    )
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
