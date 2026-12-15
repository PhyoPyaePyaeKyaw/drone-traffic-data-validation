"""Step 4 - 15-minute speed estimates with several methods side by side.

For a corridor of length L (mean DataFromSky Traveled Dist. of all kept
vehicles in that direction) and a bin [t0, t1):

==========  ==========================================  =========================
Method      Vehicles / points used                      Speed (km/h)
==========  ==========================================  =========================
M1          vehicles with Entry >= t0 and Exit <= t1    L / mean(travel time) x 3.6
M1-1        vehicles with t0 <= Entry < t1              same formula
M1-2        vehicles with t0 < Exit <= t1               same formula
M1-C        M1, M1-1 and M1-2 combined                  N-weighted mean of the three
M2 (Edie)   every vehicle-second with t0 <= Time < t1   sum(distance) / vehicle-seconds x 3.6
M3          the same vehicle-seconds, DFS spot speed    arithmetic / harmonic / median
==========  ==========================================  =========================

M1 is the "strict" space-mean speed and is biased towards fast vehicles,
because slow vehicles are less likely to enter and leave inside one bin.
M2 uses Edie's generalised definition (total distance / total time in the
space-time window), so every vehicle contributes in proportion to the time
it spends in the bin. M2 is the ground truth used in the thesis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BIN_S = 900


def vehicle_table(traj: pd.DataFrame) -> pd.DataFrame:
    """One row per vehicle with its entry/exit times and travel time (> 0 only)."""
    veh = traj.groupby("Track ID").agg(
        entry=("Entry Time [s]", "first"), exit=("Exit Time [s]", "first")
    )
    veh["travel_time"] = veh["exit"] - veh["entry"]
    return veh[veh["travel_time"] > 0]


def space_mean_speed(length_m: float, vehicles: pd.DataFrame) -> float:
    """L / mean travel time, in km/h."""
    if vehicles.empty:
        return np.nan
    return length_m / vehicles["travel_time"].mean() * 3.6


def edie_speed(points: pd.DataFrame) -> float:
    """Edie space-mean speed from 1-second points: total distance / total time."""
    if points.empty:
        return np.nan
    return points["step_distance"].sum() / len(points) * 3.6


def harmonic_mean(speeds: np.ndarray) -> float:
    """Harmonic mean of the strictly positive speeds."""
    positive = speeds[speeds > 0]
    if positive.size == 0:
        return np.nan
    return positive.size / (1 / positive).sum()


def bin_speeds(
    traj: pd.DataFrame, vehicles: pd.DataFrame, length_m: float, t0: float, bin_s: int = BIN_S
) -> dict[str, float]:
    """All speed estimates for one direction and one bin starting t0 seconds into the video.

    Keys use the thesis method names: N_<method> is the number of vehicles and
    <method>_kmh the speed, for M1, M1-1, M1-2, M1-C and M2; M3-Arith_kmh,
    M3-Harm_kmh and M3-Median_kmh; Vehicle_seconds is the number of 1 s points.
    """
    t1 = t0 + bin_s
    en, ex = vehicles["entry"], vehicles["exit"]
    subsets = {
        "M1": vehicles[(en >= t0) & (ex <= t1)],
        "M1-1": vehicles[(en >= t0) & (en < t1)],
        "M1-2": vehicles[(ex > t0) & (ex <= t1)],
    }

    r: dict[str, float] = {}
    for name, sub in subsets.items():
        r[f"N_{name}"] = len(sub)
        r[f"{name}_kmh"] = space_mean_speed(length_m, sub)
    parts = [
        (r[f"N_{k}"], r[f"{k}_kmh"])
        for k in subsets
        if r[f"N_{k}"] > 0 and not np.isnan(r[f"{k}_kmh"])
    ]
    r["N_M1-C"] = sum(r[f"N_{k}"] for k in subsets)
    r["M1-C_kmh"] = sum(n * v for n, v in parts) / sum(n for n, _ in parts) if parts else np.nan

    points = traj[(traj["Time [s]"] >= t0) & (traj["Time [s]"] < t1)]
    spot = points["Speed [km/h]"].to_numpy()
    r["N_M2"] = points["Track ID"].nunique()
    r["Vehicle_seconds"] = len(points)
    r["M2_kmh"] = edie_speed(points)
    r["M3-Arith_kmh"] = spot.mean() if spot.size else np.nan
    r["M3-Harm_kmh"] = harmonic_mean(spot)
    r["M3-Median_kmh"] = np.median(spot) if spot.size else np.nan
    return r
