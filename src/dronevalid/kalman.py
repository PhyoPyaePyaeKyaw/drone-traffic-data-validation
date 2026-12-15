"""Step 2 - Kalman smoothing, 1-second resampling and distance rescaling.

For each vehicle:

1. A constant-velocity Kalman filter smooths the x, y positions
   (Q = diag(0.1, 0.1, 1, 1), R = diag(5, 5), P0 = I; dt <= 0 -> 0.033 s).
2. Zero-velocity detection (ZVD): when Speed < 0.5 km/h and the vehicle moved
   less than 0.1 m, process noise is scaled by 0.01 and velocity is set to 0,
   so stopped vehicles do not drift.
3. The track is resampled to whole seconds between its first and last point
   (linear interpolation, no extrapolation): one row = one vehicle-second.
   interpolation="time" (default, as described in thesis Section 3.4.3)
   weights each point by its timestamp. "positional" treats the points as
   equally spaced, which is what the thesis tables were computed with; the
   two differ only where frame times are uneven (at most 0.01% for M2 on
   the thesis data).
4. ``step_distance`` is the smoothed distance moved in each second and
   ``cumulative_distance`` its running sum.
5. Distances are rescaled per vehicle so the total equals DataFromSky's
   Traveled Dist. [m] (factor kept in ``scale_factor``; 1 when distance is 0).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

NUMERIC_COLS = ["x [m]", "y [m]", "Speed [km/h]", "Time [s]"]
DROP_COLS = ["Tan. Acc. [m/s2]", "Lat. Acc. [m/s2]"]

STOP_SPEED_KMH = 0.5
STOP_DISPLACEMENT_M = 0.1
DEFAULT_DT = 0.033

# Config value -> pandas interpolate() method
INTERPOLATION_METHODS: dict[str, Literal["index", "linear"]] = {
    "time": "index",
    "positional": "linear",
}
DEFAULT_INTERPOLATION = "time"


def check_interpolation(mode: str) -> Literal["index", "linear"]:
    """Return the pandas method for a mode, rejecting anything but 'time' or 'positional'."""
    if mode not in INTERPOLATION_METHODS:
        allowed = ", ".join(repr(m) for m in INTERPOLATION_METHODS)
        raise ValueError(f"interpolation must be one of {allowed}, not {mode!r}")
    return INTERPOLATION_METHODS[mode]


def smooth_track(track: pd.DataFrame) -> pd.DataFrame:
    """Constant-velocity Kalman filter with zero-velocity detection for one vehicle."""
    track = track.sort_values("Time [s]").reset_index(drop=True)
    x = track["x [m]"].to_numpy()
    y = track["y [m]"].to_numpy()
    speed = track["Speed [km/h]"].to_numpy()
    t = track["Time [s]"].to_numpy()
    n = len(track)

    X = np.zeros((4, n))
    P = np.eye(4)
    X[0, 0], X[1, 0] = x[0], y[0]

    Q_base = np.diag([0.1, 0.1, 1, 1])
    R = np.diag([5, 5])
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])

    for i in range(1, n):
        dt = t[i] - t[i - 1]
        if dt <= 0:
            dt = DEFAULT_DT
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])

        displacement = np.hypot(x[i] - x[i - 1], y[i] - y[i - 1])
        is_stop = speed[i] < STOP_SPEED_KMH and displacement < STOP_DISPLACEMENT_M
        Q = Q_base * (0.01 if is_stop else 1)

        X_pred = F @ X[:, i - 1]
        P_pred = F @ P @ F.T + Q
        innovation = np.array([x[i], y[i]]) - H @ X_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        X[:, i] = X_pred + K @ innovation
        P = (np.eye(4) - K @ H) @ P_pred

        if is_stop:
            X[2, i] = X[3, i] = 0

    track["x_smooth"] = X[0]
    track["y_smooth"] = X[1]
    return track


def resample_to_seconds(
    track: pd.DataFrame, interpolation: str = DEFAULT_INTERPOLATION
) -> pd.DataFrame | None:
    """Interpolate one smoothed track to whole seconds (no extrapolation)."""
    method = check_interpolation(interpolation)
    track_id = track["Track ID"].iloc[0]
    track = track.set_index("Time [s]")
    t_min, t_max = int(np.ceil(track.index.min())), int(np.floor(track.index.max()))
    if t_min > t_max:
        return None
    seconds = np.arange(t_min, t_max + 1)
    out = track.reindex(track.index.union(pd.Index(seconds)))
    num_cols = out.select_dtypes(include=[np.number]).columns
    text_cols = out.columns.difference(num_cols)
    out[num_cols] = out[num_cols].interpolate(method=method)
    out[text_cols] = out[text_cols].ffill().bfill()  # constant per vehicle
    out = out.loc[seconds].dropna(subset=["x_smooth", "y_smooth"])
    out["Track ID"] = track_id
    out.index.name = "Time [s]"
    return out.reset_index()


def add_distance(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-second and cumulative distance, rescaled to DFS Traveled Dist."""
    g = df.groupby("Track ID")
    step = pd.Series(np.hypot(g["x_smooth"].diff(), g["y_smooth"].diff()), index=df.index)
    step = step.fillna(0)
    df["step_distance"] = step
    df["cumulative_distance"] = df.groupby("Track ID")["step_distance"].cumsum()

    totals = df.groupby("Track ID")["cumulative_distance"].last()
    traveled = df.groupby("Track ID")["Traveled Dist. [m]"].first()
    factor = (traveled / totals).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    factor[totals == 0] = 1.0

    df["scale_factor"] = df["Track ID"].map(factor)
    df["step_distance"] *= df["scale_factor"]
    df["cumulative_distance"] *= df["scale_factor"]
    return df


def process_tracks(df: pd.DataFrame, interpolation: str = DEFAULT_INTERPOLATION) -> pd.DataFrame:
    """Smooth, resample and add distances for every vehicle in a long-format table."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=NUMERIC_COLS).sort_values(["Track ID", "Time [s]"])

    tracks = []
    for _, track in df.groupby("Track ID", sort=True):
        resampled = resample_to_seconds(smooth_track(track), interpolation)
        if resampled is not None:
            tracks.append(resampled)
    if not tracks:
        return pd.DataFrame()

    out = add_distance(pd.concat(tracks, ignore_index=True))
    return out.drop(columns=[c for c in DROP_COLS if c in out.columns])


def process_file(
    in_path: Path, out_path: Path, interpolation: str = DEFAULT_INTERPOLATION
) -> tuple[int, int]:
    """Run step 2 on one long-format CSV. Returns (vehicles, vehicle-seconds)."""
    out = process_tracks(pd.read_csv(in_path, low_memory=False), interpolation)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    if out.empty:
        return 0, 0
    return out["Track ID"].nunique(), len(out)
