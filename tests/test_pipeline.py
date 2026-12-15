"""Tests use small synthetic vehicles only - no real survey data."""

import csv

import numpy as np
import pandas as pd
import pytest

from dronevalid import binning, formatting, gates, kalman

HEADER = [
    "Track ID",
    "Type",
    "Entry Gate",
    "Entry Time [s]",
    "Exit Gate",
    "Exit Time [s]",
    "Traveled Dist. [m]",
    "Avg. Speed [km/h]",
] + ["x [m]", "y [m]", "Speed [km/h]", "Tan. Acc. [m/s2]", "Lat. Acc. [m/s2]", "Time [s]"]


def straight_track(
    track_id, speed_ms, t_start, t_end, dt=0.5, entry="Entry Gate R", exit_="Exit Gate R"
):
    """A vehicle driving along x at constant speed, sampled every dt seconds."""
    t = np.arange(t_start, t_end + 1e-9, dt)
    return pd.DataFrame(
        {
            "Track ID": track_id,
            "Type": "Car",
            "Entry Gate": entry,
            "Entry Time [s]": t_start,
            "Exit Gate": exit_,
            "Exit Time [s]": t_end,
            "Traveled Dist. [m]": speed_ms * (t_end - t_start),
            "x [m]": speed_ms * (t - t_start),
            "y [m]": 0.0,
            "Speed [km/h]": speed_ms * 3.6,
            "Time [s]": t,
        }
    )


def test_format_keeps_only_points_between_gates(tmp_path):
    raw = tmp_path / "raw.csv"
    with open(raw, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        # vehicle 1 enters at 1 s and exits at 3 s; points at 0..4 s
        row = ["1", "Car", "Entry Gate R", "1.0", "Exit Gate R", "3.0", "20", "36"]
        for t in range(5):
            row += [str(10 * t), "0", "36", "0", "0", str(float(t))]
        w.writerow(row)
        # vehicle 2 has a shorter (ragged) row
        w.writerow(
            [
                "2",
                "Car",
                "Entry Gate L",
                "0",
                "Exit Gate L",
                "1",
                "5",
                "18",
                "0",
                "0",
                "18",
                "0",
                "0",
                "0.5",
            ]
        )

    n_veh, n_pts = formatting.format_file(raw, tmp_path / "long.csv")
    out = pd.read_csv(tmp_path / "long.csv")

    assert (n_veh, n_pts) == (2, 4)
    assert out.loc[out["Track ID"] == 1, "Time [s]"].tolist() == [1.0, 2.0, 3.0]


def test_kalman_distance_matches_traveled_distance():
    track = straight_track(1, speed_ms=10, t_start=0, t_end=20)
    out = kalman.process_tracks(track)

    assert out["Time [s]"].tolist() == list(range(0, 21))  # whole seconds only
    assert out["cumulative_distance"].iloc[-1] == pytest.approx(200.0)
    assert out["step_distance"].iloc[1:].mean() == pytest.approx(10.0, rel=0.05)


def test_kalman_stopped_vehicle_does_not_drift():
    moving = straight_track(1, speed_ms=5, t_start=0, t_end=10)
    stopped = moving.iloc[[-1] * 20].copy()
    stopped["Time [s]"] = np.arange(10.5, 20.5, 0.5)
    stopped["Speed [km/h]"] = 0.0
    track = pd.concat([moving, stopped], ignore_index=True)
    track["Exit Time [s]"] = 20.0

    smooth = kalman.smooth_track(track)
    parked = smooth.loc[smooth["Time [s]"] > 12, "x_smooth"]
    assert parked.max() - parked.min() < 1.0


def test_gate_split_drops_turning_vehicles():
    df = pd.concat(
        [
            straight_track(1, 10, 0, 5, entry="Entry Gate R", exit_="Exit Gate R"),
            straight_track(2, 10, 0, 5, entry="Entry Gate L", exit_="Exit Gate L"),
            straight_track(3, 10, 0, 5, entry="Entry Gate R", exit_="Exit Gate L"),
        ]
    )
    split, dropped = gates.split_by_direction(
        df,
        {
            "Eastbound": ("Entry Gate R", "Exit Gate R"),
            "Westbound": ("Entry Gate L", "Exit Gate L"),
        },
    )
    assert split["Eastbound"]["Track ID"].unique().tolist() == [1]
    assert split["Westbound"]["Track ID"].unique().tolist() == [2]
    assert dropped.to_dict() == {"Entry Gate R -> Exit Gate L": 1}


def test_edie_speed_weights_slow_vehicles_by_time_spent():
    # one fast vehicle (20 m/s for 5 s) and one slow vehicle (5 m/s for 20 s)
    points = pd.DataFrame({"step_distance": [20.0] * 5 + [5.0] * 20})
    # total distance 200 m / total time 25 s = 8 m/s
    assert binning.edie_speed(points) == pytest.approx(8.0 * 3.6)


def test_harmonic_mean_ignores_zero_speeds():
    assert binning.harmonic_mean(np.array([0.0, 10.0, 40.0])) == pytest.approx(16.0)


def test_m1_counts_only_vehicles_inside_the_bin():
    vehicles = pd.DataFrame(
        {"entry": [10.0, 850.0, -50.0], "exit": [40.0, 950.0, 30.0]}, index=[1, 2, 3]
    )
    vehicles["travel_time"] = vehicles["exit"] - vehicles["entry"]
    traj = pd.DataFrame(
        {
            "Track ID": [1] * 30,
            "Time [s]": np.arange(10, 40),
            "Speed [km/h]": 36.0,
            "step_distance": 10.0,
        }
    )
    r = binning.bin_speeds(traj, vehicles, length_m=300.0, t0=0)

    assert (r["N_M1"], r["N_M1-1"], r["N_M1-2"]) == (1, 2, 2)
    assert r["M1_kmh"] == pytest.approx(300 / 30 * 3.6)
    assert r["M2_kmh"] == pytest.approx(36.0)
