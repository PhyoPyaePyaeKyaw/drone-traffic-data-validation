"""1-second resampling: time-based vs positional interpolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dronevalid import kalman, pipeline


def gap_track() -> pd.DataFrame:
    """A vehicle at a steady 10 m/s with a 2.5 s gap between its first two points."""
    t = np.array([0.0, 2.5, 3.0])
    return pd.DataFrame(
        {
            "Track ID": 1,
            "Time [s]": t,
            "x_smooth": 10.0 * t,
            "y_smooth": 0.0,
            "Speed [km/h]": 36.0,
        }
    )


def first_second_distance(mode: str) -> float:
    out = kalman.resample_to_seconds(gap_track(), interpolation=mode)
    assert out is not None
    assert out["Time [s]"].tolist() == [0, 1, 2, 3]
    return float(out["x_smooth"].iloc[1] - out["x_smooth"].iloc[0])


def test_time_mode_follows_timestamps() -> None:
    # 10 m/s for 1 s
    assert first_second_distance("time") == pytest.approx(10.0)


def test_positional_mode_treats_points_as_equally_spaced() -> None:
    # points 0, 1, 2 and 2.5 are spread evenly between 0 m and 25 m: 25 / 3
    assert first_second_distance("positional") == pytest.approx(25 / 3)


def test_modes_agree_on_regular_timestamps() -> None:
    t = np.arange(0, 5.01, 1 / 30)
    track = pd.DataFrame({"Track ID": 1, "Time [s]": t, "x_smooth": 10.0 * t, "y_smooth": 0.0})
    a = kalman.resample_to_seconds(track, "time")
    b = kalman.resample_to_seconds(track, "positional")
    assert a is not None and b is not None
    np.testing.assert_allclose(a["x_smooth"], b["x_smooth"], atol=1e-6)


@pytest.mark.parametrize("bad", ["linear", "index", "Time", ""])
def test_rejects_unknown_mode(bad: str) -> None:
    with pytest.raises(ValueError, match="interpolation must be one of"):
        kalman.resample_to_seconds(gap_track(), interpolation=bad)


def test_pipeline_rejects_unknown_mode_before_running(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"raw_dir": ".", "out_dir": "out", "interpolation": "linear"}))
    with pytest.raises(ValueError, match="interpolation must be one of"):
        pipeline.run(config)
    assert not (tmp_path / "out").exists()
