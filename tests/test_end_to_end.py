"""End-to-end test: run the whole pipeline on the committed synthetic sample."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from dronevalid import pipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> tuple[pd.DataFrame, Path]:
    out_dir = tmp_path_factory.mktemp("output")
    cfg = json.loads((ROOT / "config" / "example.json").read_text())
    cfg["raw_dir"] = str(ROOT / "examples" / "raw")
    cfg["out_dir"] = str(out_dir)
    config = out_dir / "config.json"
    config.write_text(json.dumps(cfg))
    return pipeline.run(config, workers=1), out_dir


def test_one_row_per_direction_and_bin(result: tuple[pd.DataFrame, Path]) -> None:
    out, _ = result
    assert len(out) == 6  # 2 directions x 3 bins (2 in video 1, 1 in video 2)
    assert set(out["Direction"]) == {"Eastbound", "Westbound"}
    assert out["Time_Bin"].tolist().count("13:15-13:30") == 2


def test_writes_every_step(result: tuple[pd.DataFrame, Path]) -> None:
    out, out_dir = result
    site = out_dir / "Site A"
    for step in ("format", "kalman"):
        assert (site / step / "video_1_trajectory.csv").exists()
    assert (site / "gate" / "Westbound_video_2_trajectory.csv").exists()
    saved = pd.read_csv(out_dir / "drone_bins_15min.csv")
    assert len(saved) == len(out)


def test_thesis_column_names(result: tuple[pd.DataFrame, Path]) -> None:
    out, _ = result
    for col in ("M1_kmh", "M1-1_kmh", "M1-2_kmh", "M1-C_kmh", "M2_kmh", "M3-Arith_kmh"):
        assert col in out.columns


def test_u_turns_removed(result: tuple[pd.DataFrame, Path]) -> None:
    _, out_dir = result
    west = pd.read_csv(out_dir / "Site A" / "gate" / "Westbound_video_1_trajectory.csv")
    assert set(west["Exit Gate"]) == {"Exit Gate L"}


def test_speeds_are_consistent(result: tuple[pd.DataFrame, Path]) -> None:
    out, _ = result
    m1 = out[["M1_kmh", "M1-1_kmh", "M1-2_kmh"]]
    assert (out["M1-C_kmh"] >= m1.min(axis=1) - 1e-9).all()
    assert (out["M1-C_kmh"] <= m1.max(axis=1) + 1e-9).all()
    assert (out["N_M1-C"] == out["N_M1"] + out["N_M1-1"] + out["N_M1-2"]).all()
    assert out["M2_kmh"].between(5, 50).all()


def test_mode_recorded_in_output(result: tuple[pd.DataFrame, Path]) -> None:
    out, out_dir = result
    assert set(out["Interpolation"]) == {"time"}
    assert set(pd.read_csv(out_dir / "drone_bins_15min.csv")["Interpolation"]) == {"time"}


def test_reference_values(result: tuple[pd.DataFrame, Path]) -> None:
    """Regression check: the sample is deterministic, so these must not drift."""
    out, _ = result
    mean_m2 = out.groupby("Direction")["M2_kmh"].mean()
    assert mean_m2["Eastbound"] == pytest.approx(19.02, abs=0.01)
    assert mean_m2["Westbound"] == pytest.approx(18.06, abs=0.01)
