"""Run the full drone pipeline from a JSON config.

    uv run dronevalid --config config/example.json

Steps: format (wide -> long) -> Kalman smoothing -> gate filter -> 15-min bins.
Intermediate files are written to <out_dir>/<site>/{format,kalman,gate}/ and
the final table to <out_dir>/drone_bins_15min.csv. Relative raw_dir and
out_dir are resolved from the config file's folder.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import binning, formatting, gates, kalman


def _kalman_job(job: tuple[Path, Path, str]) -> tuple[str, int, int]:
    src, dst, interpolation = job
    n_veh, n_rows = kalman.process_file(src, dst, interpolation)
    return src.name, n_veh, n_rows


def format_videos(name: str, videos: list[dict], raw_site: Path, site_out: Path) -> None:
    """Step 1: wide DFS exports -> long format."""
    for v in videos:
        n_veh, n_pts = formatting.format_file(raw_site / v["file"], site_out / "format" / v["file"])
        print(f"[format] {name} {v['file']}: {n_veh} vehicles, {n_pts} points")


def smooth_videos(
    name: str, videos: list[dict], site_out: Path, workers: int, interpolation: str
) -> None:
    """Step 2: Kalman smoothing and 1 s resampling, one process per video."""
    jobs = [
        (site_out / "format" / v["file"], site_out / "kalman" / v["file"], interpolation)
        for v in videos
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fname, n_veh, n_rows in ex.map(_kalman_job, jobs):
            print(f"[kalman] {name} {fname}: {n_veh} vehicles, {n_rows} vehicle-seconds")


def split_videos(
    name: str, videos: list[dict], gate_pairs: dict[str, tuple[str, str]], site_out: Path
) -> dict[str, dict[str, pd.DataFrame]]:
    """Step 3: keep vehicles with each direction's gate pair. Returns {direction: {file: rows}}."""
    by_dir: dict[str, dict[str, pd.DataFrame]] = {d: {} for d in gate_pairs}
    (site_out / "gate").mkdir(parents=True, exist_ok=True)
    for v in videos:
        df = pd.read_csv(site_out / "kalman" / v["file"])
        split, dropped = gates.split_by_direction(df, gate_pairs)
        for d, rows in split.items():
            rows.to_csv(site_out / "gate" / f"{d}_{v['file']}", index=False)
            by_dir[d][v["file"]] = rows
        kept = ", ".join(f"{d} {rows['Track ID'].nunique()}" for d, rows in split.items())
        print(f"[gate]   {name} {v['file']}: {kept}, dropped {int(dropped.sum())}")
    return by_dir


def corridor_length(files: dict[str, pd.DataFrame]) -> float:
    """Mean DFS Traveled Dist. over every kept vehicle of one direction, all videos pooled."""
    per_vehicle = [t.groupby("Track ID")["Traveled Dist. [m]"].first() for t in files.values()]
    return float(pd.concat(per_vehicle).mean())


def bin_videos(
    name: str, videos: list[dict], by_dir: dict[str, dict[str, pd.DataFrame]]
) -> list[dict]:
    """Step 4: speed estimates for each direction and each configured 15-minute bin."""
    rows = []
    for d, files in by_dir.items():
        length = corridor_length(files)
        print(f"[bins]   {name} {d}: corridor length {length:.2f} m")
        for v in videos:
            traj = files[v["file"]]
            vehicles = binning.vehicle_table(traj)
            start = datetime.fromisoformat(v["start"])
            for clock in v["bins"]:
                c0 = datetime.combine(start.date(), datetime.strptime(clock, "%H:%M").time())
                c1 = c0 + timedelta(seconds=binning.BIN_S)
                t0 = (c0 - start).total_seconds()  # bin start, in seconds into the video
                rows.append(
                    {
                        "Site": name,
                        "Direction": d,
                        "Date": c0.date().isoformat(),
                        "Time_Bin": f"{c0:%H:%M}-{c1:%H:%M}",
                        "Video": v["file"],
                        "Corridor_length_m": length,
                        **binning.bin_speeds(traj, vehicles, length, t0),
                    }
                )
    return rows


def run_site(
    name: str,
    site: dict,
    raw_dir: Path,
    out_dir: Path,
    workers: int,
    interpolation: str = kalman.DEFAULT_INTERPOLATION,
) -> list[dict]:
    """Run steps 1-4 for one site and return one row per direction and bin."""
    site_out = out_dir / name
    videos = site["videos"]
    gate_pairs = {d: (pair[0], pair[1]) for d, pair in site["gates"].items()}

    format_videos(name, videos, raw_dir / site["raw_subdir"], site_out)
    smooth_videos(name, videos, site_out, workers, interpolation)
    by_dir = split_videos(name, videos, gate_pairs, site_out)
    return bin_videos(name, videos, by_dir)


def run(config: Path, workers: int = 4) -> pd.DataFrame:
    """Run the pipeline for every site in a config and write drone_bins_15min.csv."""
    cfg = json.loads(config.read_text())
    # Relative paths in the config are relative to the config file, not the shell's folder
    base = config.resolve().parent
    raw_dir, out_dir = base / cfg["raw_dir"], base / cfg["out_dir"]
    # "time" (default) follows thesis Section 3.4.3; "positional" reproduces the thesis tables
    interpolation = cfg.get("interpolation", kalman.DEFAULT_INTERPOLATION)
    kalman.check_interpolation(interpolation)  # fail before any work is done
    print(f"[config] interpolation = {interpolation}")

    rows = []
    for name, site in cfg["sites"].items():
        rows += run_site(name, site, raw_dir, out_dir, workers, interpolation)

    out = pd.DataFrame(rows).sort_values(["Site", "Direction", "Date", "Time_Bin"])
    out["Interpolation"] = interpolation
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "drone_bins_15min.csv", index=False)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="JSON config file")
    parser.add_argument("--workers", type=int, default=4, help="parallel Kalman processes")
    args = parser.parse_args(argv)

    out = run(args.config, args.workers)
    summary = out.groupby(["Site", "Direction"])[["M1_kmh", "M1-C_kmh", "M2_kmh", "M3-Arith_kmh"]]
    print(summary.mean().round(2).to_string())


if __name__ == "__main__":
    main()
