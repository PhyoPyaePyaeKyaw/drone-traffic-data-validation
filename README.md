# How accurate is commercial traffic data? A drone-based ground truth pipeline

Code from my M.Eng. thesis at Chulalongkorn University, *Evaluating the Accuracy and Reliability of Commercially Available Traffic Data Using Drone-Based Ground Truth*, supervised by Assoc. Prof. Dr. Sorawit Narupiti.
The comparison of drone speed methods was also published as a conference paper with my supervisor, *Comparison of Speed Estimation Methods at Signalized Intersection Using Drone Trajectory Data*, which received the **Best Paper Award at the 19th ATRANS Annual Conference: Young Researcher's Forum (AYRF 2026)**, Bangkok, 28 August 2026. See [Citation](#citation).

Cities increasingly buy traffic speeds from commercial providers and GPS probe fleets instead of installing their own sensors. These sources are cheap and cover the whole network, but **how close are they to what is really happening on the road?** To answer that, I filmed signalised urban corridors in Bangkok with a drone, extracted every vehicle's trajectory, and turned the trajectories into a reliable 15-minute speed reference. The commercial and GPS speeds were then compared against it.

This repository contains the **ground-truth pipeline**: the part that turns raw drone trajectories into trustworthy speeds.

> **Data:** the survey data is confidential and is not included. The repository holds the code, tests that use synthetic vehicles, and an example configuration.

## Pipeline

```
DataFromSky trajectory export (one ragged row per vehicle)
        │
        ▼  1. formatting   wide → long; keep points between the vehicle's entry and exit gates
        │
        ▼  2. kalman       constant-velocity Kalman filter + zero-velocity detection,
        │                  resample to 1 s, rescale distance to the measured path length
        │
        ▼  3. gates        keep through-corridor vehicles, split by direction, log what was dropped
        │
        ▼  4. binning      15-minute speeds with several methods side by side
        │
        ▼
drone_bins_15min.csv  (one row per site × direction × 15-min bin)
```

| Step | Module | What it solves |
|---|---|---|
| 1 | [`formatting.py`](src/dronevalid/formatting.py) | Raw rows have a different length for every vehicle, so they are streamed with `csv.reader` and reshaped to one row per point. |
| 2 | [`kalman.py`](src/dronevalid/kalman.py) | Detected positions jitter by up to a metre. Summing raw jitter overstates distance, and stopped vehicles appear to creep. The filter smooths positions and freezes vehicles that are truly stopped. |
| 3 | [`gates.py`](src/dronevalid/gates.py) | Turning vehicles and U-turns are not part of the corridor being measured. Each drop is counted by gate pair so the filter can be audited. |
| 4 | [`binning.py`](src/dronevalid/binning.py) | Different speed definitions give different answers in congestion. All are computed together so they can be compared. |

### Why several speed methods?

| Method | Definition | Behaviour |
|---|---|---|
| **M1** | Corridor length ÷ mean travel time of vehicles that enter *and* leave within the bin | Biased fast: slow vehicles are less likely to fit inside one bin |
| **M1-C** | Vehicle-weighted mix of M1 and its entry-based and exit-based variants | Reduces that bias |
| **M2 (Edie)** | Total distance ÷ total time of all vehicles in the space-time window | Every vehicle counts in proportion to the time it spends there. **Used as ground truth** |
| **M3** | Arithmetic, harmonic and median of 1-second spot speeds (the harmonic mean uses non-zero speeds only, since a speed of 0 has no reciprocal) | Comparable with how probe providers aggregate |

## Results

![Time-space diagram of synthetic eastbound vehicles: queues form at the stop line during each red phase and clear when it turns green](docs/time_space_synthetic.png)

*Figure: what the pipeline works with, shown on the **synthetic** sample (not survey data). Each line is one vehicle after Kalman smoothing and 1-second resampling. M2 (Edie) counts every vehicle-second inside the 15-minute window, including the time spent queueing. Recreate it with `uv run python examples/plot_synthetic.py` after the demo run.*

Findings from the thesis, on drone surveys at two signalised intersections in Bangkok (summarised in words because the data is confidential):

- **How vehicles are chosen matters most in queues.** No single travel-time rule matched the Edie reference in every interval. Counting only vehicles that both enter and leave within the 15 minutes (M1) overstated speed, mostly in slow, queued intervals. Slow vehicles are less likely to fit inside one window, so the sample leans towards faster ones. Combining the entry-based, exit-based and complete-journey rules (M1-C) agreed best with Edie overall.
- **Averages of spot speeds behave very differently from each other.** The arithmetic mean of 1-second speeds stayed within about 1% of Edie in every interval. The harmonic mean fell far below Edie in most intervals, because the near-zero readings of queued vehicles dominate it. The median was close in some intervals but less than half of Edie in others.
- **Why this matters for commercial data.** Providers report speeds under different definitions. A validation is only meaningful against a clearly defined ground truth, and the choice of definition matters most in exactly the congested, signal-controlled conditions where accuracy is hardest.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                          # the versions that produced the thesis results
uv run pytest                                    # 22 tests: unit + end-to-end, synthetic data only
uv run dronevalid --config config/example.json   # runs on the synthetic sample, ~2 s
```

The real survey data is confidential, so the repo ships a small **synthetic sample** in `examples/raw/` (2 videos, about 650 vehicles on a 120 m signalised corridor, with stops at a red light and a few U-turns), in the same format as a DataFromSky export. `examples/make_synthetic.py` regenerates it identically (fixed random seed). Results are written to `output/drone_bins_15min.csv`, with one row per direction and bin. Columns use the thesis method names: `N_<method>` is the vehicle count and `<method>_kmh` the speed, for M1, M1-1, M1-2, M1-C and M2, plus `M3-Arith_kmh`, `M3-Harm_kmh` and `M3-Median_kmh`. Because the harmonic mean skips speeds of exactly 0, it can come out above the arithmetic mean when many vehicles are fully stopped. The synthetic vehicles stop at exactly 0 km/h, so the demo shows this. On the thesis data the opposite happened (see Results), because queued vehicles produced many small readings above 0.

`uv.lock` and `.python-version` pin the environment used for the thesis: Python 3.14.5, pandas 3.0.3, NumPy 2.4.6.

To use your own exports, copy `config/example.json`, set `raw_dir` and the video list, and run with `--config <your file>`. Relative paths in a config are read from the config file's own folder, so the command works from any directory. The config lists, for each site, the gate pair that defines each direction and, for each video, its start time and the clock times of the 15-minute bins it fully covers.

## Quality checks

- **Reproduces the thesis exactly.** With `"interpolation": "positional"` in the config, the code reproduces every count and speed in all 56 direction-specific 15-minute intervals analysed in the thesis on the original data. The pipeline outputs 58 bins. The thesis excludes one interval (both directions) because no vehicle completed the corridor in one direction, so the complete-journey speed (M1) was undefined.
- **Interpolation mode.** The 1-second resampling has two modes, set by `"interpolation"` in the config and recorded in the output's `Interpolation` column. Any other value is rejected before the run starts.
  - `"time"` (default) weights each trajectory point by its timestamp, as described in thesis Section 3.4.3.
  - `"positional"` treats points as equally spaced, which is how the thesis tables were computed.
  - The modes differ only where frame times are uneven. On the thesis data, switching from positional to time changes no vehicle count and no M1 speed, and does not change the headline findings. The largest changes per interval are:

    | Measure | Largest change |
    |---|---|
    | M2 (Edie) | 0.01% |
    | M3 arithmetic mean | 0.01% |
    | M3 median | 0.19% |
    | M3 harmonic mean | 0.34% |

- Unit tests cover point clipping at the gates, distance after smoothing, stopped vehicles not drifting, removal of turning vehicles, Edie weighting, the harmonic mean, M1 bin membership and both interpolation modes on a track with a timestamp gap. An end-to-end test runs the whole pipeline on the synthetic sample and checks the outputs of every step.
- Linting and type checks: `uv run ruff check .`, `uv run ruff format --check .` and `uv run mypy` all pass.

## Stack

Python 3.14 (3.12+) · pandas · NumPy · pytest · ruff · mypy · matplotlib (figure only) · uv

## Citation

If you use this code, please cite the conference paper (see also [`CITATION.cff`](CITATION.cff)):

> Kyaw, P. P. P., & Narupiti, S. (2026). *Comparison of Speed Estimation Methods at Signalized Intersection Using Drone Trajectory Data*. In *Proceedings of the 19th ATRANS Annual Conference: Young Researcher's Forum (AYRF 2026)* (Paper No. AYRF2026-029). Bangkok, Thailand, 28 August 2026. Best Paper Award.

Thesis:

> Kyaw, P. P. P. (2026). *Evaluating the Accuracy and Reliability of Commercially Available Traffic Data Using Drone-Based Ground Truth* (M.Eng. thesis). Department of Civil Engineering, Chulalongkorn University. Supervisor: Assoc. Prof. Dr. Sorawit Narupiti.

## Acknowledgements

I thank my supervisor and co-author, Assoc. Prof. Dr. Sorawit Narupiti (Department of Civil Engineering, Chulalongkorn University), for guiding the study design and the drone surveys.

## Author

**Phyo Pyae Pyae Kyaw**, M.Eng. Transportation Engineering, Chulalongkorn University.
[LinkedIn](https://www.linkedin.com/in/phyopyaepyaekyaw)

## Licence

Code: MIT (see `LICENSE`). The licence covers the code only; the survey and probe data are confidential and not included.
