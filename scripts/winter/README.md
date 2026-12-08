# Winter robustness of TFv6: snow and low friction in closed-loop Bench2Drive

This folder holds the extensions to LEAD used for the pre-project report
"Winter Robustness of End-to-End Driving" (TDT4501, NTNU, fall 2026). The study
evaluates the released camera-only TransFuser v6 checkpoint (LEAD
`visiononly_resnet34_v1.5.1`, training seeds 0, 1 and 2) on all 220 Bench2Drive
routes in CARLA 0.9.16 under four conditions:

| Condition       | Snow renderer          | Ego `tire_friction`    |
|-----------------|------------------------|------------------------|
| Clear           | off                    | 3.5 (CARLA default)    |
| Friction        | off                    | 0.3 (mu_eff about 0.24)|
| Snow            | v4.5, preset `medium`  | 3.5                    |
| Snow + friction | v4.5, preset `medium`  | 0.3                    |

In addition, heavy snow (preset `heavy`) was run for seed 0 only, and the
earlier renderer v3.4 was run in the snow cells for comparison.

Nothing in the upstream LEAD code path changes when no winter option is set,
so the clear runs are ordinary LEAD evaluations.

## Contents

1. [What is in this folder](#1-what-is-in-this-folder)
2. [How the winter conditions work](#2-how-the-winter-conditions-work)
3. [Setup](#3-setup)
4. [Calibrating friction (brake test)](#4-calibrating-friction-brake-test)
5. [Running the evaluations](#5-running-the-evaluations)
6. [Reproducing the numbers without re-running CARLA](#6-reproducing-the-numbers-without-re-running-carla)
7. [Reproducing the figures and tables](#7-reproducing-the-figures-and-tables)
8. [Where each result in the report comes from](#8-where-each-result-in-the-report-comes-from)
9. [Known limitations and pitfalls](#9-known-limitations-and-pitfalls)

---

## 1. What is in this folder

```
scripts/winter/
  run_parallel.py          Parallel Bench2Drive runner (one CARLA per slot, retries, first-attempt scoring)
  summarize_results.py     Summary and paired comparison of two or more runs
  brake_test.py            Friction calibration: full-brake stopping tests in CARLA
  install_winter_hooks.py  Historical installer for the agent hooks (hooks are already committed)
  record_scenes.py         Records short CARLA drives (RGB, semantic, depth, pose) for offline renderer work
  render_offline.py        Renders snow versions offline on recorded scenes (grids and videos)
  snow_preview*.py         Early preview tools for the renderer
  run_showcase.sh, showcase_routes.txt, quick2x2_routes.txt   Small demo and test route sets
  chains/                  The exact evaluation queues that were run on the server (see section 5)
  analysis/                Analysis scripts, analysis jobs and per-route results (see sections 6 and 7)
    analyze_winter.py      Loads results.jsonl, first-valid-attempt scoring, paired route bootstrap (boot_ci)
    plot_v45.py            The three v4.5 report figures (2x2 bars, effects forest, infractions)
    plot_per_scenario.py   Per-scenario driving score over 3 seeds
    per_scenario_table.py  Per-scenario table for the appendix
    jobs/                  Analysis jobs that produced the reported numbers (see section 6)
    results/raw_eval_results.tgz           Raw evaluation output of all 23 runs (see section 6)
    results/friction_calibration/brake_test.csv   Raw brake test data
    results/winter_v45_7200/per_route.csv  Final per-route driving scores
  figures/                 Scripts for the snow renderer figures in the report (see section 7)

src/lead/winter/
  snow.py                  The renderer the agent imports. Byte-identical to snow_v45.py.
  snow_v45.py              Final renderer, version 4.5 (frozen before the final runs)
  snow_v21.py ... snow_v43.py, snow_overlay.py   Earlier versions, kept for the version comparison

src/lead/api/abstract_driving_agent.py, src/lead/common/base_agent.py
                           Upstream LEAD files with the winter hooks and the LiDAR switch added
```

Important: the agent always imports `lead.winter.snow`, that is `snow.py`.
For the final runs `snow.py` was a copy of `snow_v45.py`. If you want to run an
older renderer, copy that version over `snow.py` first.

## 2. How the winter conditions work

All winter options are passed to the agent as environment variables, which
`run_parallel.py` sets from its command-line flags. The agent reads them once
at the start of each route.

| Variable             | Set by                         | Meaning |
|----------------------|--------------------------------|---------|
| `LEAD_SNOW`          | `--snow`                       | Snow preset: `off`, `light`, `medium`, `heavy`, `fall_only`, `cover_only` |
| `LEAD_SNOW_FALL`     | `--snow-fall`                  | Optional override of the falling-snow level (0 to 1) |
| `LEAD_SNOW_COVER`    | `--snow-cover`                 | Optional override of the ground-cover level (0 to 1) |
| `LEAD_SNOW_SEED`     | `--snow-seed` (default 0)      | Seed for the snow pattern and particles |
| `LEAD_SNOW_TRACKS`   | set in the shell (see below)   | Strength of tyre tracks in the snow cover. **Set to 0 in all v4.5 runs.** |
| `LEAD_TIRE_FRICTION` | `--tire-friction`              | Per-wheel `tire_friction` of the ego vehicle (CARLA default 3.5) |
| `LEAD_EVAL_LIDAR`    | `--lidar` (default off)        | `false` removes the LiDAR sensors. The camera-only checkpoint does not use them. |

`LEAD_SNOW_TRACKS` has no command-line flag. Export it before starting the
runner, as the chain scripts do: `export LEAD_SNOW_TRACKS=0`. Tracks were
turned off because they follow the ego heading and would leak a heading cue to
the policy.

**Snow.** At route start the agent spawns a depth camera and a semantic
segmentation camera for each policy camera, with the same pose. Every step,
the renderer draws snow on each of the six policy camera images before LEAD's
JPEG round-trip, so the policy sees the same compression artefacts as in
training. The depth and semantic images are used only by the renderer and are
never passed to the policy. The presets set the falling-snow and cover levels
to 0.3 (light), 0.6 (medium) and 0.9 (heavy). The corresponding meteorological
visibilities are 1000 m, 400 m and 160 m (`visibility_m()` in `snow_v45.py`).

**Friction.** At route start the agent sets `tire_friction` on all four
wheels of the ego vehicle. Other vehicles keep CARLA's default friction. Do not
trust `get_physics_control()` to confirm the value: it sometimes reads back
3.5 while the stopping distance shows that the low value is active (see
`brake_test.csv`, column `friction_applied`).

## 3. Setup

The runs were done on a Linux server (2x NVIDIA A40, 2x NVIDIA A10) with
CARLA 0.9.16. Any Linux machine with a GPU that can run CARLA (Vulkan) should
work; A100 and H100 cards are known to have problems with CARLA's Vulkan
renderer.

1. Clone the repository and switch to the `winter` branch.

   ```bash
   git clone https://github.com/jensmjahle/lead.git
   cd lead
   git checkout winter
   ```

2. Install LEAD and CARLA 0.9.16 as described in the main `README.md`
   (sections on installation and CARLA). In short:

   ```bash
   pip install uv
   uv pip install -e "." --reinstall-package lead
   bash scripts/common/setup_carla.sh
   ```

3. Create `.env` from the template and fill in the paths. `run_parallel.py`
   reads `CARLA_ROOT` from this file.

   ```bash
   cp .env.example .env
   # edit .env: CARLA_ROOT=<path to lead>/3rd_party/CARLA/standard_0916, etc.
   ```

4. Download the camera-only checkpoint (three training seeds) from Hugging Face
   so that the seeds end up in `checkpoints/visiononly_resnet34_v1.5.1/seed0`,
   `seed1` and `seed2`, for example:

   ```bash
   hf download ln2697/transfuser-carla-123d --include "visiononly_resnet34_v1.5.1/*" --local-dir checkpoints
   ```

5. Turn off LEAD's runtime type checking for evaluation, which is slow:

   ```bash
   export LEAD_RUNTIME_TYPE_CHECKING=false
   ```

## 4. Calibrating friction (brake test)

`brake_test.py` maps CARLA's unitless `tire_friction` to an effective friction
coefficient. It spawns LEAD's ego vehicle (Lincoln MKZ 2020) on a long straight
road in Town06, accelerates to a fixed speed, brakes fully with zero steer and
measures the stopping distance d. The effective coefficient is
mu_eff = v0^2 / (2 g d).

1. Start a dedicated CARLA server on a free port (for example 2200) in
   synchronous-compatible mode, as in the LEAD documentation.
2. Run the test (defaults match the report: nine values plus default, 36 and
   50 km/h, three repeats, 20 Hz):

   ```bash
   python scripts/winter/brake_test.py --port 2200 --out outputs/brake_test.csv
   ```

3. Compare with `scripts/winter/analysis/results/friction_calibration/brake_test.csv`.
   Repeats were identical to within 1 mm. The value used in the study is
   `tire_friction` 0.3, which gives mu_eff 0.227 at 36 km/h and 0.241 at 50 km/h.

## 5. Running the evaluations

### 5.1 One condition, one seed

`run_parallel.py` starts one CARLA server per slot, shares a queue of routes
between the slots, writes each route to its own folder under
`outputs/eval/<run-name>/` and appends one line per attempt to
`outputs/eval/<run-name>/results.jsonl`. Finished routes are skipped when the
runner is restarted.

```bash
export LEAD_RUNTIME_TYPE_CHECKING=false LEAD_SNOW_TRACKS=0
python scripts/winter/run_parallel.py \
    --checkpoint checkpoints/visiononly_resnet34_v1.5.1/seed0 \
    --routes-dir src/lead/routes/benchmark_routes/bench2drive --bench2drive \
    --slots 0:4,1:4 \
    --run-name b2d_seed0_snow_v45 \
    --snow medium
```

The flags for the four conditions:

| Condition       | Extra flags                               | Run name used in the study |
|-----------------|-------------------------------------------|----------------------------|
| Clear           | (none)                                    | `b2d_seed<s>`              |
| Friction        | `--tire-friction 0.3`                     | `b2d_seed<s>_friction`     |
| Snow            | `--snow medium`                           | `b2d_seed<s>_snow_v45`     |
| Snow + friction | `--snow medium --tire-friction 0.3`       | `b2d_seed<s>_snow_friction_v45` |
| Heavy snow      | `--snow heavy` (seed 0 only)              | `b2d_seed0_snow_heavy_v45` |

Useful options:

- `--slots gpu:count,...` decides how many CARLA instances run on which GPU.
  The study used `0:4,3:4,1:2,2:2`, which is 12 instances: four on each A40
  and two on each A10.
- `--route-timeout` is the wall-clock limit per route in seconds (default
  3600). With the v4.5 renderer a route runs about 23 times slower than real
  time, so 3600 s covers only about 153 s of game time. Use `--route-timeout
  7200` for snow runs, so that Bench2Drive's own 200 s game-time cap decides
  when a route ends.
- `--max-attempts` (default 3) is the total number of attempts per route.
  Only infrastructure failures (simulator crash, agent setup failure, invalid
  sensors, missing result) are retried. The Bench2Drive game-time cap
  (`Failed - TickRuntime`) is a driving outcome and is not retried.
- `--tm-seed` (default 0) and `--snow-seed` (default 0) were left at 0 in all runs.
- `--winter-video` writes `winter_view.mp4` per route, showing the six camera
  images exactly as the policy sees them. Useful for checking the renderer.

To check a run while it is going or afterwards:

```bash
python scripts/winter/summarize_results.py outputs/eval/b2d_seed0 outputs/eval/b2d_seed0_snow_v45 --expected 220
```

Scoring uses the first non-infrastructure attempt of each route (the default
`--attempt first`), so retries cannot improve a score.

### 5.2 The exact queues that were run

The folder `chains/` contains the shell scripts that produced every run in the
report. They are written for the server and use its paths (`~/master/lead`,
`/home/jensmj/micromamba/envs/lead`), so change those two paths before using
them elsewhere.

| Script                 | What it ran | Code version |
|------------------------|-------------|--------------|
| `winter_1019.sh`       | Clear seeds 1 and 2, friction seeds 0 to 2 (and an early v2.1 snow pair on seed 0) | before the snow hooks were final; the hooks are inactive in clear and friction runs |
| `snow_v34_1021.sh`     | Snow v3.4 and snow v3.4 + friction, seeds 0 to 2, heavy v3.4 seed 0 | commit `fd5e8803` |
| `snow_v45_1023.sh`     | Snow v4.5 and snow v4.5 + friction, seeds 0 to 2, heavy v4.5 seed 0 | commit `9ce10a86`, `LEAD_SNOW_TRACKS=0` |
| `rerun_7200_1203.sh`   | Re-run of the 42 route-runs (30 routes) that hit the 3600 s limit, now with 7200 s | same as above |
| `quick2x2_v45.sh`, `snowtest_*.sh`, `snowdev_record*.sh` | Short tests and scene recordings during development | not used for reported numbers |

The clear seed 0 run (`b2d_seed0`) and its repeat (`b2d_seed0_rep2`) were made
with the same runner before these chains.

Note on commits: the history on the server goes up to `0611485c`. The public
`winter` branch on GitHub was pushed as one commit, `5ea6f1f`, with the same
files. `snow_v45.py` in `5ea6f1f` is byte-identical to the one in `9ce10a86`.

## 6. Reproducing the numbers without re-running CARLA

A full evaluation takes days of GPU time (about 55 to 80 slot-hours per snow
run). The raw output of all 23 runs is therefore included, so every number in
the report can be recomputed in a few minutes.

1. Unpack the raw results into `outputs/eval/`:

   ```bash
   mkdir -p outputs/eval
   tar xzf scripts/winter/analysis/results/raw_eval_results.tgz -C outputs/eval
   ```

   The archive holds, for each run, `results.jsonl` (one line per attempt, with
   status and scores) and `<route>/checkpoint_endpoint.json` (the Bench2Drive
   record with all infractions). Videos and logs are not included.

2. Run the final analysis. The analysis job `957_v45_7200.sh` produced every
   number in Chapter 5 of the report. It is a bash file with Python inside, and
   it expects the server layout: `analyze_winter.py` in `~/master/analysis/`,
   the runs in `~/master/lead/outputs/eval/` and the route files in
   `~/master/lead/src/lead/routes/benchmark_routes/bench2drive/`. The simplest
   way to run it on another machine is to recreate that layout with links:

   ```bash
   mkdir -p ~/master/analysis ~/master/snowdev_tmp
   ln -s "$PWD" ~/master/lead                       # skip if ~/master/lead already is this repo
   cp scripts/winter/analysis/analyze_winter.py ~/master/analysis/
   bash scripts/winter/analysis/jobs/957_v45_7200.sh
   cat ~/master/snowdev_tmp/957_results.txt
   ```

   The output lists, for every run, the mean driving score (DS), route
   completion (RC), number of successful routes, all paired effects with 95 %
   bootstrap confidence intervals, the main effects and the interaction, the
   infraction totals and the per-scenario means. It also writes
   `~/master/analysis/winter_v45_7200/per_route.csv`, which should match
   `scripts/winter/analysis/results/winter_v45_7200/per_route.csv`.

3. The other jobs in `analysis/jobs/` work the same way:

   | Job                           | Purpose |
   |-------------------------------|---------|
   | `910_v45_results.sh`, `911_v45_infra.sh` | First v4.5 analysis (2026-10-28), before the 7200 s re-run. Superseded. |
   | `957_v45_7200.sh`             | Final analysis used in the report |
   | `962_tickruntime_check.sh`    | Confirms that `Failed - TickRuntime` is the 200 s game-time cap |
   | `968_stale_mask_sensitivity.sh` | Sensitivity analysis without the 17 Town12 routes with stale snow masks |

Statistical method (implemented in `analyze_winter.boot_ci`): paired route-level
bootstrap with 10 000 resamples and the 2.5 and 97.5 percentiles as the 95 %
interval. For effects pooled over the three seeds, each route is first averaged
over the seeds, so a route counts once. A route without any valid attempt is
scored 0.

## 7. Reproducing the figures and tables

Run these from the repository root after unpacking the raw results (section 6,
step 1). All scripts read `outputs/eval/` by default.

| Report item | Command |
|-------------|---------|
| Figures `v45_2x2_bars`, `v45_effects_forest`, `v45_infractions` (Experiment 4) | `python scripts/winter/analysis/plot_v45.py --out-dir figures/v45` |
| Figure `b2d_per_scenario` (Appendix, clear weather) | `python scripts/winter/analysis/plot_per_scenario.py --out figures/b2d_per_scenario` |
| Figure `b2d_friction_per_scenario` (Appendix, low friction) | `python scripts/winter/analysis/plot_per_scenario.py --runs b2d_seed0_friction b2d_seed1_friction b2d_seed2_friction --out figures/b2d_friction_per_scenario` |
| Table `tab:per-scenario-all` (Appendix) | `python scripts/winter/analysis/per_scenario_table.py --out figures/per_scenario_table` |
| Table and figure of the friction calibration (Chapter 4) | Values come straight from `analysis/results/friction_calibration/brake_test.csv` |

The snow renderer figures in Chapter 4 (`snow_v45_severity`,
`snow_v45_components`, `snow_versions_comparison`, `snow_versions_timeline`)
are made offline from recorded scenes, so they need CARLA only for the
recording step:

1. Record the scenes (front camera, 200 frames at 20 Hz, with depth and semantic images):

   ```bash
   python scripts/winter/record_scenes.py --port 2600 \
       --scenes Town10HD:ClearNoon Town10HD:ClearNight --out outputs/snow_scenes_depth
   ```

2. Render tiles with all renderer versions on the same frames:

   ```bash
   python scripts/winter/figures/render_report_tiles.py \
       --scenes outputs/snow_scenes_depth --src src/lead/winter --out tiles
   ```

3. Compose the figures (the report uses frame 120 of the Town10HD day and night scenes):

   ```bash
   python scripts/winter/figures/compose_snow_figures.py --tiles tiles --out figures \
       --day Town10HD_ClearNoon:120 --night Town10HD_ClearNight:120
   ```

4. Optional: a side-by-side video of all versions on one scene:

   ```bash
   python scripts/winter/figures/render_versions_video.py \
       --scene outputs/snow_scenes_depth/Town10HD_ClearNoon.npz --src src/lead/winter \
       --out videos/snow_versions_Town10HD_ClearNoon.mp4
   ```

v4.5 is rendered with tracks off in all figures, as in the evaluation runs.
The traffic in a newly recorded scene may differ from the one in the report,
because recording uses CARLA's autopilot.

## 8. Where each result in the report comes from

| Report section | Runs | Produced by |
|----------------|------|-------------|
| 4.2.4 Friction calibration (table and plot) | brake test | `brake_test.py`, `brake_test.csv` |
| 5.3 Experiment 1, baseline and repeat | `b2d_seed0`, `b2d_seed1`, `b2d_seed2`, `b2d_seed0_rep2` | job 957 |
| 5.4 Experiment 2, low friction | `b2d_seed<s>_friction` | job 957 |
| 5.5 Experiment 3, snow, heavy snow, v3.4 | `b2d_seed<s>_snow_v45`, `b2d_seed0_snow_heavy_v45`, `b2d_seed<s>_snow_v34` | job 957 |
| 5.6 Experiment 4, 2x2 design | the four v4.5 cells | job 957, `plot_v45.py` |
| 6.3 Stale snow masks (17 Town12 routes) | v4.5 runs | job 968 |
| Appendix A, per-scenario figures and table | clear, friction and v4.5 cells | `plot_per_scenario.py`, `per_scenario_table.py` |

## 9. Known limitations and pitfalls

- **Simulator noise.** Two identical clear runs of seed 0 differ on 38 of 220
  routes, although the mean changes by only -0.40 DS [-2.98, +2.20]. Compare
  means over all routes, not single routes.
- **Wall-clock limit.** With the default 3600 s, slow snow routes are cut off
  before the 200 s game-time cap and scored 0. This inflated the snow x
  friction interaction in the first analysis. Use 7200 s for snow runs.
- **Stale snow masks.** On 17 Town12 routes the semantic mask camera was late
  on more than half of the frames, so the ground cover was drawn with an old or
  missing mask. The agent logs these frames at the end of each route. Dropping
  these routes does not change the conclusions (job 968).
- **Infraction counts.** `analyze_winter.load_run` takes the driving score from
  the first valid attempt, but reads infractions from the route folder, which
  holds the last attempt. In the early clear and friction runs the runner still
  retried game-time-cap routes, so for a few routes the two can come from
  different attempts. This has not been checked and only affects infraction
  counts, not the driving score.
- **Old runner behaviour.** The first runner version flagged `TickRuntime` as an
  infrastructure failure. `analyze_winter.py` and `summarize_results.py` treat
  it as a driving outcome for all runs, so the scores are consistent.
- **Friction read-back.** See section 2: verify friction by behaviour, not by the API.
- **Other road users.** Low friction is applied to the ego vehicle only, and
  the snow is image-space only (no effect on other sensors, geometry or physics).
