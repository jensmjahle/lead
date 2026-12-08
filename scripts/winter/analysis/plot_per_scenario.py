#!/usr/bin/env python3
"""Per-scenario driving score of the clear-weather baseline (Bench2Drive, 220 routes).

One row per Bench2Drive scenario type (5 routes each). Dots are the driving
scores of the individual routes in every evaluation seed, coloured by how the
route ended; the black bar is the scenario mean over routes and seeds. Rows are
sorted by that mean, worst first.

Scoring follows analyze_winter.load_run: first valid attempt per route, the
Bench2Drive 200 s game-time cap (TickRuntime) is a driving outcome, and a route
without a valid attempt scores 0.

Example (on vc05):
    python scripts/winter/analysis/plot_per_scenario.py --eval-dir outputs/eval \
        --runs b2d_seed0 b2d_seed1 b2d_seed2 --out figures/b2d_per_scenario
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_winter as aw  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ROUTES_DIR = REPO / "src/lead/routes/benchmark_routes/bench2drive"
OUTCOMES = [  # (label, colour, marker)
    ("completed", "#2a6fdb", "o"),
    ("agent blocked", "#e8613c", "s"),
    ("200 s game-time cap", "#1aa37a", "D"),
    ("other failure", "#7a3a62", "^"),
    ("no valid attempt", "#888888", "x"),
]


def outcome(status: str) -> str:
    status = str(status)
    if status == "infra":
        return "no valid attempt"
    if status.startswith(("Completed", "Perfect")):
        return "completed"
    if "blocked" in status:
        return "agent blocked"
    if "TickRuntime" in status:
        return "200 s game-time cap"
    return "other failure"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--runs", nargs="+", default=["b2d_seed0", "b2d_seed1", "b2d_seed2"])
    parser.add_argument("--out", type=Path, default=Path("figures/b2d_per_scenario"), help="Output path without extension")
    parser.add_argument("--title", default="TFv6 camera-only (ResNet-34, v1.5.1), clear weather, Bench2Drive 220 routes, CARLA 0.9.16")
    args = parser.parse_args()

    runs = [aw.load_run(args.eval_dir / r) for r in args.runs]
    routes = sorted(runs[0], key=lambda r: (len(r), r))
    scen = {r: aw.scenario_of(ROUTES_DIR, r) for r in routes}

    points = defaultdict(list)  # scenario -> [(ds, outcome)]
    for run in runs:
        for r in routes:
            rec = run.get(r, {"ds": 0.0, "status": "infra"})
            points[scen[r]].append((rec["ds"], outcome(rec["status"])))
    means = {s: np.mean([p[0] for p in pts]) for s, pts in points.items()}
    order = sorted(means, key=lambda s: (means[s], s))
    run_ds = [np.mean([run.get(r, {"ds": 0.0})["ds"] for r in routes]) for run in runs]
    lossless = sum(1 for s in order if means[s] >= 100 - 1e-6)

    fig, ax = plt.subplots(figsize=(8, 0.26 * len(order) + 1.6))
    rng = np.random.default_rng(0)
    seen = set()
    for i, s in enumerate(order):
        for ds, oc in points[s]:
            label, color, marker = next(o for o in OUTCOMES if o[0] == oc)
            ax.scatter(ds, i + rng.uniform(-0.22, 0.22), color=color, marker=marker, s=16, alpha=0.85,
                       edgecolors="white", linewidths=0.4, zorder=3, label=label if label not in seen else None)
            seen.add(label)
        ax.plot([means[s]] * 2, [i - 0.38, i + 0.38], color="black", lw=2, zorder=4)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.invert_yaxis()
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(-3, 103)
    ax.xaxis.grid(True, color="#dddddd")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    seeds = " / ".join(f"{d:.2f}" for d in run_ds)
    ax.set_title(f"{args.title}\nDS {np.mean(run_ds):.2f} (seeds {seeds}); "
                 f"{lossless} of {len(order)} scenario types without loss", fontsize=9, loc="left")
    ax.set_xlabel(f"Driving score per route and seed (bar = scenario mean, 5 routes x {len(runs)} seeds)", fontsize=9)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"DS {np.mean(run_ds):.2f} seeds {seeds}; lossless {lossless}/{len(order)}")
    for s in order[:12]:
        print(f"  {s:45s} {means[s]:6.1f}")
    print("written", args.out)


if __name__ == "__main__":
    main()
