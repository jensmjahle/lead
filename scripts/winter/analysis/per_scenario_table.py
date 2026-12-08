#!/usr/bin/env python3
"""Per-scenario driving score table for the appendix (Bench2Drive, 220 routes).

For every Bench2Drive scenario type (5 routes each) the mean driving score over
routes and the three evaluation seeds is computed for clear, low friction,
snow (v4.5, medium) and snow + friction. Scoring follows
analyze_winter.load_run (first valid attempt, game-time cap is a driving outcome).
Writes a CSV and a LaTeX longtable body.

Example (on vc05):
    python scripts/winter/analysis/per_scenario_table.py --out figures/per_scenario_table
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_winter as aw  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ROUTES_DIR = REPO / "src/lead/routes/benchmark_routes/bench2drive"
CONDITIONS = {
    "clear": ["b2d_seed0", "b2d_seed1", "b2d_seed2"],
    "friction": ["b2d_seed0_friction", "b2d_seed1_friction", "b2d_seed2_friction"],
    "snow": ["b2d_seed0_snow_v45", "b2d_seed1_snow_v45", "b2d_seed2_snow_v45"],
    "snow_friction": ["b2d_seed0_snow_friction_v45", "b2d_seed1_snow_friction_v45", "b2d_seed2_snow_friction_v45"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--out", type=Path, default=Path("figures/per_scenario_table"), help="Output path without extension")
    args = parser.parse_args()

    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    totals: dict[str, list[float]] = defaultdict(list)
    for cond, runs in CONDITIONS.items():
        for run in runs:
            for route, rec in aw.load_run(args.eval_dir / run).items():
                scen = aw.scenario_of(ROUTES_DIR, route)
                scores[scen][cond].append(rec["ds"])
                totals[cond].append(rec["ds"])

    rows = []
    for scen, by_cond in scores.items():
        m = {c: float(np.mean(by_cond[c])) for c in CONDITIONS}
        rows.append((scen, len(by_cond["clear"]) // 3, m))
    rows.sort(key=lambda r: r[2]["clear"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "routes", *CONDITIONS, "d_friction", "d_snow", "d_snow_friction"])
        for scen, n, m in rows:
            w.writerow([scen, n, *(f"{m[c]:.1f}" for c in CONDITIONS),
                        f"{m['friction'] - m['clear']:.1f}", f"{m['snow'] - m['clear']:.1f}",
                        f"{m['snow_friction'] - m['clear']:.1f}"])

    def fmt(x: float) -> str:
        return f"$-${abs(x):.1f}" if x < -0.05 else (f"+{x:.1f}" if x > 0.05 else "0.0")

    with open(args.out.with_suffix(".tex"), "w") as f:
        for scen, n, m in rows:
            name = scen.replace("_", "\\_")
            f.write(f"{name} & {m['clear']:.1f} & {m['friction']:.1f} & {fmt(m['friction'] - m['clear'])} & "
                    f"{m['snow']:.1f} & {fmt(m['snow'] - m['clear'])} & {m['snow_friction']:.1f} & "
                    f"{fmt(m['snow_friction'] - m['clear'])} \\\\\n")
        t = {c: float(np.mean(v)) for c, v in totals.items()}
        f.write("\\midrule\n")
        f.write(f"All 220 routes & {t['clear']:.2f} & {t['friction']:.2f} & {fmt(t['friction'] - t['clear'])} & "
                f"{t['snow']:.2f} & {fmt(t['snow'] - t['clear'])} & {t['snow_friction']:.2f} & "
                f"{fmt(t['snow_friction'] - t['clear'])} \\\\\n")
    print(f"{len(rows)} scenario types; totals " + ", ".join(f"{c} {v:.2f}" for c, v in t.items()))


if __name__ == "__main__":
    main()
