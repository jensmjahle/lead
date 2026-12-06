#!/usr/bin/env python3
"""Figures for the snow v4.5 2x2 experiment (Bench2Drive, 3 evaluation seeds).

Produces, from the per-run results.jsonl files:
    v45_2x2_bars       mean driving score per cell, v3.4 vs v4.5, dots = seeds
    v45_effects_forest pooled paired effects with 95 % bootstrap CIs, v4.5 vs v3.4
    v45_infractions    infraction counts per cell (seed mean), plus heavy v4.5 (seed 0)

Scoring follows analyze_winter.load_run (first valid attempt per route, the
Bench2Drive game-time cap counts as a driving outcome, routes without a valid
attempt score 0). Effects are computed on per-route seed means and bootstrapped
over routes with analyze_winter.boot_ci.

Example (on vc05):
    python scripts/winter/analysis/plot_v45.py --eval-dir outputs/eval --out-dir figures/v45
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_winter as aw  # noqa: E402

SEEDS = (0, 1, 2)
C_V45, C_V34 = "#2c5d8a", "#a0b4ca"
CELL_COLORS = {"clear": "#bbbbbb", "snow": C_V45, "friction": "#c98a3a", "sf": "#7a3a62", "heavy": "#1f2f45"}
INFRACTIONS = [("collisions_vehicle", "Vehicle coll."), ("collisions_layout", "Layout coll."),
               ("outside_route_lanes", "Outside lanes"), ("vehicle_blocked", "Blocked"), ("red_light", "Red light")]


def run_names(version: str) -> dict[str, str]:
    """Map cell keys (c0, f0, s0, sf0, ...) to run directory names for one snow version."""
    names = {}
    for s in SEEDS:
        names[f"c{s}"] = f"b2d_seed{s}"
        names[f"f{s}"] = f"b2d_seed{s}_friction"
        names[f"s{s}"] = f"b2d_seed{s}_snow_{version}"
        names[f"sf{s}"] = f"b2d_seed{s}_snow_friction_{version}"
    return names


def load(eval_dir: Path, version: str) -> tuple[dict, list[str]]:
    data = {k: aw.load_run(eval_dir / v) for k, v in run_names(version).items()}
    routes = sorted(data["c0"], key=lambda r: (len(r), r))
    return data, routes


def ds(data: dict, routes: list[str], key: str) -> np.ndarray:
    return np.array([data[key].get(r, {"ds": 0.0})["ds"] for r in routes])


def seed_mean(data: dict, routes: list[str], prefix: str) -> np.ndarray:
    return np.mean([ds(data, routes, f"{prefix}{s}") for s in SEEDS], axis=0)


def effects(data: dict, routes: list[str]) -> dict[str, tuple[float, float, float]]:
    c, sn, f, sf = (seed_mean(data, routes, p) for p in ("c", "s", "f", "sf"))
    diffs = {
        "Snow (in clear)": sn - c,
        "Snow (in friction)": sf - f,
        "Friction (in clear)": f - c,
        "Snow main effect": ((sn - c) + (sf - f)) / 2,
        "Friction main effect": ((f - c) + (sf - sn)) / 2,
        "Interaction": (sf - f) - (sn - c),
    }
    return {k: aw.boot_ci(v) for k, v in diffs.items()}


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, out_dir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_bars(v45, v34, out_dir: Path) -> None:
    cells = [("c", "Clear"), ("f", "Friction 0.3"), ("s", "Snow medium"), ("sf", "Snow + friction")]
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.36
    for j, ((data, routes), label, color) in enumerate([(v34, "Snow v3.4", C_V34), (v45, "Snow v4.5", C_V45)]):
        for i, (p, _) in enumerate(cells):
            per_seed = [ds(data, routes, f"{p}{s}").mean() for s in SEEDS]
            x = i + (j - 0.5) * width
            ax.bar(x, np.mean(per_seed), width, color=color, label=label if i == 0 else None)
            ax.scatter([x] * len(per_seed), per_seed, color="black", s=14, zorder=3)
            ax.text(x, max(per_seed) + 0.8, f"{np.mean(per_seed):.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(cells)), [c[1] for c in cells])
    ax.set_ylim(50, 100)
    ax.set_ylabel("Driving score (220 routes)")
    ax.set_title("Bench2Drive 2×2, mean of 3 seeds (dots = seeds). Clear and friction cells are shared.", fontsize=10)
    ax.legend(frameon=False, loc="lower left")
    style(ax)
    save(fig, out_dir, "v45_2x2_bars")


def plot_forest(v45, v34, out_dir: Path) -> None:
    e45, e34 = effects(*v45), effects(*v34)
    # v3.4 has no snow-in-friction estimate in the reported table; keep the figure consistent with it.
    e34.pop("Snow (in friction)", None)
    labels = list(e45)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k, (eff, color, marker, off, name) in enumerate([(e45, C_V45, "o", -0.12, "v4.5"), (e34, C_V34, "s", 0.12, "v3.4")]):
        for i, lab in enumerate(labels):
            if lab not in eff:
                continue
            m, lo, hi = eff[lab]
            ax.errorbar(m, i + off, xerr=[[m - lo], [hi - m]], fmt=marker, color=color, capsize=3,
                        markersize=7, label=name if i == 0 else None)
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired difference in DS, pooled over 3 seeds (95 % bootstrap CI)")
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    save(fig, out_dir, "v45_effects_forest")


def infraction_total(data: dict, key: str, name: str) -> int:
    return sum(rec["infractions"].get(name, 0) for rec in data[key].values() if "infractions" in rec)


def plot_infractions(v45, heavy: dict, out_dir: Path) -> None:
    data, _ = v45
    groups = [("clear", "Clear", "c"), ("snow", "Snow v4.5", "s"), ("friction", "Friction", "f"), ("sf", "Snow+friction", "sf")]
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.16
    for j, (ckey, label, p) in enumerate(groups + [("heavy", "Heavy v4.5 (s0)", None)]):
        vals = []
        for name, _ in INFRACTIONS:
            if p is None:
                vals.append(infraction_total(heavy, "h0", name))
            else:
                vals.append(np.mean([infraction_total(data, f"{p}{s}", name) for s in SEEDS]))
        ax.bar(np.arange(len(INFRACTIONS)) + (j - 2) * width, vals, width, color=CELL_COLORS[ckey], label=label)
    ax.set_xticks(range(len(INFRACTIONS)), [lab for _, lab in INFRACTIONS])
    ax.set_ylabel("Count over 220 routes (seed mean)")
    ax.legend(frameon=False, loc="upper right")
    style(ax)
    save(fig, out_dir, "v45_infractions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures/v45"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    v45, v34 = load(args.eval_dir, "v45"), load(args.eval_dir, "v34")
    heavy = {"h0": aw.load_run(args.eval_dir / "b2d_seed0_snow_heavy_v45")}
    plot_bars(v45, v34, args.out_dir)
    plot_forest(v45, v34, args.out_dir)
    plot_infractions(v45, heavy, args.out_dir)
    for lab, (m, lo, hi) in effects(*v45).items():
        print(f"v4.5 {lab:22s} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
    print("figures in", args.out_dir)


if __name__ == "__main__":
    main()
