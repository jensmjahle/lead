#!/usr/bin/env python3
"""Analyse the clear / friction / snow evaluation runs of the winter study.

Scoring follows summarize_results.py: per route the first attempt that is not an
infrastructure failure; a route without any valid attempt scores 0 (DS_all).
Paired statistics use route-level differences with a percentile bootstrap.
Writes analysis.json and per_route.csv to --out and prints a text report.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RUNS = {
    ("clear", 0): "b2d_seed0", ("clear_rep", 0): "b2d_seed0_rep2",
    ("friction", 0): "b2d_seed0_friction", ("snow", 0): "b2d_seed0_snow",
    ("snow_friction", 0): "b2d_seed0_snow_friction",
    ("clear", 1): "b2d_seed1", ("clear", 2): "b2d_seed2",
    ("friction", 1): "b2d_seed1_friction", ("friction", 2): "b2d_seed2_friction",
}
INFRACTION_KEYS = ["collisions_vehicle", "collisions_pedestrian", "collisions_layout", "red_light", "stop_infraction",
                   "outside_route_lanes", "route_dev", "vehicle_blocked", "yield_emergency_vehicle_infractions",
                   "scenario_timeouts", "route_timeout"]


def load_run(run_dir: Path) -> dict[str, dict]:
    records: dict[str, list] = defaultdict(list)
    for line in open(run_dir / "results.jsonl"):
        r = json.loads(line)
        records[r["route"]].append(r)
    out = {}
    for route, attempts in records.items():
        # The first runner version flagged the Bench2Drive game-time cap (TickRuntime) as an
        # infrastructure failure; it is a driving outcome and is scored as such.
        valid = [a for a in attempts if a.get("scores") and
                 (not a.get("infra_failure") or "TickRuntime" in str(a.get("status")))]
        if not valid:
            out[route] = {"ds": 0.0, "rc": 0.0, "status": "infra", "valid": False}
            continue
        a = valid[0]
        s = a["scores"]
        out[route] = {"ds": float(s["score_composed"]), "rc": float(s["score_route"]),
                      "penalty": float(s["score_penalty"]), "status": a["status"], "valid": True}
    # Infractions of the stored route directory (the last attempt written there).
    for route, rec in out.items():
        f = run_dir / route / "checkpoint_endpoint.json"
        counts = Counter()
        if f.exists():
            try:
                j = json.load(open(f))
                for r in j.get("_checkpoint", {}).get("records", []):
                    for k, v in r.get("infractions", {}).items():
                        if k in INFRACTION_KEYS and v:
                            counts[k] += len(v)
            except (json.JSONDecodeError, OSError):
                pass
        rec["infractions"] = dict(counts)
    return out


def scenario_of(routes_dir: Path, route: str) -> str:
    f = routes_dir / f"{route}.xml"
    if not f.exists():
        return "unknown"
    m = re.findall(r'<scenario[^>]*type="([^"]+)"', f.read_text())
    return m[0] if m else "none"


def boot_ci(x: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=Path.home() / "master/lead/outputs/eval")
    ap.add_argument("--routes", type=Path, default=Path.home() / "master/lead/src/lead/routes/benchmark_routes/bench2drive")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = {key: load_run(args.eval / name) for key, name in RUNS.items()}
    routes = sorted(set().union(*[set(d) for d in data.values()]), key=lambda r: (len(r), r))
    scen = {r: scenario_of(args.routes, r) for r in routes}
    report: dict = {"runs": {}, "paired": {}, "seeds": {}, "two_by_two": {}, "scenarios": {}, "infractions": {}}

    def vec(key, field="ds"):
        return np.array([data[key].get(r, {"ds": 0.0, "rc": 0.0}).get(field, 0.0) for r in routes])

    print("== Runs (first valid attempt; missing route = 0)")
    for key, name in RUNS.items():
        d = data[key]
        ds, rc = vec(key), vec(key, "rc")
        success = sum(1 for r in routes if d.get(r, {}).get("ds", 0) >= 99.999 and d.get(r, {}).get("status") in ("Completed", "Perfect"))
        statuses = Counter(d.get(r, {}).get("status", "missing") for r in routes)
        report["runs"][name] = {"ds": ds.mean(), "rc": rc.mean(), "success": success / len(routes),
                                "n": len(routes), "statuses": dict(statuses)}
        print(f"{name:26s} DS {ds.mean():6.2f}  RC {rc.mean():6.2f}  success {success:3d}/{len(routes)}  {dict(statuses)}")

    print("\n== Paired comparisons (route-level dDS, bootstrap 95 % CI)")
    pairs = [(("clear_rep", 0), ("clear", 0))] + [(("friction", s), ("clear", s)) for s in (0, 1, 2)] + \
            [(("snow", 0), ("clear", 0)), (("snow_friction", 0), ("clear", 0)), (("snow_friction", 0), ("friction", 0)),
             (("snow_friction", 0), ("snow", 0))]
    for a, b in pairs:
        d = vec(a) - vec(b)
        m, lo, hi = boot_ci(d)
        worse, better = int((d < -1e-6).sum()), int((d > 1e-6).sum())
        name = f"{RUNS[a]} - {RUNS[b]}"
        report["paired"][name] = {"mean": m, "ci": [lo, hi], "worse": worse, "better": better, "equal": len(d) - worse - better}
        print(f"{name:45s} {m:+7.2f} [{lo:+6.2f}, {hi:+6.2f}]  worse {worse:3d} better {better:3d}")

    print("\n== Seeds")
    clear = [vec(("clear", s)).mean() for s in (0, 1, 2)]
    fric = [vec(("friction", s)).mean() for s in (0, 1, 2)]
    d_seed = [f - c for f, c in zip(fric, clear)]
    report["seeds"] = {"clear": clear, "friction": fric, "clear_mean": float(np.mean(clear)), "clear_sd": float(np.std(clear, ddof=1)),
                       "friction_mean": float(np.mean(fric)), "friction_sd": float(np.std(fric, ddof=1)), "d_per_seed": d_seed}
    print(f"clear    {['%.2f' % x for x in clear]} mean {np.mean(clear):.2f} +/- {np.std(clear, ddof=1):.2f} (authors 87.6 +/- 1.2)")
    print(f"friction {['%.2f' % x for x in fric]} mean {np.mean(fric):.2f} +/- {np.std(fric, ddof=1):.2f}")
    pooled = np.concatenate([vec(("friction", s)) - vec(("clear", s)) for s in (0, 1, 2)])
    m, lo, hi = boot_ci(pooled)
    report["seeds"]["friction_pooled"] = {"mean": m, "ci": [lo, hi], "n": len(pooled)}
    print(f"friction effect pooled over seeds (n={len(pooled)} route-seed pairs): {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    # Consistency: routes that lose under friction in all three seeds.
    lose = np.stack([(vec(("friction", s)) - vec(("clear", s))) < -1e-6 for s in (0, 1, 2)])
    print(f"routes worse under friction in 3/3 seeds: {int(lose.all(axis=0).sum())}, in >=2: {int((lose.sum(axis=0) >= 2).sum())}")
    report["seeds"]["worse_all_three"] = int(lose.all(axis=0).sum())

    print("\n== 2x2, seed 0 (snow = v2.1 medium, friction = 0.3)")
    c, s_, f, sf = vec(("clear", 0)), vec(("snow", 0)), vec(("friction", 0)), vec(("snow_friction", 0))
    effects = {"snow (main)": ((s_ - c) + (sf - f)) / 2, "friction (main)": ((f - c) + (sf - s_)) / 2,
               "interaction": (sf - f) - (s_ - c)}
    for k, v in effects.items():
        m, lo, hi = boot_ci(v)
        report["two_by_two"][k] = {"mean": m, "ci": [lo, hi]}
        print(f"{k:16s} {m:+7.2f} [{lo:+6.2f}, {hi:+6.2f}]")
    report["two_by_two"]["cells"] = {"clear": c.mean(), "snow": s_.mean(), "friction": f.mean(), "snow_friction": sf.mean(),
                                     "additive_prediction": c.mean() + (s_.mean() - c.mean()) + (f.mean() - c.mean())}
    print(f"cells: clear {c.mean():.2f} snow {s_.mean():.2f} friction {f.mean():.2f} both {sf.mean():.2f} "
          f"(additive prediction {report['two_by_two']['cells']['additive_prediction']:.2f})")

    print("\n== Infractions per condition (counts over 220 routes; seed 0 unless noted)")
    for key in [("clear", 0), ("clear_rep", 0), ("snow", 0), ("friction", 0), ("snow_friction", 0), ("friction", 1), ("friction", 2), ("clear", 1), ("clear", 2)]:
        tot = Counter()
        for r in routes:
            tot.update(data[key].get(r, {}).get("infractions", {}))
        report["infractions"][RUNS[key]] = dict(tot)
        print(f"{RUNS[key]:26s} " + "  ".join(f"{k.replace('collisions_', 'col_')}={tot.get(k, 0)}" for k in INFRACTION_KEYS if tot.get(k, 0)))

    print("\n== Scenario types: mean DS (seed 0 cells; friction effect pooled over 3 seeds)")
    groups = defaultdict(list)
    for i, r in enumerate(routes):
        groups[scen[r]].append(i)
    rows = []
    for g, idx in groups.items():
        idx = np.array(idx)
        fr = np.mean([(vec(("friction", s)) - vec(("clear", s)))[idx].mean() for s in (0, 1, 2)])
        rows.append((g, len(idx), c[idx].mean(), s_[idx].mean(), f[idx].mean(), sf[idx].mean(), fr))
        report["scenarios"][g] = {"n": len(idx), "clear": c[idx].mean(), "snow": s_[idx].mean(), "friction": f[idx].mean(),
                                  "snow_friction": sf[idx].mean(), "friction_effect_3seeds": fr}
    rows.sort(key=lambda x: x[6])
    print(f"{'scenario':42s} n  clear  snow  fric  both  dFric(3 seeds)")
    for g, n, a1, a2, a3, a4, fr in rows:
        print(f"{g:42s} {n:2d} {a1:6.1f} {a2:5.1f} {a3:5.1f} {a4:5.1f} {fr:+7.1f}")

    with open(args.out / "per_route.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["route", "scenario"] + [RUNS[k] for k in RUNS])
        for r in routes:
            w.writerow([r, scen[r]] + [f"{data[k].get(r, {}).get('ds', 0.0):.2f}" for k in RUNS])
    with open(args.out / "analysis.json", "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"\nwrote {args.out}/analysis.json and per_route.csv")


if __name__ == "__main__":
    main()
