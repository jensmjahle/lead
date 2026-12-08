cd ~/master/analysis
/home/jensmj/micromamba/envs/lead/bin/python - <<'PY'
import sys, json, numpy as np
from collections import Counter
from pathlib import Path
sys.path.insert(0, ".")
import analyze_winter as aw
ev = Path.home() / "master/lead/outputs/eval"
runs = {}
for s in (0,1,2):
    runs.update({f"c{s}": f"b2d_seed{s}", f"f{s}": f"b2d_seed{s}_friction", f"s{s}": f"b2d_seed{s}_snow_v45", f"sf{s}": f"b2d_seed{s}_snow_friction_v45"})
runs["h0"] = "b2d_seed0_snow_heavy_v45"; runs["h34"] = "b2d_seed0_snow_heavy_v34"
for s in (0,1,2): runs[f"s34_{s}"] = f"b2d_seed{s}_snow_v34"
d = {k: aw.load_run(ev / v) for k, v in runs.items()}
routes = sorted(set(d["c0"]), key=lambda r: (len(r), r))
print("== infra failures: route -> statuses of all attempts")
for k in ["s0","sf0","sf1","sf2","h0"]:
    bad = [r for r in routes if not d[k][r]["valid"]]
    print(runs[k], len(bad))
    for r in bad:
        st = [ (json.loads(l)["status"], json.loads(l).get("infra_failure")) for l in open(ev/runs[k]/"results.jsonl") if json.loads(l)["route"]==r]
        print("   ", r, st[:4])
    errs = Counter()
    for l in open(ev/runs[k]/"results.jsonl"):
        j = json.loads(l)
        if j.get("infra_failure"): errs[str(j.get("status"))[:80]] += 1
    print("   attempt-level infra statuses:", errs.most_common(5))
print("== sensitivity: drop routes that are infra in ANY v45 run (common valid set)")
anybad = {r for k in d for r in routes if not d[k][r]["valid"]}
keep = [i for i, r in enumerate(routes) if r not in anybad]
print("routes kept", len(keep), "dropped", len(anybad))
v = lambda k: np.array([d[k][r]["ds"] for r in routes])[keep]
for k in runs: print(f"{runs[k]:30s} DS {v(k).mean():6.2f}")
mean = lambda p: np.mean([v(f"{p}{s}") for s in (0,1,2)], axis=0)
c, sn, f, sf = mean("c"), mean("s"), mean("f"), mean("sf")
print("seed means: clear %.2f snow %.2f friction %.2f snow+friction %.2f" % (c.mean(), sn.mean(), f.mean(), sf.mean()))
for lab, e in [("snow (clear)", sn-c), ("friction (clear)", f-c), ("snow (friction)", sf-f), ("snow+friction vs clear", sf-c), ("snow main", ((sn-c)+(sf-f))/2), ("friction main", ((f-c)+(sf-sn))/2), ("interaction", (sf-f)-(sn-c))]:
    m, lo, hi = aw.boot_ci(e); print(f"pooled {lab:24s} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
for a,b in [("h0","c0"),("h0","s0"),("h0","h34")]:
    x=v(a)-v(b); m,lo,hi=aw.boot_ci(x); print(f"{runs[a]} - {runs[b]} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
PY
