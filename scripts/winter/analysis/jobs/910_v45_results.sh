echo "== host/date"; hostname; date
echo "== tmux"; tmux ls 2>&1
echo "== chain log tail"; tail -25 ~/master/chains/snow_v45_1023.log
echo "== run sizes"
cd ~/master/lead/outputs/eval
for r in b2d_seed{0,1,2}_snow_v45 b2d_seed{0,1,2}_snow_friction_v45 b2d_seed0_snow_heavy_v45; do
  n=$( [ -f $r/results.jsonl ] && python3 -c "import json;print(len({json.loads(l)['route'] for l in open('$r/results.jsonl')}))" || echo 0)
  echo "$r routes=$n  mtime=$(stat -c %y $r/results.jsonl 2>/dev/null)"
done
ls -d *v45* *v4* 2>/dev/null
cd ~/master/analysis
/home/jensmj/micromamba/envs/lead/bin/python - <<'PY'
import sys, json, numpy as np
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, ".")
import analyze_winter as aw
ev = Path.home() / "master/lead/outputs/eval"
rdir = Path.home() / "master/lead/src/lead/routes/benchmark_routes/bench2drive"
names = {}
for s in (0, 1, 2):
    names.update({f"c{s}": f"b2d_seed{s}", f"f{s}": f"b2d_seed{s}_friction",
                  f"s{s}": f"b2d_seed{s}_snow_v45", f"sf{s}": f"b2d_seed{s}_snow_friction_v45",
                  f"s34_{s}": f"b2d_seed{s}_snow_v34", f"sf34_{s}": f"b2d_seed{s}_snow_friction_v34"})
names["h0"] = "b2d_seed0_snow_heavy_v45"; names["h34"] = "b2d_seed0_snow_heavy_v34"
names["s21"] = "b2d_seed0_snow"; names["sf21"] = "b2d_seed0_snow_friction"; names["rep"] = "b2d_seed0_rep2"
d = {}
for k, v in names.items():
    try: d[k] = aw.load_run(ev / v)
    except Exception as e: print("MISSING", v, e)
routes = sorted(set(d["c0"]), key=lambda r: (len(r), r))
print("n routes", len(routes))
v = lambda k, f="ds": np.array([d[k].get(r, {"ds": 0.0, "rc": 0.0}).get(f, 0.0) for r in routes])
print("== per run: DS, RC, success, ok/infra")
for k in names:
    if k not in d: continue
    ds, rc = v(k), v(k, "rc")
    inf = sum(1 for r in routes if not d[k].get(r, {"valid": False}).get("valid"))
    print(f"{names[k]:30s} n={len(d[k]):3d} DS {ds.mean():6.2f} RC {rc.mean():6.2f} success {(ds>=99.999).sum():3d} infra/missing {inf}")
print("== paired")
pairs = [("s0","c0"),("s1","c1"),("s2","c2"),("sf0","f0"),("sf1","f1"),("sf2","f2"),("sf0","c0"),("sf1","c1"),("sf2","c2"),
         ("h0","c0"),("h0","s0"),("s0","s34_0"),("s1","s34_1"),("s2","s34_2"),("sf0","sf34_0"),("h0","h34"),("s0","s21"),("rep","c0")]
for a, b in pairs:
    if a not in d or b not in d: continue
    x = v(a) - v(b); m, lo, hi = aw.boot_ci(x)
    print(f"{names[a]:30s} - {names[b]:26s} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] worse {(x<-1e-6).sum():3d} better {(x>1e-6).sum():3d}")
mean = lambda p: np.mean([v(f"{p}{s}") for s in (0,1,2)], axis=0)
c, sn, f, sf = mean("c"), mean("s"), mean("f"), mean("sf")
print("seed means: clear %.2f  snow %.2f  friction %.2f  snow+friction %.2f" % (c.mean(), sn.mean(), f.mean(), sf.mean()))
for p in "c s f sf".split():
    print(p, "per-seed", [round(float(v(f"{p}{s}").mean()),2) for s in (0,1,2)], "sd %.2f" % np.std([v(f"{p}{s}").mean() for s in (0,1,2)], ddof=1))
eff = [("snow (clear)", sn-c), ("friction (clear)", f-c), ("snow (friction)", sf-f), ("snow+friction vs clear", sf-c),
       ("snow main", ((sn-c)+(sf-f))/2), ("friction main", ((f-c)+(sf-sn))/2), ("interaction", (sf-f)-(sn-c))]
for lab, e in eff:
    m, lo, hi = aw.boot_ci(e); print(f"pooled 3 seeds {lab:24s} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
# per-seed interaction
for s in (0,1,2):
    e = (v(f"sf{s}")-v(f"f{s}"))-(v(f"s{s}")-v(f"c{s}")); m, lo, hi = aw.boot_ci(e)
    print(f"seed {s} interaction {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
# routes worse under snow in all 3 seeds
w = sum(1 for i in range(len(routes)) if all(v(f"s{s}")[i] < v(f"c{s}")[i]-1e-6 for s in (0,1,2)))
w2 = sum(1 for i in range(len(routes)) if sum(v(f"s{s}")[i] < v(f"c{s}")[i]-1e-6 for s in (0,1,2))>=2)
print(f"routes worse under snow v45 in all 3 seeds: {w}, in >=2 seeds: {w2}")
print("== infractions (totals over 220 routes)")
keys = aw.INFRACTION_KEYS
cols = ["c0","c1","c2","s0","s1","s2","f0","f1","f2","sf0","sf1","sf2","h0","s34_0","s21"]
cols = [k for k in cols if k in d]
print("key".ljust(38) + " ".join(k.rjust(6) for k in cols))
for key in keys:
    print(key.ljust(38) + " ".join(str(sum(d[k][r]["infractions"].get(key,0) for r in d[k])).rjust(6) for k in cols))
print("== per scenario (3-seed mean DS)  clear / snow / friction / snow+friction  ; snow-clear")
scen = {r: aw.scenario_of(rdir, r) for r in routes}
byS = defaultdict(list)
for i, r in enumerate(routes): byS[scen[r]].append(i)
rows = []
for sname, idx in byS.items():
    idx = np.array(idx)
    rows.append((sname, len(idx), c[idx].mean(), sn[idx].mean(), f[idx].mean(), sf[idx].mean()))
rows.sort(key=lambda t: t[3]-t[2])
for sname, n, a, b, cc, dd in rows:
    print(f"{sname:45s} n={n} {a:6.1f} {b:6.1f} {cc:6.1f} {dd:6.1f}  dsnow {b-a:+6.1f}")
print("== wall/game")
for k in ["s0","s1","s2","sf0","sf1","sf2","h0"]:
    p = ev / names[k] / "results.jsonl"
    if not p.exists(): continue
    rs = [json.loads(l) for l in open(p)]; rs = [r for r in rs if r.get("duration_game")]
    rat = sorted(r["wall_s"]/r["duration_game"] for r in rs)
    print(names[k], "attempts", len(rs), "median wall/game %.1f" % rat[len(rat)//2], "wall h %.1f" % (sum(r["wall_s"] for r in rs)/3600))
# dump per-route csv
import csv
out = Path.home()/"master/analysis/winter_v45"; out.mkdir(exist_ok=True)
with open(out/"per_route.csv","w",newline="") as fh:
    wr = csv.writer(fh); ks=[k for k in names if k in d]; wr.writerow(["route","scenario"]+[names[k] for k in ks])
    for r in routes: wr.writerow([r, scen[r]]+[d[k].get(r,{"ds":0}).get("ds",0) for k in ks])
print("csv", out/"per_route.csv")
PY
