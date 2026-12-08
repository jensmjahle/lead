exec > ~/master/snowdev_tmp/968.txt 2>&1
export LEAD_RUNTIME_TYPE_CHECKING=false
cd ~/master/analysis
/home/jensmj/micromamba/envs/lead/bin/python - <<'PY'
import sys, json, re, glob, numpy as np
from pathlib import Path
sys.path.insert(0, ".")
import analyze_winter as aw
ev = Path.home()/"master/lead/outputs/eval"
names={}
for s in (0,1,2): names.update({f"c{s}":f"b2d_seed{s}",f"f{s}":f"b2d_seed{s}_friction",f"s{s}":f"b2d_seed{s}_snow_v45",f"sf{s}":f"b2d_seed{s}_snow_friction_v45"})
names["h0"]="b2d_seed0_snow_heavy_v45"
d={k:aw.load_run(ev/v) for k,v in names.items()}
bad=set()
for k in ["s0","s1","s2","sf0","sf1","sf2","h0"]:
    r=ev/names[k]; dur={}
    for l in open(r/"results.jsonl"):
        x=json.loads(l)
        if x.get("duration_game"): dur[x["route"]]=x["duration_game"]
    for f in glob.glob(str(r/"*.log")):
        m=re.findall(r"(\d+) camera frames used a stale or missing mask", open(f,errors="ignore").read())
        rt=Path(f).stem
        if m and rt in dur and int(m[-1])/(dur[rt]*20)>0.5: bad.add(rt)
routes=sorted(set(d["c0"]),key=lambda r:(len(r),r))
keep=[i for i,r in enumerate(routes) if r not in bad]
print("dropped",len(bad),sorted(bad,key=int),"kept",len(keep))
v=lambda k: np.array([d[k][r]["ds"] for r in routes])[keep]
mean=lambda p: np.mean([v(f"{p}{s}") for s in (0,1,2)],axis=0)
c,sn,f,sf=mean("c"),mean("s"),mean("f"),mean("sf")
print("cells clear %.2f snow %.2f friction %.2f snow+friction %.2f heavy %.2f"%(c.mean(),sn.mean(),f.mean(),sf.mean(),v("h0").mean()))
for lab,e in [("snow (clear)",sn-c),("snow (friction)",sf-f),("snow main",((sn-c)+(sf-f))/2),("friction main",((f-c)+(sf-sn))/2),("interaction",(sf-f)-(sn-c)),("heavy - clear s0",v("h0")-v("c0"))]:
    m,lo,hi=aw.boot_ci(e); print(f"{lab:20s} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
PY

