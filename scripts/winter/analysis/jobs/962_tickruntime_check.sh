exec > ~/master/snowdev_tmp/962.txt 2>&1
cd ~/master/lead
L=3rd_party/leaderboard/bench2drive/leaderboard/leaderboard
echo "== scenario_manager 165-195"; sed -n 165,195p $L/scenarios/scenario_manager.py
echo "== evaluator 415-445"; sed -n 415,445p $L/leaderboard_evaluator.py
echo "== run_parallel 1-60, 90-115"; sed -n 1,60p scripts/winter/run_parallel.py; sed -n 90,115p scripts/winter/run_parallel.py
echo "== evaluate_policy 110-135"; sed -n 110,135p scripts/slurm/evaluate_policy.py
echo "== analyze_winter 25-60"; sed -n 25,60p ~/master/analysis/analyze_winter.py
echo "== summarize_results 1-30"; sed -n 1,30p scripts/winter/summarize_results.py
echo "== TickRuntime counts in final first-valid attempt per run"
cd outputs/eval
for r in b2d_seed{0,1,2} b2d_seed{0,1,2}_friction b2d_seed{0,1,2}_snow_v45 b2d_seed{0,1,2}_snow_friction_v45 b2d_seed0_snow_heavy_v45 b2d_seed{0,1,2}_snow_v34; do
python3 - $r <<'P'
import json,sys
rs=[json.loads(l) for l in open(sys.argv[1]+'/results.jsonl')]
first={}
for x in rs:
    ok = (not x['infra_failure']) or 'TickRuntime' in str(x['status'])
    if ok and x['route'] not in first: first[x['route']]=x
tr=[x for x in first.values() if 'TickRuntime' in str(x['status'])]
import statistics
print(f"{sys.argv[1]:32s} TickRuntime first-valid {len(tr):3d}  meanDS {statistics.mean([(x['scores'] or {}).get('score_composed',0) for x in tr]) if tr else 0:5.1f}  meanRC {statistics.mean([(x['scores'] or {}).get('score_route',0) for x in tr]) if tr else 0:5.1f}  game_s {sorted(round(x.get('duration_game') or 0) for x in tr)[:3]}")
P
done
echo "== stale mask counts in logs of TickRuntime routes, snow_friction s0"
r=b2d_seed0_snow_friction_v45
for f in $r/*.log; do t=$(grep -c "TickRuntime" $f); m=$(grep -o "[0-9]* camera frames used a stale or missing mask" $f | tail -1 | cut -d' ' -f1); echo "$(basename $f) tick=$t mask=${m:-0}"; done | sort -t= -k3 -n | tail -15

