#!/usr/bin/env bash
# Re-run of the v4.5 routes that hit the 3600 s wall-clock limit (42 route-runs, 30 unique routes),
# now with --route-timeout 7200 so Bench2Drive's own 200 s game-time cap decides. Started 2026-12-03.
# Same commit (9ce10a86), same args as snow_v45_1023.sh. The runner skips routes that already have a
# valid record, so only the timed-out routes are queued. Old partial route dirs are moved, not deleted.
set -u
ENV=/home/jensmj/micromamba/envs/lead
cd ~/master/lead
export PATH="$ENV/bin:$PWD/scripts/cli:$PATH" LEAD_RUNTIME_TYPE_CHECKING=false CUDA_DEVICE_ORDER=PCI_BUS_ID LEAD_SNOW_TRACKS=0
LOG=~/master/chains/rerun_7200_1203.log
echo "chain start $(date -Is) commit $(git rev-parse --short HEAD) snow $(python -c 'import lead.winter.snow as s; print(s.VERSION)') tracks=$LEAD_SNOW_TRACKS" >> "$LOG"
B2D=(--routes-dir src/lead/routes/benchmark_routes/bench2drive --bench2drive --route-timeout 7200)
archive() {  # move partial output of routes without a valid record
  local name=$1 d=outputs/eval/$1
  python - "$d" <<'P' | while read r; do mkdir -p "$d/_timeout3600"; mv "$d/$r" "$d/$r.log" "$d/_timeout3600/" 2>/dev/null; echo "archived $name/$r" >> "$LOG"; done
import json,sys
d=sys.argv[1]; recs=[json.loads(l) for l in open(d+'/results.jsonl')]
ok={x['route'] for x in recs if not x['infra_failure']}
for r in sorted({x['route'] for x in recs}-ok, key=int): print(r)
P
}
run() {  # run <name> <seed> <slots> <base_port> [extra...]
  local name=$1 seed=$2 slots=$3 port=$4; shift 4
  archive "$name"
  echo "$(date -Is) START $name slots=$slots port=$port $*" >> "$LOG"
  python scripts/winter/run_parallel.py --checkpoint checkpoints/visiononly_resnet34_v1.5.1/seed$seed \
    "${B2D[@]}" --slots "$slots" --base-port "$port" --base-tm-port $((port + 6000)) --run-name "$name" "$@" \
    2>&1 | tail -n 400 > ~/master/chains/${name}_rerun7200.tail
  echo "$(date -Is) END $name exit=${PIPESTATUS[0]} $(tail -1 ~/master/chains/${name}_rerun7200.tail)" >> "$LOG"
}
run b2d_seed0_snow_friction_v45 0 0:3     2000 --snow medium --tire-friction 0.3 &
sleep 60
run b2d_seed0_snow_heavy_v45    0 3:3     2040 --snow heavy &
sleep 60
run b2d_seed2_snow_friction_v45 2 1:2     2080 --snow medium --tire-friction 0.3 &
sleep 60
run b2d_seed1_snow_friction_v45 1 2:2     2120 --snow medium --tire-friction 0.3 &
sleep 60
run b2d_seed0_snow_v45          0 0:1,3:1 2160 --snow medium &
wait
echo "chain done $(date -Is)" >> "$LOG"
