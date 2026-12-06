#!/usr/bin/env bash
# Final snow runs with renderer v3.4 (commit fd5e8803), started 2026-10-21.
# Do not edit ~/master/lead while this runs.
set -u
ENV=/home/jensmj/micromamba/envs/lead
cd ~/master/lead
export PATH="$ENV/bin:$PWD/scripts/cli:$PATH" LEAD_RUNTIME_TYPE_CHECKING=false CUDA_DEVICE_ORDER=PCI_BUS_ID
LOG=~/master/chains/snow_v34_1021.log
echo "chain start $(date -Is) commit $(git rev-parse --short HEAD) snow $(python -c 'import lead.winter.snow as s; print(s.VERSION)')" >> "$LOG"
B2D=(--routes-dir src/lead/routes/benchmark_routes/bench2drive --bench2drive --slots 0:4,3:4,1:2,2:2)
run() {  # run <name> <seed> [extra args...]
  local name=$1 seed=$2; shift 2
  echo "$(date -Is) START $name $*" >> "$LOG"
  python scripts/winter/run_parallel.py --checkpoint checkpoints/visiononly_resnet34_v1.5.1/seed$seed \
    "${B2D[@]}" --run-name "$name" "$@" 2>&1 | tail -n 400 > ~/master/chains/$name.tail
  echo "$(date -Is) END $name exit=${PIPESTATUS[0]} $(tail -1 ~/master/chains/$name.tail)" >> "$LOG"
  pkill -9 -f CarlaUE4-Linux-Shipping; sleep 10
}
for s in 0 1 2; do
  run b2d_seed${s}_snow_v34           $s --snow medium
  run b2d_seed${s}_snow_friction_v34  $s --snow medium --tire-friction 0.3
done
run b2d_seed0_snow_heavy_v34 0 --snow heavy
echo "chain done $(date -Is)" >> "$LOG"
