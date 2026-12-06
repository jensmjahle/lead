#!/usr/bin/env bash
# Evaluation queue started 2026-10-19. Runs sequentially, each run uses all 12 slots.
# Do not edit ~/master/lead while this runs: agents import code from it at every route start.
set -u
ENV=/home/jensmj/micromamba/envs/lead
cd ~/master/lead
export PATH="$ENV/bin:$PWD/scripts/cli:$PATH"
export LEAD_RUNTIME_TYPE_CHECKING=false
LOG=~/master/chains/winter_1019.log
echo "chain start $(date -Is) commit $(git rev-parse --short HEAD)" >> "$LOG"
B2D=(--routes-dir src/lead/routes/benchmark_routes/bench2drive --bench2drive --slots 0:4,3:4,1:2,2:2)
run() {  # run <name> <seed> [extra args...]
  local name=$1 seed=$2; shift 2
  echo "$(date -Is) START $name $*" >> "$LOG"
  python scripts/winter/run_parallel.py --checkpoint checkpoints/visiononly_resnet34_v1.5.1/seed$seed \
    "${B2D[@]}" --run-name "$name" "$@" 2>&1 | tail -n 400 > ~/master/chains/$name.tail
  echo "$(date -Is) END $name exit=${PIPESTATUS[0]} $(tail -1 ~/master/chains/$name.tail)" >> "$LOG"
  pkill -9 -f CarlaUE4-Linux-Shipping; sleep 10
}
run b2d_seed0_friction       0 --tire-friction 0.3
run b2d_seed0_snow           0 --snow medium
run b2d_seed0_snow_friction  0 --snow medium --tire-friction 0.3
run b2d_seed1                1
run b2d_seed2                2
run b2d_seed1_friction       1 --tire-friction 0.3
run b2d_seed2_friction       2 --tire-friction 0.3
echo "chain done $(date -Is)" >> "$LOG"
