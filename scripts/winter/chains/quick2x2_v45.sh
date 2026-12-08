#!/usr/bin/env bash
# Quick 2x2 test (clear / friction 0.3 / snow v4.5 medium / snow + friction) on 12 short routes, hard cap 55 min.
cd ~/master/lead_snowdev
export PYTHONPATH=$PWD/src PATH=/home/jensmj/micromamba/envs/lead/bin:$PWD/scripts/cli:$PATH LEAD_RUNTIME_TYPE_CHECKING=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID LEAD_SNOW_TRACKS=0
C=(--checkpoint checkpoints/visiononly_resnet34_v1.5.1/seed0 --routes-dir src/lead/routes/benchmark_routes/bench2drive
   --routes-list scripts/winter/quick2x2_routes.txt --bench2drive)
echo "START $(date -Is)" > ~/master/chains/quick2x2_v45.log
timeout 55m python scripts/winter/run_parallel.py "${C[@]}" --snow medium --winter-video --slots 0:4 --base-port 2000 --base-tm-port 8000 --run-name q_snow_v45 > ~/master/chains/q_snow_v45.tail 2>&1 &
timeout 55m python scripts/winter/run_parallel.py "${C[@]}" --snow medium --tire-friction 0.3 --winter-video --slots 3:4 --base-port 2400 --base-tm-port 8400 --run-name q_snow_friction_v45 > ~/master/chains/q_snow_friction_v45.tail 2>&1 &
timeout 55m python scripts/winter/run_parallel.py "${C[@]}" --slots 1:2 --base-port 2800 --base-tm-port 8800 --run-name q_clear > ~/master/chains/q_clear.tail 2>&1 &
timeout 55m python scripts/winter/run_parallel.py "${C[@]}" --tire-friction 0.3 --slots 2:2 --base-port 3200 --base-tm-port 9200 --run-name q_friction > ~/master/chains/q_friction.tail 2>&1 &
wait
pkill -9 -f "scripts/winter/run_parallel.py"; pkill -9 -f CarlaUE4; pkill -9 -f "python -m lead"; pkill -9 -f leaderboard_evaluator
echo "DONE $(date -Is)" >> ~/master/chains/quick2x2_v45.log
