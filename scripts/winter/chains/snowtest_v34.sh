#!/usr/bin/env bash
# Closed-loop test of snow v3.4 from the dev worktree on the six showcase routes.
cd ~/master/lead_snowdev
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=$PWD/src PATH=/home/jensmj/micromamba/envs/lead/bin:$PWD/scripts/cli:$PATH LEAD_RUNTIME_TYPE_CHECKING=false
COMMON=(--checkpoint checkpoints/visiononly_resnet34_v1.5.1/seed0 --routes-dir src/lead/routes/benchmark_routes/bench2drive
        --routes-list scripts/winter/showcase_routes.txt --bench2drive --snow medium --snow-dump-every 20 --winter-video)
python scripts/winter/run_parallel.py "${COMMON[@]}" --slots 0:3,3:3 --base-port 2000 --base-tm-port 8000 --run-name v34_snow_medium > ~/master/chains/v34_snow_medium.tail 2>&1 &
python scripts/winter/run_parallel.py "${COMMON[@]}" --tire-friction 0.3 --slots 1:2,2:2 --base-port 2400 --base-tm-port 8400 --run-name v34_snow_friction > ~/master/chains/v34_snow_friction.tail 2>&1 &
wait
echo "SNOWTEST_DONE $(date -Is)" >> ~/master/chains/snowtest_v34.log
