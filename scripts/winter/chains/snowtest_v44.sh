#!/usr/bin/env bash
# Closed-loop test of snow v4.4 with CARLA depth cameras, six showcase routes, medium snow, tracks off.
cd ~/master/lead_snowdev
export PYTHONPATH=$PWD/src PATH=/home/jensmj/micromamba/envs/lead/bin:$PWD/scripts/cli:$PATH LEAD_RUNTIME_TYPE_CHECKING=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID LEAD_SNOW_TRACKS=0
python scripts/winter/run_parallel.py --checkpoint checkpoints/visiononly_resnet34_v1.5.1/seed0 \
  --routes-dir src/lead/routes/benchmark_routes/bench2drive --routes-list scripts/winter/showcase_routes.txt --bench2drive \
  --snow medium --snow-dump-every 20 --winter-video --slots 0:1,3:1 --base-port 3000 --base-tm-port 9000 \
  --run-name v44_snow_medium > ~/master/chains/v44_snow_medium.tail 2>&1
echo "SNOWTEST_DONE $(date -Is)" >> ~/master/chains/snowtest_v44.log
