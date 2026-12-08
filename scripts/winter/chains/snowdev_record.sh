#!/usr/bin/env bash
set -u
export PATH=/home/jensmj/micromamba/envs/lead/bin:$PATH
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json /home/jensmj/master/lead/3rd_party/CARLA/standard_0916/CarlaUE4.sh -world-port=2600 -carla-streaming-port=2601 -graphicsadapter=3 -nosound -RenderOffScreen -quality-level=Epic > ~/master/chains/carla_snowdev.log 2>&1 &
sleep 60
cd ~/master/lead_snowdev
PYTHONPATH=/home/jensmj/master/lead/3rd_party/CARLA/standard_0916/PythonAPI/carla python scripts/winter/record_scenes.py --port 2600 --tm-port 8600 --out outputs/snow_scenes \
  --scenes Town10HD:ClearNight Town10HD:ClearNoon Town10HD:WetCloudySunset Town05:ClearNight Town05:CloudyNoon Town07:ClearSunset Town07:WetCloudyNight Town03:SoftRainNight 2>&1 | grep -v "^WARNING"
pkill -9 -f "world-port=2600"
echo RECORD_DONE
