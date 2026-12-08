#!/usr/bin/env python3
"""Record short CARLA drives for offline snow-renderer development.

Each scene is an autopilot drive of LEAD's ego vehicle (Lincoln MKZ 2020) with
an RGB and a semantic camera matching LEAD's front camera (384x384, 60 deg FOV,
2.25 m). Frames are stored without any snow, so every renderer version can be
applied offline to exactly the same input:
    <out>/<town>_<weather>.npz  with arrays
        rgb    (N, H, W, 3) uint8, BGR
        sem    (N, H, W)    uint8, CARLA semantic tag
        depth  (N, H, W)    float16, planar depth along the camera axis in metres
        pose   (N, 3)       float32, x, y, yaw_deg (world frame)
        speed  (N,)         float32, m/s

Run against a dedicated CARLA server, for example:
    python scripts/winter/record_scenes.py --port 2600 --scenes Town10HD:ClearNight Town05:ClearNoon
"""

from __future__ import annotations

import argparse
import queue
from pathlib import Path

import carla
import numpy as np

FRONT_CAMERA = {"pos": (0.25, 0.0, 2.25), "rot": (0.0, 0.0, 0.0), "fov": 60, "size": 384}


def record_scene(client: carla.Client, town: str, weather: str, frames: int, warmup: int,
                 tm_port: int, seed: int, n_traffic: int) -> dict[str, np.ndarray]:
    world = client.get_world()
    if world.get_map().name.split("/")[-1] != town:
        world = client.load_world(town)
    world.set_weather(getattr(carla.WeatherParameters, weather))
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager(tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)

    size = FRONT_CAMERA["size"]
    actors: list[carla.Actor] = []
    rgb_q: queue.Queue = queue.Queue()
    sem_q: queue.Queue = queue.Queue()
    dep_q: queue.Queue = queue.Queue()
    out = {"rgb": [], "sem": [], "depth": [], "pose": [], "speed": []}
    try:
        bp_lib = world.get_blueprint_library()
        spawns = world.get_map().get_spawn_points()
        rng = np.random.default_rng(seed)
        order = list(rng.permutation(len(spawns)))

        ego_bp = bp_lib.find("vehicle.lincoln.mkz_2020")
        ego_bp.set_attribute("role_name", "hero")
        ego = None
        for idx in order:
            ego = world.try_spawn_actor(ego_bp, spawns[int(idx)])
            if ego is not None:
                break
        if ego is None:
            raise RuntimeError("could not spawn ego")
        actors.append(ego)

        # Background traffic so that vehicles appear in the frames.
        car_bps = [bp for bp in bp_lib.filter("vehicle.*") if int(bp.get_attribute("number_of_wheels")) == 4]
        for idx in order[1:]:
            if len(actors) > n_traffic:
                break
            bp = car_bps[int(rng.integers(len(car_bps)))]
            veh = world.try_spawn_actor(bp, spawns[int(idx)])
            if veh is not None:
                veh.set_autopilot(True, tm_port)
                actors.append(veh)

        tf = carla.Transform(carla.Location(*FRONT_CAMERA["pos"]),
                             carla.Rotation(roll=FRONT_CAMERA["rot"][0], pitch=FRONT_CAMERA["rot"][1],
                                            yaw=FRONT_CAMERA["rot"][2]))
        for kind, q in (("sensor.camera.rgb", rgb_q), ("sensor.camera.semantic_segmentation", sem_q),
                        ("sensor.camera.depth", dep_q)):
            bp = bp_lib.find(kind)
            bp.set_attribute("image_size_x", str(size))
            bp.set_attribute("image_size_y", str(size))
            bp.set_attribute("fov", str(FRONT_CAMERA["fov"]))
            cam = world.spawn_actor(bp, tf, attach_to=ego)
            cam.listen(q.put)
            actors.append(cam)

        ego.set_autopilot(True, tm_port)
        tm.ignore_lights_percentage(ego, 100.0)

        for step in range(warmup + frames):
            frame = world.tick()
            rgb = rgb_q.get(timeout=30.0)
            sem = sem_q.get(timeout=30.0)
            dep = dep_q.get(timeout=30.0)
            while rgb.frame < frame:
                rgb = rgb_q.get(timeout=30.0)
            while sem.frame < frame:
                sem = sem_q.get(timeout=30.0)
            while dep.frame < frame:
                dep = dep_q.get(timeout=30.0)
            if step < warmup:
                continue
            out["rgb"].append(np.frombuffer(rgb.raw_data, np.uint8).reshape(size, size, 4)[:, :, :3].copy())
            out["sem"].append(np.frombuffer(sem.raw_data, np.uint8).reshape(size, size, 4)[:, :, 2].copy())
            bgra = np.frombuffer(dep.raw_data, np.uint8).reshape(size, size, 4).astype(np.float32)
            # CARLA depth encoding: (R + G * 256 + B * 256^2) / (256^3 - 1) * 1000 m.
            metres = (bgra[:, :, 2] + bgra[:, :, 1] * 256.0 + bgra[:, :, 0] * 65536.0) / 16777215.0 * 1000.0
            out["depth"].append(metres.astype(np.float16))
            t = ego.get_transform()
            v = ego.get_velocity()
            out["pose"].append((t.location.x, t.location.y, t.rotation.yaw))
            out["speed"].append(float(np.hypot(v.x, v.y)))
    finally:
        client.apply_batch([carla.command.DestroyActor(a.id) for a in actors])
        world.tick()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)

    return {
        "rgb": np.stack(out["rgb"]),
        "sem": np.stack(out["sem"]),
        "depth": np.stack(out["depth"]),
        "pose": np.asarray(out["pose"], dtype=np.float32),
        "speed": np.asarray(out["speed"], dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=2600)
    parser.add_argument("--tm-port", type=int, default=8600)
    parser.add_argument("--scenes", nargs="+", required=True, help="Entries of the form Town:WeatherPreset")
    parser.add_argument("--frames", type=int, default=200, help="Recorded frames at 20 Hz")
    parser.add_argument("--warmup", type=int, default=80, help="Frames before recording starts")
    parser.add_argument("--traffic", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/snow_scenes"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    client = carla.Client("localhost", args.port)
    client.set_timeout(240.0)
    for entry in args.scenes:
        town, weather = entry.split(":")
        path = args.out / f"{town}_{weather}.npz"
        if path.exists():
            print(f"skip {path}", flush=True)
            continue
        data = record_scene(client, town, weather, args.frames, args.warmup, args.tm_port, args.seed, args.traffic)
        np.savez_compressed(path, **data)
        print(f"wrote {path}: {len(data['rgb'])} frames, mean speed {data['speed'].mean():.1f} m/s", flush=True)


if __name__ == "__main__":
    main()
