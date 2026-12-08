#!/usr/bin/env python3
"""Render single front-camera tiles for the report figures on the snow renderer.

For every recorded scene, all renderer configurations are run on the same frame
sequence (so particle state and world-anchored cover evolve as in closed loop),
and the frames listed in --frames are saved as lossless PNG tiles:
    <out>/<scene>/f<frame>_<config>.png
Configurations:
    clear                 the recorded image without snow
    v1_medium             snow_overlay.py (v1), intensity 0.6, colour heuristic (no mask)
    v21_medium            snow_v21.py, preset medium
    v32_medium            snow_v32.py, preset medium (development timeline only)
    v34_medium            snow_v34.py, preset medium
    v41_medium, v43_medium  snow_v41.py and snow_v43.py, preset medium (development timeline only)
    v45_<preset>          snow_v45.py, presets light, medium, heavy, fall_medium, cover_medium
Older versions use their default tyre-track strength, as in the runs made with them.
v4.5 is rendered with tracks=0, as in all reported v4.5 runs (LEAD_SNOW_TRACKS=0).
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
import time
from pathlib import Path

import cv2
import numpy as np

FRONT_CAMERA = {"pos": (0.25, 0.0, 2.25), "rot": (0.0, 0.0, 0.0), "fov": 60}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"snowfig_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_renderers(src: Path, h: int, w: int, seed: int) -> dict:
    """Return {config_name: callable(rgb, sem, pose_array, depth) -> bgr}."""
    renderers = {}
    v1 = load_module("v1", src / "snow_overlay.py")
    overlay = v1.SnowOverlay(height=h, width=w, intensity=0.6, seed=seed)
    renderers["v1_medium"] = lambda rgb, sem, pose, depth: overlay(rgb, road_mask=None)

    def wrap(mod, preset, extra):
        geometry = mod.CameraGeometry(w, h, FRONT_CAMERA["fov"], FRONT_CAMERA["pos"], FRONT_CAMERA["rot"])
        fall, cover = mod.PRESETS[preset]
        renderer = mod.SnowRenderer(h, w, fall, cover, world_seed=seed, particle_seed=seed, geometry=geometry, **extra)
        takes_depth = "depth" in inspect.signature(renderer.__call__).parameters

        def call(rgb, sem, pose, depth):
            pose_i = mod.EgoPose(*map(float, pose))
            if takes_depth and depth is not None:
                return renderer(rgb, sem, pose_i, depth)
            return renderer(rgb, sem, pose_i)
        return call

    for tag, fname, presets, extra in (
            ("v21", "snow_v21.py", ["medium"], {}),
            ("v32", "snow_v32.py", ["medium"], {}),
            ("v34", "snow_v34.py", ["medium"], {}),
            ("v41", "snow_v41.py", ["medium"], {}),
            ("v43", "snow_v43.py", ["medium"], {}),
            ("v45", "snow_v45.py", ["light", "medium", "heavy", "fall_medium", "cover_medium"], {"tracks": 0.0})):
        mod = load_module(tag, src / fname)
        for preset in presets:
            renderers[f"{tag}_{preset}"] = wrap(mod, preset, extra)
    return renderers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--src", type=Path, required=True, help="Directory holding the snow_*.py versions")
    parser.add_argument("--frames", type=int, nargs="+", default=[60, 120, 180])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    scenes = sorted(args.scenes.glob("*.npz"))
    if args.only:
        scenes = [s for s in scenes if s.stem in args.only]
    last = max(args.frames)
    for scene in scenes:
        data = np.load(scene)
        rgb, sem, pose = data["rgb"], data["sem"], data["pose"]
        depth = data["depth"].astype(np.float32) if "depth" in data.files else None
        n, h, w = sem.shape
        out_dir = args.out / scene.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        renderers = make_renderers(args.src, h, w, args.seed)
        t0 = time.perf_counter()
        for i in range(min(n, last + 1)):
            d_i = depth[i] if depth is not None else None
            save = i in args.frames
            if save:
                cv2.imwrite(str(out_dir / f"f{i:03d}_clear.png"), rgb[i])
            for name, render in renderers.items():
                out = render(rgb[i], sem[i], pose[i], d_i)
                if save:
                    cv2.imwrite(str(out_dir / f"f{i:03d}_{name}.png"), out)
        print(f"{scene.stem}: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
