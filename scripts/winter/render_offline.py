#!/usr/bin/env python3
"""Render recorded scenes with one or more snow-renderer versions, offline.

Inputs are the .npz recordings from record_scenes.py. Every version is loaded
from its own file, so old and new renderers can be compared on identical input:
    python scripts/winter/render_offline.py --scenes outputs/snow_scenes \
        --version v2.1=src/lead/winter/snow_v21.py --version v3=src/lead/winter/snow.py \
        --presets medium heavy --out outputs/snow_dev/run01
Outputs per scene:
    grid_<scene>.jpg    rows = time points; columns = raw, then version x preset
    video_<scene>.mp4   raw | version x preset, side by side, 20 fps
    timing.txt          mean render time per frame and version
Every rendered tile passes the agent's JPEG round-trip (quality 90).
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
    spec = importlib.util.spec_from_file_location(f"snow_{name.replace('.', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def jpeg_roundtrip(img: np.ndarray, quality: int = 90) -> np.ndarray:
    _, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_video(path: Path, frames: list[np.ndarray], fps: float = 20.0) -> None:
    """H.264 (yuv420p) via ffmpeg when available, so the files play in browsers; mp4v otherwise."""
    import shutil
    import subprocess

    h, w = frames[0].shape[:2]
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
               "-preset", "medium", "-movflags", "+faststart", str(path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
        proc.stdin.close()
        if proc.wait() == 0:
            return
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True, help="Directory with .npz recordings")
    parser.add_argument("--only", nargs="*", default=None, help="Scene names to include (default: all)")
    parser.add_argument("--version", action="append", required=True,
                        help="name=path/to/snow.py, optionally name=path:preset1,preset2 to override --presets")
    parser.add_argument("--presets", nargs="+", default=["medium"])
    parser.add_argument("--grid-rows", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=200)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    versions = []
    for spec in args.version:
        name, rest = spec.split("=", 1)
        path, _, presets = rest.partition(":")
        versions.append((name, load_module(name, Path(path)), presets.split(",") if presets else args.presets))

    timing: dict[str, list[float]] = {name: [] for name, _, _ in versions}
    scenes = sorted(args.scenes.glob("*.npz"))
    if args.only:
        scenes = [s for s in scenes if s.stem in args.only]
    for scene in scenes:
        data = np.load(scene)
        rgb, sem, pose = data["rgb"][: args.max_frames], data["sem"][: args.max_frames], data["pose"][: args.max_frames]
        depth = data["depth"][: args.max_frames].astype(np.float32) if "depth" in data.files else None
        n, h, w = sem.shape
        columns = [("raw", [jpeg_roundtrip(f) for f in rgb])]
        for name, mod, presets in versions:
            geometry = mod.CameraGeometry(w, h, FRONT_CAMERA["fov"], FRONT_CAMERA["pos"], FRONT_CAMERA["rot"])
            for preset in presets:
                fall, cover = mod.PRESETS[preset]
                renderer = mod.SnowRenderer(h, w, fall, cover, world_seed=args.seed, particle_seed=args.seed,
                                            geometry=geometry)
                frames = []
                for i in range(n):
                    t0 = time.perf_counter()
                    pose_i = mod.EgoPose(*map(float, pose[i]))
                    if depth is not None and "depth" in inspect.signature(renderer.__call__).parameters:
                        out = renderer(rgb[i], sem[i], pose_i, depth[i])
                    else:
                        out = renderer(rgb[i], sem[i], pose_i)
                    timing[name].append(time.perf_counter() - t0)
                    frames.append(jpeg_roundtrip(out))
                columns.append((f"{name} {preset}", frames))

        picks = np.linspace(n * 0.15, n - 1, args.grid_rows).astype(int)
        rows = [np.hstack([label(frames[i], f"{title}  t={i / 20:.1f}s") for title, frames in columns]) for i in picks]
        cv2.imwrite(str(args.out / f"grid_{scene.stem}.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not args.no_video:
            write_video(args.out / f"video_{scene.stem}.mp4",
                        [np.hstack([label(frames[i], title) for title, frames in columns]) for i in range(n)])
        print(f"{scene.stem}: {n} frames", flush=True)

    with open(args.out / "timing.txt", "w") as fh:
        for name, ts in timing.items():
            line = f"{name}: {1000 * np.mean(ts):.1f} ms/frame (median {1000 * np.median(ts):.1f}, n={len(ts)})"
            fh.write(line + "\n")
            print(line, flush=True)


if __name__ == "__main__":
    main()
