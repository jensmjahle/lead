#!/usr/bin/env python3
"""Side-by-side H.264 video of all snow renderer versions on one recorded scene.

Layout: 4 x 2 grid of 384x384 tiles (clear, v1, v2.1, v3.2 / v3.4, v4.1, v4.3, v4.5),
all at the medium level, labelled, 20 fps. Uses make_renderers() from
render_report_tiles.py (same settings as the report figures: v4.5 with tracks=0).
    python render_versions_video.py --scene outputs/snow_scenes_depth/Town10HD_ClearNoon.npz \
        --src src/lead/winter --out videos/snow_versions_Town10HD_ClearNoon.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_report_tiles import make_renderers  # noqa: E402

LAYOUT = [("clear", "Clear"), ("v1_medium", "v1"), ("v21_medium", "v2.1"), ("v32_medium", "v3.2"),
          ("v34_medium", "v3.4"), ("v41_medium", "v4.1"), ("v43_medium", "v4.3"), ("v45_medium", "v4.5 (final)")]
COLS = 4


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(args.scene)
    rgb, sem, pose = data["rgb"], data["sem"], data["pose"]
    depth = data["depth"].astype(np.float32) if "depth" in data.files else None
    n, h, w = sem.shape
    renderers = make_renderers(args.src, h, w, args.seed)
    wanted = [k for k, _ in LAYOUT if k != "clear"]
    renderers = {k: renderers[k] for k in wanted}

    rows = (len(LAYOUT) + COLS - 1) // COLS
    size = f"{COLS * w}x{rows * h}"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size, "-r", "20",
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
           "-movflags", "+faststart", str(args.out)]
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        d_i = depth[i] if depth is not None else None
        tiles = {"clear": rgb[i]}
        for name, render in renderers.items():
            tiles[name] = render(rgb[i], sem[i], pose[i], d_i)
        labelled = [label(tiles[k], t) for k, t in LAYOUT]
        grid = np.vstack([np.hstack(labelled[r * COLS:(r + 1) * COLS]) for r in range(rows)])
        proc.stdin.write(np.ascontiguousarray(grid).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {args.out} ({n} frames)")


if __name__ == "__main__":
    main()
