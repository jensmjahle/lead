#!/usr/bin/env python3
"""Compose report figures from tiles written by render_report_tiles.py.

Usage:
    python compose_snow_figures.py --tiles tiles --out figures \
        --day Town10HD_ClearNoon:120 --night Town10HD_ClearNight:120
Writes snow_versions_timeline, snow_versions_comparison, snow_v45_severity and snow_v45_components
as PDF (vector frame, embedded 384x384 tiles) and PNG (300 dpi).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})

FIGURES = {
    "snow_versions_comparison": [("clear", "Clear"), ("v1_medium", "v1"), ("v21_medium", "v2.1"),
                                 ("v34_medium", "v3.4"), ("v45_medium", "v4.5")],
    "snow_v45_severity": [("clear", "Clear"), ("v45_light", "Light"), ("v45_medium", "Medium"),
                          ("v45_heavy", "Heavy")],
    "snow_v45_components": [("clear", "Clear"), ("v45_fall_medium", "Snowfall"),
                            ("v45_cover_medium", "Ground cover"), ("v45_medium", "Both")],
}


def compose(name: str, columns: list, rows: list, tiles: Path, out: Path) -> None:
    n_r, n_c = len(rows), len(columns)
    tile_in = 1.25 if n_c >= 5 else 1.5
    fig, axes = plt.subplots(n_r, n_c, figsize=(tile_in * n_c + 0.3, tile_in * n_r + 0.25), squeeze=False)
    for r, (row_label, scene, frame) in enumerate(rows):
        for c, (config, col_label) in enumerate(columns):
            ax = axes[r][c]
            ax.imshow(Image.open(tiles / scene / f"f{frame:03d}_{config}.png").convert("RGB"), interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(col_label, pad=3)
            if c == 0:
                ax.set_ylabel(row_label, labelpad=3)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.93, bottom=0.005, wspace=0.03, hspace=0.03)
    fig.savefig(out / f"{name}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


TIMELINE = [
    ("clear", "Clear", "", "Recorded CARLA image, no snow."),
    ("v1_medium", "v1", "14 Oct",
     "Screen-space overlay. Cover chosen by a colour heuristic and fixed in the image, so it leaks onto "
     "sky and buildings and does not move with the road."),
    ("v21_medium", "v2.1", "14 Oct",
     "Semantic mask and world-anchored cover; 2D flake streaks. Fixed snow brightness and grey haze "
     "lift night scenes towards dusk. Used in the first full runs."),
    ("v32_medium", "v3.2", "19 Oct",
     "Linear-light compositing: snow = irradiance × albedo, Koschmieder haze with estimated airlight, "
     "3D particles. Nights stay dark; about 90 ms per frame."),
    ("v34_medium", "v3.4", "21 Oct",
     "Visibility calibrated to intensity classes, curved tyre tracks, faster. Physically plausible "
     "but too weak: no measurable effect on driving."),
    ("v41_medium", "v4.1", "22 Oct",
     "Depth camera input: surface normals put snow on all upward-facing surfaces, true distances for "
     "extinction; stronger cover and snowfall."),
    ("v43_medium", "v4.3", "22 Oct",
     "Intermediate v4 tuning. Review found road markings glowing through the snow at night and a "
     "band of flakes at the horizon while driving."),
    ("v45_medium", "v4.5", "23 Oct",
     "Markings excluded from the irradiance estimate, horizon flake band removed (v4.4), edge fill at "
     "depth discontinuities. Tyre tracks off. Frozen for all final runs."),
]


def compose_timeline(name: str, rows: list, tiles: Path, out: Path) -> None:
    """Rows = renderer versions, columns = day tile, night tile, description."""
    import textwrap

    tile_in, text_in = 1.0, 3.1
    n = len(TIMELINE)
    fig = plt.figure(figsize=(2 * tile_in + text_in + 0.1, n * tile_in + 0.25))
    gs = fig.add_gridspec(n, 3, width_ratios=[tile_in, tile_in, text_in], wspace=0.03, hspace=0.04,
                          left=0.0, right=1.0, top=1 - 0.25 / (n * tile_in + 0.25), bottom=0.0)
    for r, (config, version, _date, text) in enumerate(TIMELINE):
        for c, (col_label, scene, frame) in enumerate(rows):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(Image.open(tiles / scene / f"f{frame:03d}_{config}.png").convert("RGB"), interpolation="none")
            ax.set_axis_off()
            if r == 0:
                ax.set_title(col_label, pad=3)
        ax = fig.add_subplot(gs[r, 2])
        ax.set_axis_off()
        ax.text(0.03, 0.97, version, transform=ax.transAxes, va="top", ha="left", fontweight="bold")
        ax.text(0.03, 0.80, textwrap.fill(text, 52), transform=ax.transAxes, va="top", ha="left",
                fontsize=7.5, linespacing=1.25)
    fig.savefig(out / f"{name}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--day", required=True, help="scene:frame")
    parser.add_argument("--night", required=True, help="scene:frame")
    parser.add_argument("--only", nargs="*", default=None, help="Figure names to build (default: all)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, spec in (("Day", args.day), ("Night", args.night)):
        scene, frame = spec.split(":")
        rows.append((label, scene, int(frame)))
    if not args.only or "snow_versions_timeline" in args.only:
        compose_timeline("snow_versions_timeline", rows, args.tiles, args.out)
        print("wrote snow_versions_timeline")
    for name, columns in FIGURES.items():
        if args.only and name not in args.only:
            continue
        compose(name, columns, rows, args.tiles, args.out)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
