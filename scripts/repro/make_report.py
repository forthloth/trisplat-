#!/usr/bin/env python3
"""Create a visual comparison sheet and an orbit turntable from one reproduced scene."""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))
from render_mesh_open3d import build_ray_scene, render_mesh_raycast  # noqa: E402


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def make_comparison(input_dir: Path, metrics_path: Path, out_path: Path) -> None:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    frames = metrics["frames"]
    render_dir = Path(frames[0]["mesh_render_path"]).parent
    metadata = json.loads((input_dir / "metadata.json").read_text(encoding="utf-8"))
    context_indices = metadata["context_indices"]

    fig = plt.figure(figsize=(15, 11.2), facecolor="#14161a")
    gs = fig.add_gridspec(4, 6, height_ratios=[1.0, 1.75, 1.75, 1.75], hspace=0.28, wspace=0.08)

    def style_axis(ax, title: str | None = None, color: str = "#e8e8e8") -> None:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if title:
            ax.set_title(title, color=color, fontsize=10.5 if "\n" in title else 11, pad=6, linespacing=1.35)

    for slot, frame_index in enumerate(context_indices):
        ax = fig.add_subplot(gs[0, slot])
        ax.imshow(load_rgb(input_dir / "images" / f"{slot:03d}.png"))
        style_axis(ax, f"Input ctx {slot}  |  frame {frame_index}", "#b8c0cc")

    for j, row in enumerate(frames):
        frame_index = int(row["frame_index"])
        gt = load_rgb(render_dir / "gt" / f"{frame_index:06d}.png")
        pred = load_rgb(render_dir / f"{frame_index:06d}.png")
        cols = slice(2 * j, 2 * j + 2)

        ax_gt = fig.add_subplot(gs[1, cols])
        ax_gt.imshow(gt)
        style_axis(ax_gt, f"GT target  |  frame {frame_index}")

        ax_pred = fig.add_subplot(gs[2, cols])
        ax_pred.imshow(pred)
        style_axis(
            ax_pred,
            f"TriSplat mesh render  |  frame {frame_index}\n"
            f"PSNR {row['psnr']:.2f}  |  SSIM {row['ssim']:.4f}  |  LPIPS {row['lpips']:.4f}",
            "#8fd3ff",
        )

        diff = np.abs(gt.astype(np.float32) - pred.astype(np.float32)).mean(axis=-1) / 255.0
        ax_err = fig.add_subplot(gs[3, cols])
        ax_err.imshow(np.clip(diff * 4.0, 0, 1), cmap="inferno", vmin=0, vmax=1)
        style_axis(ax_err, f"4x mean |RGB error|  |  coverage {row['coverage']:.3f}", "#ffcf8a")

    fig.suptitle(
        f"TriSplat single-scene reproduction  |  scene {metrics['scene']}  |  official RE10K checkpoint  |  "
        f"mean PSNR {metrics['psnr_mean']:.2f}  SSIM {metrics['ssim_mean']:.4f}  LPIPS {metrics['lpips_mean']:.4f}",
        color="white",
        fontsize=13,
        y=0.975,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.93, bottom=0.015)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def look_at(camera_position: np.ndarray, target: np.ndarray, up_world: np.ndarray) -> np.ndarray:
    """OpenCV-convention c2w: +Z points forward, +Y points down, +X points right."""
    z_axis = target - camera_position
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(up_world, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = x_axis
    c2w[:3, 1] = y_axis
    c2w[:3, 2] = z_axis
    c2w[:3, 3] = camera_position
    return c2w


def make_turntable(mesh_path: Path, out_dir: Path, *, n_frames: int = 12, size: int = 320) -> None:
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_triangle_normals():
        mesh.compute_triangle_normals()
    vertices = np.asarray(mesh.vertices)
    center = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    fov_deg = 55.0
    half_extent = 0.5 * float(np.linalg.norm(extent))
    radius = half_extent / math.tan(math.radians(fov_deg * 0.5)) * 0.92
    elevation_deg = 12.0
    up_world = np.array([0.0, -1.0, 0.0])

    fx = 0.5 * size / math.tan(math.radians(fov_deg * 0.5))
    k = np.array([[fx, 0.0, size * 0.5], [0.0, fx, size * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    ray_scene, triangles, vertex_colors, triangle_normals, vertex_normals = build_ray_scene(mesh)
    frames: list[Image.Image] = []
    for i in range(n_frames):
        azimuth = 2.0 * math.pi * i / n_frames
        elevation = math.radians(elevation_deg)
        direction = np.array([
            math.cos(elevation) * math.sin(azimuth),
            -math.sin(elevation),
            math.cos(elevation) * math.cos(azimuth),
        ])
        camera_position = center + radius * direction
        c2w = look_at(camera_position, center, up_world)
        w2c = np.linalg.inv(c2w)
        image, _ = render_mesh_raycast(
            ray_scene,
            triangles,
            vertex_colors,
            triangle_normals,
            vertex_normals,
            k,
            w2c,
            size,
            size,
            shading="none",
            hit_mode="nearest",
            supersample=2,
        )
        frames.append(Image.fromarray(image))

    out_dir.mkdir(parents=True, exist_ok=True)
    # Contact sheet, 4 x 3.
    cols = 4
    rows = int(math.ceil(n_frames / cols))
    gap = 6
    sheet = Image.new("RGB", (cols * size + (cols + 1) * gap, rows * size + (rows + 1) * gap), (18, 20, 24))
    for i, frame in enumerate(frames):
        r, c = divmod(i, cols)
        sheet.paste(frame, (gap + c * (size + gap), gap + r * (size + gap)))
    sheet.save(out_dir / "turntable_sheet.png")

    # Animated GIF with simple palette quantization.
    gif_frames = [frame.resize((256, 256), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE) for frame in frames]
    gif_frames[0].save(
        out_dir / "turntable.gif",
        save_all=True,
        append_images=gif_frames[1:],
        duration=140,
        loop=0,
        optimize=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    make_comparison(args.input_dir, args.metrics, args.out_dir / "comparison.png")
    make_turntable(args.mesh, args.out_dir)
    print(f"Wrote {args.out_dir / 'comparison.png'}")
    print(f"Wrote {args.out_dir / 'turntable_sheet.png'} and turntable.gif")


if __name__ == "__main__":
    main()
