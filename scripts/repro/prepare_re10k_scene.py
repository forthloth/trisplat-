#!/usr/bin/env python3
"""Prepare the minimal inputs for TriSplat pose-free mesh reproduction.

Only one scene is read from one packed RE10K test chunk. The script writes:
  - images/000.png ... cropped 224x224 context views for infer_custom_mesh
  - intrinsics.json ... normalized intrinsics adjusted for the center crop
  - metadata.json ... normalized GT poses/intrinsics used later for mesh rendering
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

REPO_ROOT = Path(__file__).resolve().parents[2]


def tensor_chunk(path: Path) -> list[dict]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def decode_image(raw: torch.Tensor) -> Image.Image:
    if isinstance(raw, torch.Tensor):
        raw = raw.detach().cpu().numpy().tobytes()
    return Image.open(io.BytesIO(raw)).convert("RGB")


def resize_center_crop(image: Image.Image, target_h: int, target_w: int) -> Image.Image:
    in_w, in_h = image.size
    scale = max(target_h / in_h, target_w / in_w)
    scaled_w = round(in_w * scale)
    scaled_h = round(in_h * scale)
    image = image.resize((scaled_w, scaled_h), Image.BILINEAR)
    left = (scaled_w - target_w) // 2
    top = (scaled_h - target_h) // 2
    return image.crop((left, top, left + target_w, top + target_h))


def convert_poses(poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert packed camera rows to c2w and normalized 3x3 K (dataset convention)."""
    b = poses.shape[0]
    intrinsics = torch.eye(3, dtype=torch.float32).repeat(b, 1, 1)
    fx, fy, cx, cy = poses[:, :4].T
    intrinsics[:, 0, 0] = fx
    intrinsics[:, 1, 1] = fy
    intrinsics[:, 0, 2] = cx
    intrinsics[:, 1, 2] = cy
    w2c = torch.eye(4, dtype=torch.float32).repeat(b, 1, 1)
    w2c[:, :3] = poses[:, 6:].reshape(b, 3, 4)
    return torch.inverse(w2c), intrinsics


def normalize_poses(
    c2w: torch.Tensor,
    context_indices: list[int],
    method: str = "max_pairwise_d",
) -> tuple[torch.Tensor, float]:
    """Match src/dataset/dataset_re10k.py + render_mesh_open3d.py."""
    c2w = c2w.clone()
    context = c2w[context_indices]
    if method != "max_pairwise_d":
        raise ValueError(f"Unsupported pose_norm_method: {method}")
    scale = torch.tensor(0.0)
    for i in range(context.shape[0]):
        for j in range(i + 1, context.shape[0]):
            scale = torch.maximum(scale, (context[i, :3, 3] - context[j, :3, 3]).norm())
    scale_value = float(scale.item())
    c2w[:, :3, 3] /= scale_value
    pivotal_inv = torch.inverse(c2w[context_indices[:1]])[0]
    c2w = torch.matmul(pivotal_inv.unsqueeze(0), c2w)
    return c2w, scale_value


def adjust_intrinsics_for_crop(
    k_norm: np.ndarray,
    orig_h: int,
    orig_w: int,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    k_adj = k_norm.copy()
    scale_factor = max(target_h / orig_h, target_w / orig_w)
    h_scaled = round(orig_h * scale_factor)
    w_scaled = round(orig_w * scale_factor)
    k_adj[0, 0] *= w_scaled / target_w
    k_adj[1, 1] *= h_scaled / target_h
    return k_adj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--eval-index", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-shape", type=int, nargs=2, default=(224, 224), metavar=("H", "W"))
    args = parser.parse_args()

    chunk = tensor_chunk(args.chunk)
    examples = [example for example in chunk if example["key"] == args.scene]
    if len(examples) != 1:
        raise ValueError(f"Expected exactly one example for scene {args.scene}, found {len(examples)}")
    example = examples[0]

    eval_index = json.loads(Path(args.eval_index).read_text(encoding="utf-8"))
    entry = eval_index[args.scene]
    context_indices = [int(i) for i in entry["context"]]
    target_indices = [int(i) for i in entry["target"]]
    target_h, target_w = args.target_shape

    c2w, k_all = convert_poses(example["cameras"])
    c2w_norm, scale = normalize_poses(c2w, context_indices)

    out_dir = Path(args.out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for stale in image_dir.glob("*.png"):
        stale.unlink()

    context_k = []
    target_k = []
    for slot, frame_index in enumerate(context_indices):
        image = decode_image(example["images"][frame_index])
        orig_w, orig_h = image.size
        cropped = resize_center_crop(image, target_h, target_w)
        cropped.save(image_dir / f"{slot:03d}.png")
        k_adj = adjust_intrinsics_for_crop(
            k_all[frame_index].numpy(), orig_h, orig_w, target_h, target_w
        )
        context_k.append(k_adj)

    for frame_index in target_indices:
        orig_w, orig_h = decode_image(example["images"][frame_index]).size
        k_adj = adjust_intrinsics_for_crop(
            k_all[frame_index].numpy(), orig_h, orig_w, target_h, target_w
        )
        target_k.append(k_adj)

    (out_dir / "intrinsics.json").write_text(
        json.dumps([k.tolist() for k in context_k], indent=2), encoding="utf-8"
    )
    metadata = {
        "scene": args.scene,
        "chunk": str(Path(args.chunk).resolve()),
        "eval_index": str(Path(args.eval_index).resolve()),
        "context_indices": context_indices,
        "target_indices": target_indices,
        "pose_norm_method": "max_pairwise_d",
        "pose_norm_scale": scale,
        "relative_pose": True,
        "target_shape": [target_h, target_w],
        "context_c2w_normalized": [c2w_norm[i].tolist() for i in context_indices],
        "target_c2w_normalized": [c2w_norm[i].tolist() for i in target_indices],
        "context_intrinsics_normalized_cropped": [k.tolist() for k in context_k],
        "target_intrinsics_normalized_cropped": [k.tolist() for k in target_k],
        "context_files": [f"images/{slot:03d}.png" for slot in range(len(context_indices))],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Prepared scene {args.scene}: {len(context_indices)} context views, "
          f"{len(target_indices)} target views, pose scale={scale:.6f}")
    print(f"Wrote inputs to {out_dir}")


if __name__ == "__main__":
    main()
