"""Fit only Gaussian SH DC to six or twelve context images after recover_anchors.py."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.sparse import csc_matrix
import torch

if __package__:
    from .render_zp_cpu import _library, _screen_splats
else:
    from render_zp_cpu import _library, _screen_splats


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
SIDE = 224
ITERATIONS = 6
HUBER = 0.15
BOUND = 0.20
RIDGE = 0.02


@dataclass
class Observation:
    frame: int
    rgb: np.ndarray
    ids: np.ndarray
    colors: np.ndarray
    weights: csc_matrix

    def residual(self, delta):
        colors = self.colors + delta[self.ids]
        return self.rgb - self.weights @ np.maximum(colors, 0), colors


def contributions(rows, side):
    """Keep alpha * transmittance for each pixel and projected Gaussian."""
    capacity = side * side * 32
    pixels = np.empty((side, side, 4), dtype=np.float32)
    offsets = np.empty(len(rows) + 1, dtype=np.int32)
    while True:
        indices = np.empty(capacity, dtype=np.int32)
        values = np.empty(capacity, dtype=np.float32)
        pixels.fill(0)
        pixels[..., 3] = 1
        count = _library().blend_weights(len(rows), side, rows, pixels,
                                          capacity, offsets, indices, values)
        if count <= capacity:
            return csc_matrix((values[:count], indices[:count], offsets),
                              shape=(side * side, len(rows)))
        capacity = count


@torch.inference_mode()
def project(data, positions, intrinsics, frames, images, side):
    """Render each input once. Geometry stays constant throughout fitting."""
    scale = 1 / float(data["near"])
    means = data["means"] * scale
    covariance = data["covariances"] * scale**2
    covariance = covariance.triu() + covariance.triu(1).transpose(-1, -2)
    poses = positions.clone()
    poses[:, :3, 3] *= scale
    result = []
    for frame, rgb, pose, k in zip(frames, images, poses, intrinsics, strict=True):
        rows, ids = _screen_splats(means, covariance, data["harmonics"], data["opacities"],
                                  pose, k, side, return_ids=True, clamp=False)
        if not np.isfinite(rows).all() or rgb.shape != (side, side, 3):
            raise ValueError(f"Bad projection or input image for frame {frame}")
        weights = contributions(rows, side)
        result.append(Observation(frame, rgb.reshape(-1, 3).astype("f4") / 255,
                                  ids, rows[:, 6:].copy(), weights))
    return result


def fit_dc(count, observations):
    """Projected gradient steps for Huber residuals and an L2 penalty on RGB updates."""
    if not observations:
        raise ValueError("No views selected for fitting")
    delta = np.zeros((count, 3), dtype=np.float32)
    penalty = len(observations) * RIDGE
    # Each row of A sums to at most one. A.T @ 1 thus majorizes A.T @ A
    # diagonally for fixed channel clipping, damping weakly observed points.
    mass = np.full((count, 1), penalty, dtype=np.float32)
    for view in observations:
        mass[view.ids, 0] += np.asarray(view.weights.sum(axis=0)).ravel()
    history = []
    for iteration in range(ITERATIONS + 1):
        squared_error, size = 0., 0
        grad = -penalty * delta
        for view in observations:
            residual, raw = view.residual(delta)
            squared_error += np.square(residual).sum(dtype=np.float64)
            size += residual.size
            if iteration < ITERATIONS:
                update = view.weights.T @ np.clip(residual, -HUBER, HUBER)
                grad[view.ids] += update * (raw > 0)
        history.append(math.sqrt(squared_error / size))
        if iteration < ITERATIONS:
            np.clip(delta + grad / mass, -BOUND, BOUND, out=delta)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite color correction")
    return delta, history


def corrected(data, delta):
    harmonics = data["harmonics"].clone()
    harmonics[:, :, 0] += torch.from_numpy(delta) * math.sqrt(4 * math.pi)
    return {**data, "harmonics": harmonics}


def run(scene, source_policy):
    key = f"{scene}-dense"
    extended = {"coverage": "combined", "wide": "widecolor"}
    source = (OUT / "recovery" / scene / source_policy if source_policy in extended
              else OUT / "zpressor" / key / "mvsplat_cap6")
    if source_policy in extended and not (source / "info.json").is_file():
        raise FileNotFoundError(f"Run recover_anchors.py --scene {scene} --policy {source_policy} first")
    inputs = OUT / "stress" / key / "input"
    info = json.loads((source / "info.json").read_text())
    meta = json.loads((inputs / "metadata.json").read_text())
    frames, anchors = info["context_indices"], info["anchors"]
    if (len(frames) != 12 or len(set(frames)) != 12 or len(anchors) != 6 or len(set(anchors)) != 6
            or not set(anchors) <= set(frames) or info["budget"] != 6
            or info.get("policy", "cap6") != source_policy
            or set(frames) & set(info["target_indices"]) or info["pose"] != "dataset"
            or frames != meta["context_indices"] or info["target_indices"] != meta["target_indices"]
            or len(meta["context_files"]) != 12 or info["resolution"] != SIDE
            or info["unit_scale"] != meta["pose_norm_scale"]):
        raise ValueError(f"Invalid frame or camera provenance for {key}")
    data = torch.load(source / "gaussians.pt", map_location="cpu", weights_only=True)
    count = len(data["means"])
    if count != info["gaussians"] or count != SIDE * SIDE * 6:
        raise ValueError(f"Unexpected Gaussian count for {key}")
    poses = torch.tensor(meta["context_c2w_normalized"], dtype=torch.float32)
    poses[:, :3, 3] *= meta["pose_norm_scale"]
    k = torch.tensor(meta["context_intrinsics_normalized_cropped"], dtype=torch.float32)
    images = []
    for path in meta["context_files"]:
        with Image.open(inputs / path) as im:
            images.append(np.asarray(im.convert("RGB")))
    start = time.perf_counter()
    views = project(data, poses, k, frames, images, SIDE)
    projection_time = time.perf_counter() - start
    jobs = ([(extended[source_policy], frames)] if source_policy in extended
            else [("color", frames), ("anchorcolor", anchors)])
    for variant, selected in jobs:
        start = time.perf_counter()
        subset = [v for v in views if v.frame in selected]
        delta, history = fit_dc(count, subset)
        result = corrected(data, delta)
        elapsed = time.perf_counter() - start
        stats = {**info, "seconds": info["seconds"] + projection_time + elapsed,
                 "fit_indices": [v.frame for v in subset], "input_rmse": history,
                 "fit_seconds": elapsed, "shared_projection_seconds": projection_time,
                 "changed": int(np.count_nonzero(np.any(delta != 0, axis=1))),
                 "iterations": ITERATIONS, "huber": HUBER, "bound": BOUND, "ridge": RIDGE}
        dest = OUT / "recovery" / scene / variant
        dest.mkdir(exist_ok=True, parents=True)
        torch.save(result, dest / "gaussians.tmp")
        (dest / "gaussians.tmp").replace(dest / "gaussians.pt")
        (dest / "info.tmp").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
        (dest / "info.tmp").replace(dest / "info.json")
        print(scene, variant, stats["changed"], f"input RMSE {history[0]:.4f} to {history[-1]:.4f}",
              f"project {projection_time:.2f}s fit {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    paired = json.loads((ROOT / "assets/repro_cases.json").read_text())["paired"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", choices=paired, default=paired)
    policies = ("cap6", "coverage", "wide")
    parser.add_argument("--source", nargs="+", choices=policies, default=policies)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for scene in args.scene:
        for policy in args.source:
            run(scene, policy)
