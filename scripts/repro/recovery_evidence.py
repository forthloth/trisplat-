"""Post-hoc RGB correspondence audit. Never imported by the reconstruction jobs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
SIDE = 224
WEIGHTS = Raft_Large_Weights.C_T_SKHT_V2
XY = np.indices((SIDE, SIDE), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()


def load_images(meta, folder):
    indices = meta["context_indices"] + meta["target_indices"]
    if len(set(indices)) != 15 or len(meta["context_indices"]) != 12 or len(meta["target_indices"]) != 3:
        raise ValueError("Expected 12 inputs and 3 disjoint test views")
    gt = folder / "model/mesh_render/DIRECT_triangle_mesh_post/gt"
    paths = [folder / "input" / name for name in meta["context_files"]]
    paths += [gt / f"{i:06d}.png" for i in meta["target_indices"]]
    images = []
    for path in paths:
        with Image.open(path) as image:
            if image.size != (SIDE, SIDE) or image.mode != "RGB":
                raise ValueError(f"Bad image {path}")
            images.append(np.asarray(image))
    return np.stack(images)


@torch.inference_mode()
def flow_pairs(net, images, slot, device, batch=6):
    inputs = torch.from_numpy(images[:12]).permute(0, 3, 1, 2).to(device)
    test = torch.from_numpy(images[12 + slot]).permute(2, 0, 1).to(device).expand_as(inputs)
    a, b = WEIGHTS.transforms()(torch.cat([test, inputs]), torch.cat([inputs, test]))
    flows = torch.cat([net(x, y)[-1].cpu() for x, y in zip(a.split(batch), b.split(batch), strict=True)])
    if not flows.isfinite().all():
        raise ValueError("Non-finite RAFT flow")
    return np.split(flows.permute(0, 2, 3, 1).contiguous().numpy(), 2)


def cycle_checks(images, test, fwd, back):
    uv = XY + fwd
    valid = ((uv >= 0) & (uv <= SIDE - 1)).all(-1)
    for i, coords in enumerate(uv):
        rgb = cv2.remap(images[i], coords, None, cv2.INTER_LINEAR)
        reverse = cv2.remap(back[i], coords, None, cv2.INTER_LINEAR)
        valid[i] &= np.linalg.norm(fwd[i] + reverse, axis=-1) <= 1
        valid[i] &= cv2.absdiff(test, rgb).mean(axis=-1) <= 20
    return uv, valid


def pixel_k(matrices):
    # Pixel centers, matching the Gaussian renderer and torchvision image coordinates.
    return np.array([[SIDE, 0, -.5], [0, SIDE, -.5], [0, 0, 1]]) @ np.asarray(matrices)


def triangulate(meta, slot, uv, valid):
    """Fit inverse target-camera z separately for every source and test ray."""
    relative = np.linalg.inv(meta["context_c2w_normalized"]) @ meta["target_c2w_normalized"][slot]
    relative[:, :3, 3] *= meta["pose_norm_scale"]
    proj = pixel_k(meta["context_intrinsics_normalized_cropped"]) @ relative[:, :3, :]
    k = pixel_k(meta["target_intrinsics_normalized_cropped"][slot])
    rays = np.concatenate((XY, np.ones_like(XY[..., :1])), axis=-1) @ np.linalg.inv(k).T
    depths = np.zeros_like(valid, dtype=np.float32)
    for i, p in enumerate(proj):
        # Source projection is homogeneous in a + b / z. Reject pure rotation.
        a = rays @ p[:, :3].T
        b = p[:, 3]
        shift = uv[i] * a[..., 2:] - a[..., :2]
        axis = b[:2] - b[2] * uv[i]
        inv_z = (shift * axis).sum(-1) / np.maximum((axis * axis).sum(-1), 1e-12)
        q = a + inv_z[..., None] * b
        err = np.linalg.norm(q[..., :2] / np.maximum(q[..., 2:], 1e-8) - uv[i], axis=-1)
        parallax = np.linalg.norm(shift, axis=-1) / np.maximum(a[..., 2], 1e-8)
        accept = (valid[i] & (inv_z > 0) & (a[..., 2] > 0) & (q[..., 2] > 0)
                  & (parallax >= 1.5) & (err <= 1))
        np.divide(1, inv_z, out=depths[i], where=accept)
    return depths


def consensus(depths):
    """Largest cluster with max/min <= 1.2. Ties prefer the nearer surface."""
    lo = np.full(depths.shape[1:], np.inf, dtype=depths.dtype)
    count = np.zeros_like(lo, dtype=int)
    for z in depths:
        n = ((depths >= z) & (depths <= 1.2 * z) & (depths > 0)).sum(0)
        better = (n > count) | ((n == count) & (z > 0) & (z < lo))
        count[better], lo[better] = n[better], z[better]
    match = (depths >= lo) & (depths <= 1.2 * lo)
    mean = np.where(match, depths, 0).sum(0) / np.maximum(match.sum(0), 1)
    return match, mean.astype("f4")


def encode(matches, uv):
    """Save 12 view bits and two matched original pixels for interactive inspection."""
    bits = np.zeros(matches.shape[1:], dtype="u2")
    points = np.full((*bits.shape, 2, 3), 255, dtype="u1")
    for i, ok in enumerate(matches):
        bits |= ok.astype("u2") << i
        for j in (1, 0):
            take = ok & (points[..., j, 0] == 255)
            if j:
                take &= points[..., 0, 0] != 255
            points[..., j, 0][take] = i
            points[..., j, 1:][take] = np.rint(uv[i][take])
    return bits, points


def audit(scene, model, device):
    source = OUT / "stress" / f"{scene}-dense"
    meta = json.loads((source / "input/metadata.json").read_text())
    images = load_images(meta, source)
    dest = OUT / "recovery" / scene
    dest.mkdir(parents=True, exist_ok=True)
    for slot, frame in enumerate(meta["target_indices"]):
        fwd, back = flow_pairs(model, images, slot, device)
        uv, valid = cycle_checks(images[:12], images[12 + slot], fwd, back)
        match, z = consensus(triangulate(meta, slot, uv, valid))
        bits, points = encode(match, uv)
        # Negative control: use the same flow/RGB checks with mismatched source cameras.
        wrong = dict(meta)
        for field in ("context_intrinsics_normalized_cropped", "context_c2w_normalized"):
            wrong[field] = np.roll(meta[field], 6, axis=0)
        fake, _ = consensus(triangulate(wrong, slot, uv, valid))
        count = match.sum(0).astype("u1")
        np.savez_compressed(dest / f"evidence-{frame}.npz", count=count, depth=z, bits=bits,
                            points=points, wrong=fake.sum(0).astype("u1"),
                            frames=meta["context_indices"], target=frame, weights=WEIGHTS.name)
        print(scene, frame, ">=2 views", round((count >= 2).mean(), 4),
              "mismatched", round((fake.sum(0) >= 2).mean(), 4), flush=True)


if __name__ == "__main__":
    paired = json.loads((ROOT / "assets/repro_cases.json").read_text())["paired"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", choices=paired, default=paired)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(5)
    net = raft_large(weights=WEIGHTS, progress=False).eval().to(args.device)
    for scene in args.scene:
        audit(scene, net, args.device)
