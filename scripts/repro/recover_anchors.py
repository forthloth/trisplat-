#!/usr/bin/env python3
"""Re-encode the 12 RE10K inputs with two alternative six-anchor policies."""

import argparse
from itertools import combinations
import json
import time

import numpy as np
import torch

if __package__:
    from .run_zp_explicit import OUT, ROOT, SIDE, load_encoder, prepare
    from .run_zp_lvsm import lock_anchors
else:
    from run_zp_explicit import OUT, ROOT, SIDE, load_encoder, prepare
    from run_zp_lvsm import lock_anchors


COUNT = 6
SIZE = COUNT * SIDE * SIDE


def coverage_slots(poses):
    """Exact k-center on input camera centers and forward directions."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape != (12, 4, 4) or not np.isfinite(poses).all():
        raise ValueError("Expected 12 finite input poses")
    centers = poses[:, :3, 3]
    axes = poses[:, :3, 2]
    baseline = np.linalg.norm(centers[:, None] - centers, axis=-1).max()
    features = np.concatenate((centers / max(baseline, 1e-8),
                               axes / np.linalg.norm(axes, axis=-1, keepdims=True)), axis=1)
    distances = np.linalg.norm(features[:, None] - features, axis=-1)
    options = np.array(list(combinations(range(len(poses)), COUNT)))
    nearest = distances[options].min(axis=1)
    # Break ties by average distance, then lexicographic input order.
    best = np.lexsort((nearest.mean(axis=1), nearest.max(axis=1)))[0]
    return options[best].tolist()


def check_inputs(batch, meta, baseline):
    context, target = batch["context"], batch["target"]
    frames, targets = meta["context_indices"], meta["target_indices"]
    ref = json.loads((baseline / "info.json").read_text())
    if (len(frames) != 12 or len(targets) != 3 or len(set(frames + targets)) != 15
            or ref["pose"] != "dataset" or ref["context_indices"] != frames
            or ref["target_indices"] != targets or ref["gaussians"] != SIZE
            or ref["budget"] != COUNT or ref["unit_scale"] != meta["pose_norm_scale"]):
        raise ValueError(f"Different budget, cameras or split in {baseline}")
    expected = torch.tensor(meta["context_c2w_normalized"], dtype=torch.float32)
    expected[:, :3, 3] *= ref["unit_scale"]
    camera_k = torch.tensor(meta["context_intrinsics_normalized_cropped"], dtype=torch.float32)
    pack = torch.load(baseline / "gaussians.pt", map_location="cpu", weights_only=True)
    if (not torch.equal(context["extrinsics"][0], expected)
            or not torch.equal(context["intrinsics"][0], camera_k)
            or not torch.equal(target["extrinsics"][0], pack["target_c2w"])
            or not torch.equal(target["intrinsics"][0], pack["target_k"])
            or context["index"][0].tolist() != frames or target["index"][0].tolist() != targets
            or len(pack["means"]) != SIZE or tuple(context["image"].shape) != (1, 12, 3, SIDE, SIDE)):
        raise ValueError(f"Wrong image, pose, intrinsics or output count in {baseline}")


@torch.inference_mode()
def run(encoder, step, scene, policies):
    key = f"{scene}-dense"
    batch, meta = prepare(OUT / "stress" / key, predicted=False)
    batch = encoder.get_data_shim()(batch)
    check_inputs(batch, meta, OUT / "zpressor" / key / "mvsplat_cap6")
    frames = meta["context_indices"]
    context, target = batch["context"], batch["target"]
    for policy in policies:
        if policy == "wide":
            # Use exactly the six original frames, including their six-view decode order.
            ref = json.loads((OUT / "zpressor" / f"{scene}-wide/mvsplat/info.json").read_text())
            if (ref["pose"] != "dataset" or sorted(ref["anchors"]) != sorted(ref["context_indices"])
                    or len(ref["anchors"]) != COUNT or len(set(ref["anchors"])) != COUNT):
                raise ValueError(f"Unexpected six-view baseline for {scene}")
            slots = [frames.index(index) for index in ref["anchors"]]
        else:
            slots = coverage_slots(meta["context_c2w_normalized"])

        neighbors = []

        def verify(module, inputs, result):
            if result.anchor_idx.tolist() != [slots] or result.k_mat.shape != (1, 12, 12):
                raise ValueError(f"Anchor lock failed for {scene} {policy}")
            for row in result.nbr_idx[0].tolist():
                if not row or set(row).intersection(slots):
                    raise ValueError("Invalid support assignment")
                neighbors.append([frames[i] for i in row])

        compressor = encoder.backbone.zipmatch.compressor
        torch.manual_seed(42)
        start = time.perf_counter()
        with lock_anchors(slots), compressor.register_forward_hook(verify):
            gs = encoder(context, step, deterministic=False)
        seconds = time.perf_counter() - start
        data = {field: getattr(gs, field)[0].contiguous()
                for field in ("means", "covariances", "harmonics", "opacities")}
        if len(neighbors) != COUNT or any(len(x) != SIZE or not x.isfinite().all() for x in data.values()):
            raise ValueError(f"Unexpected Gaussian output for {scene} {policy}")
        data.update(target_c2w=target["extrinsics"][0], target_k=target["intrinsics"][0],
                    near=context["near"][0, 0].item(), far=context["far"][0, 0].item())
        stats = dict(anchors=[frames[i] for i in slots], seconds=seconds, resolution=SIDE,
                     budget=COUNT, context_indices=frames, target_indices=meta["target_indices"],
                     pose="dataset", unit_scale=meta["pose_norm_scale"], gaussians=SIZE,
                     step=step, max_spatial_tokens=None, policy=policy, neighbors=neighbors)
        dest = OUT / "recovery" / scene / policy
        dest.mkdir(parents=True, exist_ok=True)
        torch.save(data, dest / "gaussians.tmp")
        (dest / "gaussians.tmp").replace(dest / "gaussians.pt")
        (dest / "info.tmp").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
        (dest / "info.tmp").replace(dest / "info.json")
        print(scene, policy, stats["anchors"], SIZE, f"{seconds:.2f}s", flush=True)


def main():
    paired = json.loads((ROOT / "assets/repro_cases.json").read_text())["paired"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", choices=paired, default=paired)
    parser.add_argument("--policy", nargs="+", choices=("wide", "coverage"), default=("wide", "coverage"))
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    encoder, step = load_encoder("mvsplat_cap6", 0, COUNT)
    for scene in args.scene:
        run(encoder, step, scene, args.policy)


if __name__ == "__main__":
    main()
