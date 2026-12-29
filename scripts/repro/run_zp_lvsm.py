#!/usr/bin/env python3
"""Run the official LVSM + ZPressor++ wrapper on TriSplat's paired RE10K split."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
ZP = OUT / "ZPressor-main"
LVSM = ZP / "lvsm"
SIDE = 224
BACKBONE = "scene_decoder_only_256.pt"
COMPRESSOR = "lvsm-re10k-zpressor-pp-256x256.pt"
SHA256 = {
    BACKBONE: "9a47abed32661a327663ba31b59352b1d707ba0c142a6655aeeb3d7c8c4dc2ba",
    COMPRESSOR: "03774088260f94a634c9e9cf10f99008ed9eed0e1dd39c66d43006a95a595f86",
}


def load_weights(name):
    path = ROOT / "checkpoints" / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256[name]:
            raise ValueError(f"Incorrect checkpoint: {name}")
    return torch.load(path, weights_only=True, map_location="cpu")


def load_model():
    from easydict import EasyDict
    from model.LVSM_scene_decoder_only_zpressor_pp import Images2LatentSceneZPressorPP

    config = EasyDict(yaml.safe_load((LVSM / "configs/LVSM_scene_decoder_only_zpressor_pp.yaml").read_text()))
    config.inference.if_inference = True
    config.training.perceptual_loss_weight = 0.0
    config.model.zpressor_pp.pretrained_backbone = ""
    model = Images2LatentSceneZPressorPP(config)
    weights = load_weights(BACKBONE)["model"]
    state = {k.removeprefix("module."): v for k, v in weights.items()
             if not k.removeprefix("module.").startswith("loss_computer.")}
    checkpoint = load_weights(COMPRESSOR)
    state.update({f"zpressor_pp.{k}": v for k, v in checkpoint["compressor"].items()})
    model.load_state_dict(state, strict=True)
    return model.eval()


def make_batch(case, meta, predicted):
    from data.dataset_scene import Dataset

    frames = meta["context_indices"]
    targets = meta["target_indices"]
    if len(set(frames + targets)) != len(frames) + len(targets):
        raise ValueError("Repeated input or overlap with held-out views")
    images = []
    for file in meta["context_files"]:
        with Image.open(case / "input" / file) as photo:
            images.append(np.asarray(photo.convert("RGB")))
    rgb = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.
    if rgb.shape != (len(frames), 3, SIDE, SIDE):
        raise ValueError("Wrong RE10K image count or crop")
    k = torch.tensor(meta["context_intrinsics_normalized_cropped"] + meta["target_intrinsics_normalized_cropped"])
    intrinsics = k[:, [0, 1, 0, 1], [0, 1, 2, 2]] * SIDE
    if predicted:
        source = torch.from_numpy(np.load(case / "model/predicted_c2w.npy")).float()
        t = source[:, :3, 3]
        t /= torch.cdist(t.double(), t.double()).max()
    else:
        source = torch.tensor(meta["context_c2w_normalized"])
    cameras = torch.cat((source, torch.tensor(meta["target_c2w_normalized"])))
    # LVSM applies one similarity to the joint camera list before splitting.
    poses = Dataset.preprocess_poses(None, cameras, scene_scale_factor=1.35)
    if not poses.isfinite().all() or len(poses) != len(intrinsics):
        raise ValueError("Invalid cameras")
    return {"image": rgb[None], "fxfycxcy": intrinsics[None], "c2w": poses[None]}


@contextmanager
def lock_anchors(slots):
    from zpressor_pp import compressor

    original = compressor.select_anchors_and_neighbors

    def select(**kwargs):
        # Preserve the official support count and recompute Top-M excluding
        # the locked anchors, still using the full 12-view affinity kernel.
        _, neighbors, _ = original(**kwargs)
        kernel = kwargs["k_mat"].float()
        anchors = torch.tensor([slots], dtype=torch.long, device=kernel.device)
        affinity = kernel[:, slots]
        affinity[:, :, slots] = -1.
        weights, indices = affinity.topk(neighbors.shape[-1], dim=-1)
        return anchors, indices, weights.clamp(0, 1)

    with patch.object(compressor, "select_anchors_and_neighbors", select):
        yield


@torch.inference_mode()
def run(model, key, predicted, locked):
    case = OUT / "stress" / key
    meta = json.loads((case / "input/metadata.json").read_text())
    frames, targets = meta["context_indices"], meta["target_indices"]
    batch = make_batch(case, meta, predicted)
    cfg = model.config.training
    cfg.num_input_views, cfg.num_target_views, cfg.num_views = len(frames), len(targets), len(frames + targets)
    name = "lvsm_pred" if predicted else "lvsm"
    if locked:
        name = "lvsm_locked"
        ref = OUT / "zpressor" / f"{meta['scene']}-wide/lvsm/info.json"
        previous = json.loads(ref.read_text())
        if previous["poses"] != "re10k" or previous["target_indices"] != targets:
            raise ValueError(f"Different baseline: {ref}")
        slots = [frames.index(index) for index in previous["anchors"]]
    dest = OUT / "zpressor" / key / name
    dest.mkdir(parents=True, exist_ok=True)
    info_path = dest / "info.json"
    info_path.unlink(missing_ok=True)
    anchors = []

    def observe(module, args, result):
        anchors.extend(frames[i] for i in result.anchor_idx[0].tolist())

    hook = model.zpressor_pp.register_forward_hook(observe)
    try:
        start = time.perf_counter()
        if locked:
            with lock_anchors(slots):
                output = model(batch, has_target_image=False, fixed_n=len(slots)).render[0]
            if anchors != previous["anchors"]:
                raise ValueError("Anchor replacement failed")
        else:
            output = model(batch, has_target_image=False).render[0]
        elapsed = time.perf_counter() - start
    finally:
        hook.remove()
    if output.shape != (len(targets), 3, SIDE, SIDE) or not output.isfinite().all() or not anchors:
        raise ValueError(f"Invalid LVSM output: {key}")
    rgb = (output.permute(0, 2, 3, 1).clamp(0, 1) * 255).round().byte().numpy()
    for frame, pixels in zip(targets, rgb):
        Image.fromarray(pixels).save(dest / f"{frame:06d}.png")
    info = {
        "anchors": anchors, "budget": model.zpressor_pp_budget_cap, "resolution": SIDE,
        "seconds": elapsed, "context_indices": frames, "target_indices": targets,
        "poses": "trisplat_aligned" if predicted else "re10k",
        "locked": locked,
        "mode": model.zpressor_pp_mode, "checkpoint": COMPRESSOR, "backbone": BACKBONE,
    }
    info_path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(f"{key} {dest.name}  {len(anchors)} anchors {anchors}  {elapsed:.1f} s", flush=True)


def main():
    paired = json.loads((ROOT / "assets/repro_cases.json").read_text())["paired"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", choices=paired, default=paired)
    parser.add_argument("--variant", nargs="+", choices=["wide", "dense"])
    parser.add_argument("--threads", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predicted", action="store_true", help="Use scale-aligned TriSplat context poses")
    mode.add_argument("--both", action="store_true", help="Run RE10K poses followed by TriSplat poses")
    mode.add_argument("--lock-anchors", action="store_true", help="Reuse wide LVSM anchors on dense RE10K views")
    args = parser.parse_args()
    if args.lock_anchors and args.variant and "wide" in args.variant:
        parser.error("--lock-anchors requires dense inputs")
    variants = args.variant or (["dense"] if args.lock_anchors else ["wide", "dense"])
    sys.path[:0] = [str(LVSM), str(ZP), str(OUT / "lvsm_deps")]
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    model = load_model()
    for predicted in (False, True) if args.both else (args.predicted,):
        for scene in args.scene:
            for variant in variants:
                run(model, f"{scene}-{variant}", predicted, args.lock_anchors)


if __name__ == "__main__":
    main()
