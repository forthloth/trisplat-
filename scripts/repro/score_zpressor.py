#!/usr/bin/env python3
"""Render explicit Gaussians and score all ZPressor variants against the exact TriSplat targets."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.repro import run_stress as stress

MODELS = ("mvsplat", "mvsplat_v1", "pixelsplat", "lvsm")


def load_rgb(path):
    with Image.open(path) as image:
        if image.size != (stress.SIDE, stress.SIDE) or image.mode != "RGB":
            raise ValueError(f"Unexpected image format {path}")
        return np.asarray(image)


def evaluate(scene, variant, model, force):
    case = f"{scene}-{variant}"
    folder = stress.BASE / "zpressor" / case / model
    meta = stress.read(stress.DEST / case / "input/metadata.json")
    target = meta["target_indices"]
    info = stress.read(folder / "info.json")
    files = [f"{i:06d}.png" for i in target]
    reference = stress.DEST / case / "model/mesh_render" / stress.MESH / "gt"
    if (info["target_indices"] != target or info["context_indices"] != meta["context_indices"]
            or not set(info["anchors"]).issubset(meta["context_indices"])
            or set(meta["context_indices"]).intersection(target)):
        raise ValueError(f"Inconsistent source or target indices in {folder}")
    explicit = not model.startswith("lvsm")
    metrics_path = folder / "metrics.json"
    sources = [folder / "info.json", *(reference / f for f in files), *(folder / f for f in files)]
    if explicit:
        sources.extend([folder / "gaussians.pt", Path(__file__).with_name("render_zp_cpu.py"),
                        Path(__file__).with_name("render_zp_cpu.cpp")])
    if not force and metrics_path.is_file() and all(
        p.is_file() and p.stat().st_mtime_ns <= metrics_path.stat().st_mtime_ns for p in sources
    ):
        return stress.read(metrics_path)
    if explicit:
        from scripts.repro.render_zp_cpu import render

        pack = torch.load(folder / "gaussians.pt", map_location="cpu", weights_only=True)
        images = render(pack, side=stress.SIDE)
        if images.shape != (len(target), stress.SIDE, stress.SIDE, 3) or images.dtype != np.uint8:
            raise ValueError(f"Invalid render in {folder}")
        for file, pixels in zip(files, images):
            Image.fromarray(pixels).save(folder / file)
    gt = [load_rgb(reference / f) for f in files]
    pred = [load_rgb(folder / f) for f in files]
    scores = stress.renderer.compute_image_metrics(gt, pred, torch.device("cpu"))
    record = {
        "scene": scene, "model": model, "context_indices": meta["context_indices"], "target_indices": target,
        "frames": [{"frame_index": frame, **{k: values[i] for k, values in scores.items()}}
                   for i, frame in enumerate(target)],
        **{k + "_mean": float(np.mean(values)) for k, values in scores.items()},
    }
    stress.save(metrics_path, record)
    return record


def main():
    paired = stress.read(ROOT / "assets/repro_cases.json")["paired"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--scene", nargs="+", choices=paired, default=paired)
    parser.add_argument("--poses", choices=("pred", "dataset", "both"), default="both")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--locked", action="store_true", help="Also score dense LVSM with six-view anchors")
    parser.add_argument("--cap6", action="store_true", help="Also score dense MVSplat++ capped at six anchors")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for model in args.models:
        for mode in ("dataset", "pred") if args.poses == "both" else (args.poses,):
            name = model + ("_pred" if mode == "pred" else "")
            for scene in args.scene:
                values = [evaluate(scene, variant, name, args.force) for variant in ("wide", "dense")]
                print(name, scene, *(f"{v['psnr_mean']:.3f}" for v in values), flush=True)
    if args.locked:
        for scene in args.scene:
            row = evaluate(scene, "dense", "lvsm_locked", args.force)
            print("lvsm_locked", scene, f"{row['psnr_mean']:.3f}", flush=True)
    if args.cap6:
        for scene in args.scene:
            for name in ("mvsplat_cap6", "mvsplat_cap6_pred"):
                row = evaluate(scene, "dense", name, args.force)
                print(name, scene, f"{row['psnr_mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
