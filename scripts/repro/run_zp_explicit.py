#!/usr/bin/env python3
"""Export posed 3DGS predictions on the same input pixels used by TriSplat."""

import argparse
from functools import partial
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import hydra
import numpy as np
import torch
from dacite import from_dict
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
ZP = OUT / "ZPressor-main"
SIDE = 224
WEIGHTS = {
    "mvsplat": ("mvsplat-re10k-zpressor-pp-256x256.ckpt",
                "2f3249090c7d7be483a1125d3bbf04c59b6e5028047145c1c67f41318d4f6191"),
    "mvsplat_v1": ("mvsplat-re10k-zpressor-n200-256x256.ckpt",
                   "7cc6fc791a889f860751f44c35b14774a45001951da1e0954137c8bdbfcfdd27"),
    "pixelsplat": ("pixelsplat-re10k-zpressor-pp-256x256.ckpt",
                   "20c0d8bec791782b78e743d7e9242b0b40867bbd18a4edbf53d17f05b2983bc8"),
}


def attention_batches(forward, x, z):
    # Each query ray has its own support samples, so batching rays is exact.
    # At ten anchors, constructing all projected keys/values at once takes 37 GB.
    return torch.cat([forward(q, z=kv) for q, kv in zip(x.split(256), z.split(256))])


def load_encoder(model, token_limit, pixel_budget):
    # Each official backbone is a separate package named src. Run one per process.
    pixel = model == "pixelsplat"
    code = ZP / ("pixelsplat" if pixel else "mvsplat")
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != ROOT]
    sys.path[:0] = [str(code), str(ZP)]
    from src.global_cfg import set_cfg
    from src.model.encoder import EncoderCfg, get_encoder

    exp = "re10k_12_4_view" if pixel else "re10k"
    opts = [f"+experiment={exp}", "mode=test", "model.encoder.use_cluster=true"]
    if model != "mvsplat_v1":
        layers = "num_zpressor_pp_layers" if pixel else "num_layers"
        budget = pixel_budget if pixel else (6 if model == "mvsplat_cap6" else 10)
        opts.extend([
            "model.encoder.compressor_type=zpressor_pp", "model.encoder.zpressor_pp_adaptive=true",
            "model.encoder.zpressor_pp_gamma=4.0", "model.encoder.zpressor_pp_n_min=4",
            f"model.encoder.zpressor_pp_n_max={budget}", f"model.encoder.{layers}=8",
        ])
    with hydra.initialize_config_dir(config_dir=str(code / "config"), version_base=None):
        cfg = hydra.compose(config_name="main", overrides=opts)
    set_cfg(cfg)
    encoder_cfg = from_dict(EncoderCfg, OmegaConf.to_container(cfg.model.encoder, resolve=True))
    name, expected = WEIGHTS[model.removesuffix("_cap6")]
    path = ROOT / "checkpoints" / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected checkpoint: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("encoder."): v for k, v in ckpt["state_dict"].items() if k.startswith("encoder.")}
    if pixel:
        # The release wraps DINO once more than the public inference source.
        state = {k.replace("backbone.backbone.", "backbone.", 1): v for k, v in state.items()}
        # Both DINO submodels are already included in the published checkpoint.
        hub = torch.hub.load

        def local_dino(repo, name):
            if repo != "facebookresearch/dino:main":
                raise ValueError(repo)
            return hub(str(OUT / "dino-main"), name, source="local", pretrained=False)

        with patch.object(torch.hub, "load", local_dino):
            encoder, _ = get_encoder(encoder_cfg)
        encoder.zipmatch.max_spatial_tokens = token_limit or None
        for attention, _ in encoder.epipolar_transformer.transformer.layers:
            attention.forward = partial(attention_batches, attention.forward)
    else:
        encoder, _ = get_encoder(encoder_cfg)
    encoder.load_state_dict(state, strict=True)
    return encoder.eval(), int(ckpt["global_step"])


def is_current(key, args, predicted):
    dest = OUT / "zpressor" / key / (args.model + ("_pred" if predicted else ""))
    record = dest / "info.json"
    pack = dest / "gaussians.pt"
    if not record.is_file() or not pack.is_file():
        return False
    info = json.loads(record.read_text())
    if args.model == "pixelsplat" and (
        info["max_spatial_tokens"] != (args.pixel_tokens or None) or info["budget"] != args.pixel_budget
    ):
        return False
    folder = OUT / "stress" / key
    manifest = folder / "input/metadata.json"
    meta = json.loads(manifest.read_text())
    if any(meta[field] != info[field] for field in ("context_indices", "target_indices")):
        return False
    sources = [manifest, *(folder / "input" / name for name in meta["context_files"])]
    if predicted:
        sources.append(folder / "model/predicted_c2w.npy")
    return max(src.stat().st_mtime_ns for src in sources) <= pack.stat().st_mtime_ns <= record.stat().st_mtime_ns


def prepare(folder, predicted):
    meta = json.loads((folder / "input/metadata.json").read_text())
    images = []
    for path in meta["context_files"]:
        with Image.open(folder / "input" / path) as im:
            if im.size != (SIDE, SIDE):
                raise ValueError("Unexpected crop")
            images.append(np.asarray(im.convert("RGB")))
    rgb = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    # Both official dataloaders use the native RE10K translation unit for V > 2.
    # Use one common factor for inputs and targets, including predicted cameras.
    scale = meta["pose_norm_scale"]
    batch = {}
    for subset in ("context", "target"):
        ids = meta[subset + "_indices"]
        poses = torch.tensor(meta[subset + "_c2w_normalized"], dtype=torch.float32)
        if predicted and subset == "context":
            poses = torch.from_numpy(np.load(folder / "model/predicted_c2w.npy")).float()
            centers = poses[:, :3, 3]
            centers.div_(torch.cdist(centers.double(), centers.double()).max())
        poses[:, :3, 3] *= scale
        image = rgb if subset == "context" else torch.zeros(len(ids), 3, SIDE, SIDE)
        batch[subset] = {
            "image": image[None], "index": torch.tensor(ids)[None], "extrinsics": poses[None],
            "intrinsics": torch.tensor(meta[subset + "_intrinsics_normalized_cropped"])[None],
            "near": torch.full((1, len(ids)), 1.0), "far": torch.full((1, len(ids)), 100.0),
        }
    return batch, meta


@torch.inference_mode()
def run(encoder, step, key, model, predicted):
    batch, meta = prepare(OUT / "stress" / key, predicted)
    batch = encoder.get_data_shim()(batch)
    context, target = batch["context"], batch["target"]
    if context["image"].shape[-2:] != (SIDE, SIDE):
        raise ValueError("Patch shim changed input size")
    pixel = model == "pixelsplat"
    compressor = encoder.zipmatch if pixel else encoder.backbone.zipmatch
    anchors = []

    def record(module, inputs, output):
        anchors.extend(context["index"][0, output[1][0]].tolist())

    # The official test step uses stochastic depth for pixelSplat. Pair the RNG
    # stream across the two camera conditions, independently of processing order.
    torch.manual_seed(42)
    start = time.perf_counter()
    with compressor.register_forward_hook(record):
        gs = encoder(context, step, deterministic=False)
    elapsed = time.perf_counter() - start
    data = {field: getattr(gs, field)[0].contiguous()
            for field in ("means", "covariances", "harmonics", "opacities")}
    if not anchors or not all(torch.isfinite(t).all() for t in data.values()):
        raise ValueError("Missing anchors or non-finite 3DGS output")
    data.update(target_c2w=target["extrinsics"][0], target_k=target["intrinsics"][0],
                near=target["near"][0, 0].item(), far=target["far"][0, 0].item())
    stats = {
        "anchors": anchors, "seconds": elapsed, "resolution": SIDE,
        "budget": 6 if model == "mvsplat_v1" else compressor.n_max,
        "context_indices": meta["context_indices"], "target_indices": meta["target_indices"],
        "pose": "predicted" if predicted else "dataset", "unit_scale": meta["pose_norm_scale"],
        "gaussians": len(data["means"]), "step": step,
        "max_spatial_tokens": compressor.max_spatial_tokens if pixel else None,
    }
    dest = OUT / "zpressor" / key / (model + ("_pred" if predicted else ""))
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(data, dest / "gaussians.tmp")
    (dest / "gaussians.tmp").replace(dest / "gaussians.pt")
    (dest / "info.tmp").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    (dest / "info.tmp").replace(dest / "info.json")
    print(key, dest.name, anchors, len(data["means"]), f"{elapsed:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*WEIGHTS, "mvsplat_cap6"), default="mvsplat")
    parser.add_argument("--scene", nargs="+")
    parser.add_argument("--variant", choices=("wide", "dense"), nargs="+", default=("wide", "dense"))
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--pixel-tokens", type=int, default=3136, help="0 for full-resolution compression")
    parser.add_argument("--pixel-budget", type=int, default=6, choices=range(4, 11),
                        help="Set to 10 for the upstream pixelSplat adaptive cap")
    parser.add_argument("--force", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--predicted", action="store_true")
    group.add_argument("--both", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    encoder, step = load_encoder(args.model, args.pixel_tokens, args.pixel_budget)
    scenes = json.loads((ROOT / "assets/repro_cases.json").read_text())["paired"]
    for scene in args.scene or scenes:
        if scene not in scenes:
            parser.error(f"Not a paired scene: {scene}")
        for variant in args.variant:
            key = f"{scene}-{variant}"
            for predicted in ((False, True) if args.both else (args.predicted,)):
                if not args.force and is_current(key, args, predicted):
                    continue
                run(encoder, step, key, args.model, predicted)


if __name__ == "__main__":
    main()
