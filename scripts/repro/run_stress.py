#!/usr/bin/env python3
"""RE10K stress tests. From the repository root, run .venv/bin/python scripts/repro/run_stress.py."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from functools import cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.eval import render_mesh_open3d as renderer
from scripts.repro import prepare_re10k_scene as prep

BASE = ROOT / "outputs"
DEST = BASE / "stress"
DATA = ROOT / "data/re10k/test"
CHECKPOINT = ROOT / "checkpoints/re10k_trisplat.ckpt"
EXPERIMENT = "trisplat_re10k_triangle_refiner_unet_10m_test"
MESH = "DIRECT_triangle_mesh_post"
SIDE = 224
VARIANTS = ("short", "wide", "dense", "extrapolate")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def plans(scene, count, spec):
    """Keep the holdout frames identical for all variants of a paired scene."""
    count = min(count, spec.get("frame_limits", {}).get(scene, count))
    end = count - 1
    if scene in spec["extrapolate"]:
        original = read(ROOT / "assets/evaluation_index_re10k_mesh_6ctx.json")[scene]
        context = original["context"]
        left, right = context[0], context[-1]
        anchor, limit = (left, 0) if left > end - right else (right, end)
        target = [round(anchor + (limit - anchor) * f) for f in (0.1, 0.5, 1)]
        return {"extrapolate": (context, target)}
    if count < 48:
        raise ValueError(f"{scene} has too few frames ({count})")
    half_width = min(36, end // 4)
    mid = end // 2
    short = np.rint(np.linspace(mid - half_width, mid + half_width, 6)).astype(int).tolist()
    wide = np.rint(np.linspace(0, end, 6)).astype(int).tolist()
    # Subdivide each gap, with one more frame in the longest remaining gap.
    dense = wide.copy()
    while len(dense) < 12:
        i = int(np.argmax(np.diff(dense)))
        dense.insert(i + 1, (dense[i] + dense[i + 1]) // 2)
    # Maximize separation from *all* inputs without inspecting image quality.
    known = sorted(set(short + dense))
    gaps = [(b - a, (a + b) // 2) for a, b in zip(known, known[1:])
            if short[0] <= a and b <= short[-1] and b > a + 1]
    gaps.sort(key=lambda gap: (-gap[0], abs(gap[1] - mid)))
    target = sorted(t for _, t in gaps[:3])
    if len(target) != 3:
        raise ValueError(f"{scene} has too few joint holdout frames")
    return {"short": (short, target), "wide": (wide, target), "dense": (dense, target)}


def prepare(folder, example, ctx, tgt, chunk):
    if len(set(ctx + tgt)) != len(ctx + tgt) or min(ctx + tgt) < 0 or max(ctx + tgt) >= len(example["images"]):
        raise ValueError("Overlapping, repeated or out-of-range indices")
    scene = example["key"]
    poses, intrinsics = prep.convert_poses(example["cameras"])
    poses, scale = renderer.apply_project_pose_normalization(poses, ctx, "max_pairwise_d", True)
    images = folder / "input/images"
    images.mkdir(parents=True, exist_ok=True)
    save(folder / "eval_index.json", {scene: {"context": ctx, "target": tgt}})
    matrices = []
    for i, frame in enumerate(ctx + tgt):
        im = prep.decode_image(example["images"][frame])
        # Match the renderer's double-precision crop before ray generation.
        original_k = intrinsics[frame].numpy()
        if i >= len(ctx):
            original_k = original_k.astype(np.float64)
        k = prep.adjust_intrinsics_for_crop(original_k, im.height, im.width, SIDE, SIDE)
        matrices.append(k.tolist())
        if i < len(ctx):
            prep.resize_center_crop(im, SIDE, SIDE).save(images / f"{i:03d}.png")
    meta = {
        "scene": scene, "chunk": str(chunk), "eval_index": str(folder / "eval_index.json"),
        "context_indices": ctx, "target_indices": tgt, "target_shape": [SIDE, SIDE],
        "context_files": [f"images/{i:03d}.png" for i in range(len(ctx))],
        "context_intrinsics_normalized_cropped": matrices[:len(ctx)],
        "target_intrinsics_normalized_cropped": matrices[len(ctx):],
        "context_c2w_normalized": poses[ctx].tolist(), "target_c2w_normalized": poses[tgt].tolist(),
        "pose_norm_method": "max_pairwise_d", "pose_norm_scale": scale, "relative_pose": True,
    }
    save(folder / "input/intrinsics.json", meta["context_intrinsics_normalized_cropped"])
    save(folder / "input/metadata.json", meta)
    return meta


def reuse_mesh(model, meta):
    scene = meta["scene"]
    source = BASE / "custom_mesh" / scene
    if not (source / "mesh" / f"{MESH}.ply").is_file():
        return False
    old_meta = read(BASE / "repro_inputs" / scene / "metadata.json")
    if old_meta["context_indices"] != meta["context_indices"]:
        raise ValueError(f"Existing mesh for {scene} has different context indices")
    for rel in ("predicted_c2w.json", "predicted_c2w.npy", "intrinsics.npy", "predicted_intrinsics_focal.npy",
                "inference_summary.json", "run_config.yaml", f"mesh/{MESH}.ply", "mesh/mesh_space.json",
                f"mesh/{MESH}_stats.json", "mesh/DIRECT_triangle_mesh_trim_stats.json"):
        shutil.copy2(source / rel, model / rel)
    return True


@cache
def load_network():
    from src.mesh import get_mesh
    from src.model.encoder import get_encoder
    from src.scripts import infer_custom_mesh as custom

    args = argparse.Namespace(experiment=EXPERIMENT, override=[
        "model.encoder.triangle_adapter.triangle_scale_min=0.25",
        "model.encoder.triangle_adapter.triangle_scale_max=9.0",
    ])
    cfg = custom.compose_cfg(args, ROOT)
    encoder_cfg, mesh_cfg = custom.typed_cfgs(cfg)
    if not (encoder_cfg.pose_free and encoder_cfg.use_triangle and mesh_cfg.tsdf_gs2d.export_mode == "direct"):
        raise ValueError("Stress tests require a pose-free triangle encoder with direct mesh export")
    encoder, _ = get_encoder(encoder_cfg)
    missing, extra, step = custom.load_encoder_weights(encoder, CHECKPOINT)
    if missing or extra:
        raise ValueError(f"Checkpoint mismatch: missing {missing}, unexpected {extra}")
    return encoder.eval(), get_mesh(mesh_cfg), cfg, step


def infer(model, meta):
    from omegaconf import OmegaConf
    from src.scripts import infer_custom_mesh as custom

    encoder, mesh, cfg, step = load_network()
    files = [model.parent / "input" / name for name in meta["context_files"]]
    images = custom.load_images(files, (SIDE, SIDE))
    k = torch.tensor(meta["context_intrinsics_normalized_cropped"], dtype=torch.float32)
    # GT poses and held-out images are only used during evaluation.
    batch = custom.build_batch(
        images=images, intrinsics=k, selected_indices=list(range(len(images))),
        scene=meta["scene"], near=0.1, far=100.0,
    )
    normalized = encoder.get_data_shim()({"context": dict(batch["context"])})
    dump = {"collect_geom_normal": True}
    start = time.perf_counter()
    with torch.inference_mode():
        primitives = encoder(normalized["context"], step, visualization_dump=dump)
    elapsed = time.perf_counter() - start
    poses = dump["c2w"].detach().float()
    batch["context"]["extrinsics"] = poses
    batch["target"]["extrinsics"] = poses
    decoder = cfg.model.decoder
    result = mesh.main(
        None, None, batch, primitives, str(model / "mesh"),
        encoder_time=elapsed, decoder_time=None, global_step=step,
        opacity_temp_initial=decoder.opacity_temp_initial,
        opacity_temp_final=decoder.opacity_temp_final,
        opacity_temp_warmup_steps=decoder.opacity_temp_warmup_steps,
    )
    np.save(model / "intrinsics.npy", k.numpy())
    np.save(model / "predicted_c2w.npy", poses[0].numpy())
    custom.write_json(model / "predicted_c2w.json", poses[0].numpy())
    if dump.get("intrinsic_pred") is not None:
        np.save(model / "predicted_intrinsics_focal.npy", dump["intrinsic_pred"].detach().float().numpy())
    OmegaConf.save(cfg, model / "run_config.yaml")
    custom.write_json(model / "inference_summary.json", {
        "scene": meta["scene"], "checkpoint": str(CHECKPOINT), "experiment": EXPERIMENT,
        "device": "cpu", "schedule_step": step, "encoder_time_sec": elapsed,
        "mesh_output_path": result.output_path, "mesh_space_metadata_path": result.space_metadata_path,
        "direct_timing": result.direct_timing, "missing_encoder_keys": [], "unexpected_encoder_keys": [],
    })


def render(model, example, meta, *, mesh_source=None, target_scale=1.0):
    """Use the same cameras, hit rule, AA, blur and VGG metric as run_all20_scenes.sh."""
    path = (mesh_source or model) / "mesh" / f"{MESH}.ply"
    out = model / "mesh_render" / MESH
    (out / "gt").mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").is_file():
        for stale in set(read(out / "metrics.json")["target_indices"]) - set(meta["target_indices"]):
            for dest in (out, out / "gt"):
                (dest / f"{stale:06d}.png").unlink(missing_ok=True)
    mesh = renderer.o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise ValueError(f"Empty or uncolored mesh: {path}")
    ray_scene = renderer.build_ray_scene(mesh)
    frames, gt, pred = [], [], []
    for i, frame in enumerate(meta["target_indices"]):
        c2w = np.array(meta["target_c2w_normalized"][i], dtype=np.float64)
        c2w[:3, 3] *= target_scale
        k = np.asarray(meta["target_intrinsics_normalized_cropped"][i])
        rgb, coverage = renderer.render_mesh_raycast(
            *ray_scene, renderer.norm_to_pixel_intrinsics(k, SIDE, SIDE), np.linalg.inv(c2w),
            SIDE, SIDE, shading="none", hit_mode="nearest", supersample=2,
        )
        image = Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(radius=renderer.DEFAULT_BLUR_SIGMA))
        file = f"{frame:06d}.png"
        image.save(out / file)
        pred.append(np.asarray(image))
        gt.append(renderer.load_gt_frame(example, frame, SIDE, SIDE))
        Image.fromarray(gt[-1]).save(out / "gt" / file)
        frames.append({"frame_index": frame, "coverage": coverage, "mesh_path": str(path),
                       "mesh_render_path": str(out / file)})
    metrics = renderer.compute_image_metrics(gt, pred, torch.device("cpu"))
    for i, row in enumerate(frames):
        row.update({name: values[i] for name, values in metrics.items()})
    means = {k + "_mean": float(np.mean([f[k] for f in frames])) for k in (*metrics, "coverage")}
    save(out / "metrics.json", {
        "scene": meta["scene"], "mesh_path": str(path), "context_indices": meta["context_indices"],
        "target_indices": meta["target_indices"], "frames": frames, "num_frames": len(frames),
        "pose_norm_method": "max_pairwise_d", "relative_pose": True, "pose_scale": meta["pose_norm_scale"],
        "target_translation_multiplier": target_scale,
        "supersample": 2, "hit_mode": "nearest", "shading": "none", "blur_sigma": renderer.DEFAULT_BLUR_SIGMA,
        **means,
    })
    return means


def angles(a, b):
    # SO(3) trace distance, accepting broadcast arrays of rotation matrices.
    cos = ((a * b).sum(axis=(-2, -1)) - 1) / 2
    return np.rad2deg(np.arccos(cos.clip(-1, 1)))


def pose_metrics(model, meta):
    gt = np.asarray(meta["context_c2w_normalized"])
    target = np.asarray(meta["target_c2w_normalized"])
    pred = np.asarray(read(model / "predicted_c2w.json"))
    r = gt[:, :3, :3]
    t = gt[:, :3, 3]
    dist = np.linalg.norm(t[None] - target[:, None, :3, 3], axis=-1).min(axis=1)
    return {
        "span_frames": meta["context_indices"][-1] - meta["context_indices"][0],
        "rotation_span_deg": float(angles(r[:, None], r[None]).max()),
        "baseline_raw": meta["pose_norm_scale"],
        "target_nearest_distance": dist.tolist(),
        "pose_translation_mean": float(np.linalg.norm(t - pred[:, :3, 3], axis=-1).mean()),
        "pose_rotation_deg_mean": float(angles(r, pred[:, :3, :3]).mean()),
    }


def run_case(example, chunk, variant, ctx, tgt, force, rerender, limit):
    scene = example["key"]
    run_id = f"{scene}-{variant}"
    folder = DEST / run_id
    done = folder / "case.json"
    model = folder / "model"
    (model / "mesh").mkdir(parents=True, exist_ok=True)
    previous = read(done) if done.is_file() else {}
    cached = previous.get("context") == ctx and all(
        (model / f).is_file() for f in (f"mesh/{MESH}.ply", f"mesh/{MESH}_stats.json",
                                       "predicted_c2w.json", "inference_summary.json")
    )
    render_dir = model / "mesh_render" / MESH
    if (not force and not rerender and cached and previous["target"] == tgt
            and (render_dir / "metrics.json").is_file()
            and all((folder / "input" / f).is_file() for f in ("metadata.json", "intrinsics.json"))
            and all((folder / "input/images" / f"{i:03d}.png").is_file() for i in range(len(ctx)))
            and all((directory / f"{t:06d}.png").is_file()
                    for directory in (render_dir, render_dir / "gt") for t in tgt)):
        print("[skip]", run_id)
        return
    done.unlink(missing_ok=True)
    started = time.monotonic()
    print("[run]", run_id, ctx, "->", tgt)
    meta = prepare(folder, example, ctx, tgt, chunk)
    if cached and not force:
        reused = previous["reused_mesh"]
    else:
        reused = variant == "extrapolate" and reuse_mesh(model, meta)
        if not reused:
            infer(model, meta)
    means = render(model, example, meta)
    case = {
        "id": run_id, "scene": scene, "variant": variant, "context": ctx, "target": tgt,
        "reused_mesh": reused, "total_frames": len(example["images"]), "usable_frames": limit,
        "target_nearest_gap_frames": [min(abs(t - c) for c in ctx) for t in tgt],
        **pose_metrics(model, meta), **means,
    }
    save(done, case)
    (folder / "failure.json").unlink(missing_ok=True)
    print(f"[ok] {run_id}  PSNR {means['psnr_mean']:.2f}  {time.monotonic() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", help="Only run these RE10K keys")
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, default=VARIANTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="Repeat inference for paired reconstructions")
    mode.add_argument("--rerender", action="store_true", help="Refresh metrics and images, keeping cached meshes")
    args = parser.parse_args()
    spec = read(ROOT / "assets/repro_cases.json")
    index = read(DATA / "index.json")
    failed = []
    for scene in args.scene or spec["extrapolate"] + spec["paired"]:
        if scene in spec["extrapolate"]:
            if "extrapolate" not in args.variant:
                continue
        elif set(args.variant) == {"extrapolate"}:
            continue
        if scene not in index:
            parser.error(f"Scene {scene} not in RE10K index")
        try:
            chunk = DATA / index[scene]
            example = next(e for e in torch.load(chunk, map_location="cpu", weights_only=True) if e["key"] == scene)
            cases = plans(scene, len(example["images"]), spec)
            limit = min(len(example["images"]), spec["frame_limits"].get(scene, len(example["images"])))
            (DEST / scene / "failure.json").unlink(missing_ok=True)
        except Exception as exc:
            save(DEST / scene / "failure.json", {"error": str(exc)})
            failed.append(scene)
            traceback.print_exc()
            continue
        for variant, (ctx, tgt) in cases.items():
            if variant not in args.variant:
                continue
            try:
                run_case(example, chunk, variant, ctx, tgt, args.force, args.rerender, limit)
            except Exception as exc:
                run_id = f"{scene}-{variant}"
                save(DEST / run_id / "failure.json", {"error": str(exc), "context": ctx, "target": tgt})
                failed.append(run_id)
                traceback.print_exc()
    if failed:
        sys.exit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
