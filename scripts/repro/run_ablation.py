#!/usr/bin/env python3
"""Paired interventions at the TriSplat triangle decoder, with frozen model weights."""

import argparse
from contextlib import redirect_stdout
import inspect
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.repro import run_stress as stress

OUT = stress.BASE / "ablation"
TENSORS = ("depths", "densities", "raw_params", "c2w", "local_pts")
RENDER = Path("mesh_render") / stress.MESH


def folder(scene, variant):
    return stress.DEST / f"{scene}-{variant}"


def metadata(scene, variant):
    return stress.read(folder(scene, variant) / "input/metadata.json")


def check_pair(six, twelve):
    if (six["scene"] != twelve["scene"] or len(six["context_indices"]) != 6
            or len(twelve["context_indices"]) != 12
            or len(set(six["target_indices"])) != 3 or six["target_indices"] != twelve["target_indices"]
            or set(twelve["context_indices"]) & set(six["target_indices"])):
        raise ValueError("Requires paired 6/12 contexts with identical disjoint targets")
    slots = [twelve["context_indices"].index(f) for f in six["context_indices"]]
    if len(set(slots)) != 6 or len(set(twelve["context_indices"])) != 12:
        raise ValueError("Repeated input")
    for key in ("c2w_normalized", "intrinsics_normalized_cropped"):
        np.testing.assert_allclose(six["context_" + key], np.array(twelve["context_" + key])[slots],
                                   atol=1e-6, rtol=0)
        np.testing.assert_allclose(six["target_" + key], twelve["target_" + key], atol=1e-6, rtol=0)
    return slots


def inputs(path, meta):
    from src.scripts import infer_custom_mesh as custom

    images = custom.load_images([path / "input" / f for f in meta["context_files"]],
                                (stress.SIDE, stress.SIDE))
    k = torch.tensor(meta["context_intrinsics_normalized_cropped"], dtype=torch.float32)
    return custom.build_batch(images=images, intrinsics=k, selected_indices=list(range(len(images))),
                              scene=meta["scene"], near=0.1, far=100.0)


@torch.inference_mode()
def capture(scene, variant, force=False):
    path = folder(scene, variant)
    meta = metadata(scene, variant)
    dest = OUT / scene / f"{variant}.pt"
    sources = [stress.CHECKPOINT, path / "input/metadata.json", path / "model/predicted_c2w.npy",
               *(path / "input" / name for name in meta["context_files"])]
    if not force and dest.exists() and all(src.stat().st_mtime_ns <= dest.stat().st_mtime_ns for src in sources):
        return
    print("Forward", scene, variant, flush=True)
    encoder, _, _, step = stress.load_network()
    context = encoder.get_data_shim()({"context": inputs(path, meta)["context"]})["context"]
    # Capture the branches before any local-to-world transform. No model files change.
    original = encoder._forward_triangle
    with patch.object(encoder, "_forward_triangle", wraps=original) as spy:
        encoder(context, step, visualization_dump={"collect_geom_normal": True})
    args = inspect.signature(original).bind(*spy.call_args.args, **spy.call_args.kwargs).arguments
    frozen = {key: args[key].clone() for key in TENSORS}
    for key in ("b", "v", "h", "w", "out_h", "out_w", "patch_h", "global_step"):
        frozen[key] = int(args[key])
    frozen["indices"] = meta["context_indices"]
    np.testing.assert_allclose(frozen["c2w"][0].numpy(), np.load(path / "model/predicted_c2w.npy"),
                               atol=1e-5, rtol=0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(frozen, dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)


def baseline(c2w):
    t = c2w[0, :, :3, 3].double()
    value = torch.cdist(t, t).max().item()
    if not np.isfinite(value) or value <= 1e-8:
        raise ValueError("Degenerate predicted baseline")
    return value


def rescale(poses, scale):
    result = poses.clone()
    result[..., :3, 3] *= scale
    return result


def pose_errors(pred, ref):
    r, g = (x[0].double().numpy() for x in (pred, ref))
    return {
        "rotation": float(stress.angles(r[:, :3, :3], g[:, :3, :3]).mean()),
        "translation": float(np.linalg.norm(r[:, :3, 3] - g[:, :3, 3], axis=1).mean()),
    }


def interventions(six, twelve, shared, ref6, ref12, b6, b12):
    p6, p12 = six["c2w"], shared["c2w"]
    # Keep the exported geometry in the depth head's native units. Only
    # translations from another branch have to be converted to those units.
    p12_in_6 = rescale(p12, b6 / b12)
    p6_in_12 = rescale(p6, b12 / b6)
    rotation, translation = p6.clone(), p6.clone()
    rotation[..., :3, :3] = p12[..., :3, :3]
    translation[..., :3, 3] = p12_in_6[..., :3, 3]
    geometry = {**six, "depths": shared["depths"], "local_pts": shared["local_pts"]}
    attributes = {**six, "densities": shared["densities"], "raw_params": shared["raw_params"]}
    # name, local predictions, pose in local units, target scale, exact mesh reuse
    return [
        ("six", six, p6, 1., None),
        ("twelve", twelve, twelve["c2w"], 1., None),
        ("shared", shared, p12, 1., None),
        ("pose", six, p12, 1., None),
        ("fixed", shared, p6, 1., None),
        ("aligned_six", six, p6, b6, "six"),
        ("aligned_twelve", twelve, twelve["c2w"], b12, "twelve"),
        ("aligned_shared", shared, p12, b12, "shared"),
        ("aligned_pose", six, p12_in_6, b6, None),
        ("aligned_fixed", shared, p6_in_12, b12, None),
        ("rotation", six, rotation, b6, None),
        ("translation", six, translation, b6, None),
        ("geometry", geometry, p6_in_12, b12, None),
        ("attributes", attributes, p6, b6, None),
        ("gt6", six, rescale(ref6, b6), b6, None),
        ("gt_shared", shared, rescale(ref6, b12), b12, None),
        ("gt12", twelve, rescale(ref12, b12), b12, None),
    ]


@torch.inference_mode()
def export(model, frozen, poses, batch, normalized):
    encoder, mesh, cfg, step = stress.load_network()
    args = {k: v for k, v in frozen.items() if k != "indices"}
    if args["global_step"] != step:
        raise ValueError("Checkpoint step changed since capture")
    args.update(c2w=poses, context=normalized, visualization_dump=None)
    primitives = encoder._forward_triangle(**args)
    batch["context"]["extrinsics"] = poses
    batch["target"]["extrinsics"] = poses
    decoder = cfg.model.decoder
    (model / "mesh").mkdir(parents=True, exist_ok=True)
    mesh.main(
        None, None, batch, primitives, str(model / "mesh"),
        encoder_time=0., decoder_time=None, global_step=step,
        opacity_temp_initial=decoder.opacity_temp_initial,
        opacity_temp_final=decoder.opacity_temp_final,
        opacity_temp_warmup_steps=decoder.opacity_temp_warmup_steps,
    )


def verify_baseline(model, meta, variant):
    orig = folder(meta["scene"], variant) / "model" / RENDER
    for frame in meta["target_indices"]:
        for prefix in ("", "gt"):
            file = Path(prefix) / f"{frame:06d}.png"
            with Image.open(orig / file) as a, Image.open(model / RENDER / file) as b:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"{model}/{file}")


def ready(model, source, targets):
    results = model / RENDER
    metrics = results / "metrics.json"
    files = [source / "mesh" / f"{stress.MESH}.ply", model.parent / "wide.pt", model.parent / "dense.pt"]
    files.extend(results / prefix / f"{i:06d}.png" for prefix in ("", "gt") for i in targets)
    return metrics.is_file() and all(f.is_file() and f.stat().st_mtime_ns <= metrics.stat().st_mtime_ns
                                     for f in files)


def run_scene(scene, slots, force):
    dest = OUT / scene
    meta = {6: metadata(scene, "wide"), 12: metadata(scene, "dense")}
    six, twelve = [torch.load(dest / f"{name}.pt", map_location="cpu", weights_only=True)
                   for name in ("wide", "dense")]
    for item in (six, twelve):
        if item["indices"] != meta[item["v"]]["context_indices"]:
            raise ValueError("Inputs changed since capture. Run again with --force.")
    shared = {**twelve, "v": 6, "indices": six["indices"]}
    for key in TENSORS:
        shared[key] = twelve[key][:, slots]
    ref6, ref12 = [torch.tensor(m["context_c2w_normalized"], dtype=torch.float32)[None]
                   for m in meta.values()]
    b6, b12 = baseline(six["c2w"]), baseline(twelve["c2w"])
    np.testing.assert_allclose([baseline(ref6), baseline(ref12)], 1., atol=1e-5)
    np.testing.assert_allclose(baseline(shared["c2w"]), b12, atol=1e-5)
    info = {"slots": slots, "cameras": {}, "target_scales": {}}
    for key, data, b in (("six", six, b6), ("twelve", shared, b12)):
        info["cameras"][key] = {
            "baseline": b, "raw": pose_errors(data["c2w"], ref6),
            "aligned": pose_errors(rescale(data["c2w"], 1 / b), ref6),
        }
    depth_ratio = shared["depths"] / six["depths"]
    info["depth_change"] = {
        "raw": (depth_ratio - 1).abs().median().item(),
        "aligned": (depth_ratio * (b6 / b12) - 1).abs().median().item(),
    }
    chunk = stress.DATA / stress.read(stress.DATA / "index.json")[scene]
    example = next(e for e in torch.load(chunk, map_location="cpu", weights_only=True) if e["key"] == scene)
    batches = {n: inputs(folder(scene, v), meta[n]) for n, v in ((6, "wide"), (12, "dense"))}
    shim = stress.load_network()[0].get_data_shim()
    contexts = {n: shim({"context": dict(batch["context"])})["context"] for n, batch in batches.items()}
    torch.testing.assert_close(contexts[6]["image"], contexts[12]["image"][:, slots], rtol=0, atol=0)

    for name, frozen, poses, scale, reuse in interventions(six, twelve, shared, ref6, ref12, b6, b12):
        model = dest / name
        n = frozen["v"]
        info["target_scales"][name] = scale
        metrics = model / RENDER / "metrics.json"
        source = dest / (reuse or name)
        if force or not ready(model, source, meta[n]["target_indices"]):
            metrics.unlink(missing_ok=True)
            with (dest / "run.log").open("a") as log, redirect_stdout(log):
                print(name, flush=True)
                if not reuse:
                    export(model, frozen, poses, batches[n], contexts[n])
                stress.render(model, example, meta[n], mesh_source=source, target_scale=scale)
        if name in ("six", "twelve"):
            verify_baseline(model, meta[n], "wide" if n == 6 else "dense")
        record = stress.read(metrics)
        if record["target_indices"] != meta[n]["target_indices"] or record["target_translation_multiplier"] != scale:
            raise ValueError("Stale render. Run again with --force.")
        print(f"{scene} {name:16s} {record['psnr_mean']:.3f} dB", flush=True)
    stress.save(dest / "diagnostics.json", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--capture-only", action="store_true")
    args = parser.parse_args()
    scenes = stress.read(ROOT / "assets/repro_cases.json")["paired"]
    for scene in args.scene or scenes:
        if scene not in scenes:
            parser.error(f"Scene {scene} not in paired set")
        slots = check_pair(metadata(scene, "wide"), metadata(scene, "dense"))
        for variant in ("wide", "dense"):
            capture(scene, variant, args.force)
        if not args.capture_only:
            run_scene(scene, slots, args.force)


if __name__ == "__main__":
    main()
