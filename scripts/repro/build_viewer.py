"""Export an offline-capable static inspector from the local RE10K evaluations."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
MESH = "DIRECT_triangle_mesh_post"
METRICS = ("psnr", "ssim", "lpips", "coverage")


def read(path):
    return json.loads(path.read_text())


def preview_indices(mesh, poses, intrinsics, limit):
    """Keep faces visible from predicted input cameras. Never use holdout views."""
    rays = o3d.t.geometry.RaycastingScene()
    rays.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    count = len(mesh.triangles)
    hits = np.zeros(count, dtype=np.int64)
    side = 192
    for pose, k in zip(poses, intrinsics):
        dirs = rays.create_rays_pinhole(
            np.diag([side, side, 1]) @ k, np.linalg.inv(pose), side, side
        )
        ids = rays.cast_rays(dirs)["primitive_ids"].numpy().ravel()
        hits += np.bincount(ids[ids < count], minlength=count)
    # Break ties reproducibly and preserve the original face order for compression.
    priority = hits + np.random.default_rng(42).random(count)
    return np.sort(np.argpartition(priority, -limit)[-limit:])


def pack_mesh(path, dest, cameras, intrinsic, limit):
    mesh = o3d.io.read_triangle_mesh(str(path))
    faces = np.asarray(mesh.triangles)
    if not mesh.has_vertex_colors() or not len(faces):
        raise ValueError(f"Expected a colored mesh: {path}")
    if 0 < limit < len(faces):
        faces = faces[preview_indices(mesh, cameras, intrinsic, limit)]
    xyz = np.asarray(mesh.vertices)[faces]
    rgb = np.rint(np.asarray(mesh.vertex_colors)[faces] * 255).astype("u1")
    if not np.isfinite(xyz).all():
        raise ValueError(f"Expected finite TriSplat vertices: {path}")
    # Deduplicated vertices occasionally have different colors within a face.
    flat = (rgb == rgb[:, :1]).all()
    corrections = b""
    if limit:
        low = xyz.min(axis=(0, 1))
        step = np.maximum(np.ptp(xyz, axis=(0, 1)), 1e-8) / 65535
        quant = np.rint((xyz - low) / step).astype("<u2")
        # Restore tiny faces that would otherwise collapse at 16-bit precision.
        edges = quant[:, 1:].astype("i8") - quant[:, :1]
        lost = np.flatnonzero(~np.cross(edges[:, 0], edges[:, 1]).any(axis=1))
        corrections = lost.astype("<u4").tobytes() + xyz[lost].astype("<f4").tobytes()
        quant[:, 1:] -= quant[:, :1]
        quant[1:, 0] -= quant[:-1, 0]
        data = quant.view("u1").reshape(-1, 18).T.tobytes()
        info = {"low": low.tolist(), "step": step.tolist(), "restored": len(lost)}
    else:
        data = xyz.astype("<f4").tobytes()
        info = {}
    if not flat:
        info["vertexColors"] = True
    colors = rgb[:, 0] if flat else rgb
    dest.write_bytes(gzip.compress(data + colors.tobytes() + corrections, compresslevel=3, mtime=0))
    return {**info, "count": len(faces), "file": dest.name}


def photo(src, dest, preview):
    if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
        with Image.open(src) as image:
            image.convert("RGB").save(dest, lossless=not preview, quality=95, method=3)
    return dest.name


def difference(gt, render, dest):
    with Image.open(gt) as a, Image.open(render) as b:
        delta = np.abs(np.asarray(a.convert("RGB"), dtype=int) - np.asarray(b.convert("RGB"), dtype=int))
    # Keep errors computed from original pixels even for compressed web previews.
    error = np.clip(delta.mean(axis=-1) * 4, 0, 255).astype("u1")
    Image.fromarray(error).save(dest, lossless=True, method=2)
    return dest.name


def export_case(scene, variant, dest, audit, meshes, limit):
    key = scene if variant == "base" else f"{scene}-{variant}"
    case = OUT / "stress" / key
    model = OUT / "custom_mesh" / scene if variant == "base" else case / "model"
    source = OUT / "repro_inputs" / scene if variant == "base" else case / "input"
    meta = read(source / "metadata.json")
    summary = read(model / "inference_summary.json")
    path = model / "mesh_render" / MESH
    metrics = read(path / "metrics.json")
    poses = np.asarray(read(model / "predicted_c2w.json"))
    intrinsic = np.asarray(meta["context_intrinsics_normalized_cropped"])
    context = meta["context_indices"]
    gt = np.asarray(meta["context_c2w_normalized"])
    target = np.asarray(meta["target_c2w_normalized"])
    if (len(poses) != len(context) or metrics["context_indices"] != context or
            [f["frame_index"] for f in metrics["frames"]] != meta["target_indices"] or
            set(context) & set(meta["target_indices"])):
        raise ValueError(f"Mismatched frames: {key}")
    mesh_id = scene if variant == "extrapolate" and read(case / "case.json")["reused_mesh"] else key
    topology = audit[mesh_id]
    if mesh_id not in meshes:
        meshes[mesh_id] = pack_mesh(model / "mesh" / f"{MESH}.ply", dest / f"{mesh_id}.bin",
                                    poses, intrinsic, limit)
    inputs = []
    for i, frame in enumerate(context):
        img = photo(source / "images" / f"{i:03d}.png", dest / f"{scene}-{frame}.webp", limit)
        inputs.append({"index": frame, "image": img, "pose": poses[i].round(8).tolist(),
                       "fy": float(intrinsic[i, 1, 1])})
    frames = []
    for i, row in enumerate(metrics["frames"]):
        frame = row["frame_index"]
        name = f"{frame:06d}.png"
        distance = np.linalg.norm(gt[:, :3, 3] - target[i, :3, 3], axis=1).min()
        frames.append({
            "index": frame, "distance": float(distance),
            "gt": photo(path / "gt" / name, dest / f"{scene}-{frame}.webp", limit),
            "render": photo(path / name, dest / f"{key}-{frame}-pred.webp", limit),
            "error": difference(path / "gt" / name, path / name, dest / f"{key}-{frame}-err.webp"),
            **{metric: row[metric] for metric in METRICS},
        })
    r = gt[:, :3, :3]
    angle = lambda value: np.rad2deg(np.arccos(np.clip((value - 1) / 2, -1, 1)))
    return {
        "variant": variant, "inputs": inputs, "frames": frames, "mesh": meshes[mesh_id],
        "span": context[-1] - context[0],
        "turn": float(angle(np.einsum("ijk,ljk->il", r, r)).max()),
        "rotation": float(angle((poses[:, :3, :3] * r).sum(axis=(1, 2))).mean()),
        "translation": float(np.linalg.norm(poses[:, :3, 3] - gt[:, :3, 3], axis=1).mean()),
        "time": summary["encoder_time_sec"], "export": summary["direct_timing"]["mesh_total"],
        "faces": topology["faces"], "candidates": topology["candidate_faces"],
        "boundary": topology["boundary_ratio"], "shared": topology["shared_edges"],
        **{metric: metrics[metric + "_mean"] for metric in METRICS},
    }


def export_views(scene, case, study, dest, limit, splat_limit):
    """Register GT cameras, paired reconstructions and their offline evaluation frames."""
    variant = case["variant"]
    key = f"{scene}-{variant}"
    source = OUT / "repro_inputs" / scene if variant == "base" else OUT / "stress" / key / "input"
    meta = read(source / "metadata.json")
    for subset, items in (("context", case["inputs"]), ("target", case["frames"])):
        if [i["index"] for i in items] != meta[f"{subset}_indices"]:
            raise ValueError(f"Mismatched {subset}: {key}")
        for i, item in enumerate(items):
            item["gtPose"] = np.round(meta[f"{subset}_c2w_normalized"][i], 8).tolist()
            item["fy"] = meta[f"{subset}_intrinsics_normalized_cropped"][i][1][1]
    views = case["views"] = {}
    if not study or variant not in ("wide", "dense"):
        return
    count = len(case["inputs"])
    pred = "aligned_six" if count == 6 else "aligned_twelve"
    gt = f"gt{count}"
    scales = study["diag"]["target_scales"]
    if not np.isclose(scales[pred], scales[gt]) or not scales[gt] > 0:
        raise ValueError(f"Incompatible scale: {key}")
    # Both PLYs are in predicted depth units. The viewer divides their XYZ by B.
    case["baseline"] = scales[gt]
    views[pred] = {"model": "tri", "camera": "pred", **study["runs"][pred]}
    mesh = OUT / "ablation" / scene / gt / "mesh"
    poses = np.array(meta["context_c2w_normalized"])
    poses[:, :3, 3] *= scales[gt]
    intrinsics = np.asarray(meta["context_intrinsics_normalized_cropped"])
    geometry = pack_mesh(mesh / f"{MESH}.ply", dest / f"{scene}-{gt}.bin", poses, intrinsics, limit)
    geometry["total"] = read(mesh / f"{MESH}_stats.json")["output_triangles"]
    views[gt] = {"model": "tri", "camera": "dataset", "mesh": geometry, **study["runs"][gt]}
    for name, results in study["runs"].items():
        if "anchors" not in results or not name.endswith(f"_{count}"):
            continue
        model = name.rsplit("_", 1)[0]
        folder = OUT / "zpressor" / key / model
        info = read(folder / "info.json")
        predicted = model.endswith("_pred")
        if (info["context_indices"] != meta["context_indices"] or info["target_indices"] != study["targets"]
                or info["anchors"] != results["anchors"] or study["targets"] != meta["target_indices"]
                or (info.get("pose", info.get("poses")) not in
                    (("predicted", "trisplat_aligned") if predicted else ("dataset", "re10k")))):
            raise ValueError(f"Camera or frame mismatch: {folder}")
        view = {"model": model.removesuffix("_pred"), "camera": "pred" if predicted else "dataset",
                "time": info["seconds"], **results}
        if not model.startswith("lvsm"):
            if not np.isclose(info["unit_scale"], meta["pose_norm_scale"]):
                raise ValueError(f"Camera scale mismatch: {folder}")
            if __package__:
                from .pack_splats import pack_splats
            else:
                from pack_splats import pack_splats
            view["splats"] = pack_splats(folder, dest / f"{scene}-{name}.bin", splat_limit)
        views[name] = view
    print(key, len(views), "paired views", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=int, default=0, metavar="FACES",
                        help="Cap triangles per model for an independent compact web build")
    parser.add_argument("--splat-limit", type=int, help="Gaussian preview budget (defaults to --preview)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ui-only", action="store_true", help="Refresh frontend and study without re-encoding meshes")
    mode.add_argument("--data-only", action="store_true", help="Only encode the scene files")
    mode.add_argument("--refresh-views", action="store_true", help="Update GT and paired views, reuse base meshes")
    mode.add_argument("--refresh-recovery", action="store_true", help="Update recovery on an existing paired build")
    args = parser.parse_args()
    if args.preview < 0 or (args.splat_limit is not None and args.splat_limit < 0):
        parser.error("Preview limits must be nonnegative")
    dist = OUT / ("site-build/dist" if args.preview else "viewer")
    dest = dist / "data"
    dest.mkdir(parents=True, exist_ok=True)
    study = OUT / "ablation/study.json"
    dataset = read(study) if study.is_file() else {}
    if args.refresh_recovery:
        if not (OUT / "recovery/recovery.json").is_file() or not (dist / "scenes.json").is_file():
            parser.error("Build paired views and score recovery first")
    elif args.refresh_views:
        rows = read(dist / "scenes.json")
    elif not args.ui_only:
        spec = read(ROOT / "assets/repro_cases.json")
        labels = read(ROOT / "assets/repro_labels.json")
        base = read(ROOT / "assets/evaluation_index_re10k_mesh_6ctx.json")
        audit = read(OUT / "stress/audit.json")
        meshes, rows = {}, []
        for scene in [*spec["paired"], *base]:
            variants = ["short", "wide", "dense"] if scene in spec["paired"] else ["base"]
            if scene in spec["extrapolate"]:
                variants.append("extrapolate")
            cases = [export_case(scene, v, dest, audit, meshes, args.preview) for v in variants]
            if len(variants) == 3 and len({tuple(f["index"] for f in c["frames"]) for c in cases}) != 1:
                raise ValueError(f"Holdout mismatch: {scene}")
            rows.append({"id": scene, "name": labels[scene], "cases": cases})
            print(scene, labels[scene], flush=True)
        print(f"{len(rows)} scenes, {len(meshes)} meshes, {sum(len(s['cases']) for s in rows)} cases")
    if not (args.ui_only or args.refresh_recovery):
        studies = {s["id"]: s for s in dataset.get("scenes", [])}
        for row in rows:
            for case in row["cases"]:
                export_views(row["id"], case, studies.get(row["id"]), dest, args.preview,
                             args.preview if args.splat_limit is None else args.splat_limit)
        (dist / "scenes.json").write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    if study.is_file():
        if (dist / "scenes.json").is_file():
            cases = {s["id"]: s["cases"] for s in read(dist / "scenes.json")}
            for scene in dataset["scenes"]:
                for case in cases[scene["id"]]:
                    if scene["targets"] != [f["index"] for f in case["frames"]]:
                        raise ValueError(f"Stale study targets: {scene['id']}")
        folder = dist / "study"
        folder.mkdir(exist_ok=True)
        for scene in dataset["scenes"]:
            for frame in scene["targets"]:
                for key in ["gt", *scene["runs"]]:
                    name = f"{scene['id']}-{frame}-{key}.webp"
                    src = study.parent / "images" / name
                    if not (folder / name).exists() or src.stat().st_mtime_ns > (folder / name).stat().st_mtime_ns:
                        shutil.copy2(src, folder)
        shutil.copy2(study, dist)
        if not args.ui_only and (OUT / "recovery/recovery.json").is_file():
            if __package__:
                from .export_recovery import export_recovery
            else:
                from export_recovery import export_recovery
            export_recovery(OUT / "recovery", dist, args.preview if args.splat_limit is None else args.splat_limit)
    if not args.data_only:
        for src in ("style.css", "recovery.css", "dist/app.js"):
            shutil.copy2(ROOT / "viewer" / src, dist)
        index = (ROOT / "viewer/index.html").read_text()
        if study.is_file():
            index = index.replace('id="experiments" hidden', 'id="experiments"')
        (dist / "index.html").write_text(index)
    print(dist)


if __name__ == "__main__":
    main()
