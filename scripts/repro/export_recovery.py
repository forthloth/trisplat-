"""Extend the existing dense cases with matched RGB, evidence and 3DGS comparisons."""

import gzip
import json
import shutil

import numpy as np
from PIL import Image

if __package__:
    from .pack_splats import pack_splats
else:
    from pack_splats import pack_splats


PARENTS = {"anchorcolor": "mvsplat_cap6", "color": "mvsplat_cap6",
           "widecolor": "rec_wide", "combined": "rec_coverage"}


def share_geometry(dest, info, base):
    """Keep only RGB when all quantized positions, shapes and opacities match."""
    data = gzip.decompress(dest.read_bytes())
    ref = gzip.decompress((dest.parent / base["file"]).read_bytes())
    start = info["count"] * 18
    if (any(info[k] != base[k] for k in ("clip", "count", "total", "low", "step"))
            or data[:start] != ref[:start] or data[start + 3::4] != ref[start + 3::4]):
        raise ValueError(f"Geometry or opacity changed in {dest}")
    rgb = np.frombuffer(data, dtype="u1", offset=start).reshape(-1, 4)[:, :3]
    dest.write_bytes(gzip.compress(rgb.tobytes(), compresslevel=3, mtime=0))
    info["geometryFile"] = base["file"]


def export_recovery(src, dist, limit):
    report = json.loads((src / "recovery.json").read_text())
    rows = json.loads((dist / "scenes.json").read_text())
    dense = {s["id"]: c for s in rows for c in s["cases"] if c["variant"] == "dense"}
    masks = dist / "recovery"
    masks.mkdir(exist_ok=True)
    for scene in report["scenes"]:
        sid = scene["id"]
        case = dense[sid]
        views = case["views"]
        base = views["mvsplat_cap6_12"]
        frames = [f["index"] for f in scene["frames"]]
        if (scene["inputs"] != [f["index"] for f in case["inputs"]]
                or frames != [f["index"] for f in case["frames"]]
                or base["anchors"] != scene["anchors"]["base"] or base["camera"] != "dataset"
                or base["splats"]["total"] != report["budget"]):
            raise ValueError(f"Stale baseline for {sid}")
        for i, frame in enumerate(frames):
            if not np.isclose(base["frames"][i]["psnr"], scene["frames"][i]["runs"]["base"]["psnr"]):
                raise ValueError(f"Stale baseline score for {sid}/{frame}")
            shutil.copy2(src / sid / f"{frame}.bin", masks / f"{sid}-{frame}.bin")
        for key in sorted(report["methods"], key=lambda k: k in PARENTS):
            if key == "base":
                continue
            folder = src / sid / key
            info = json.loads((folder / "info.json").read_text())
            model = f"rec_{key}"
            name = model + "_12"
            dest = dist / "data" / f"{sid}-{name}.bin"
            splats = pack_splats(folder, dest, limit)
            if key in PARENTS:
                share_geometry(dest, splats, views[PARENTS[key] + "_12"]["splats"])
            for frame in frames:
                with Image.open(folder / f"{frame:06d}.png") as im:
                    im.save(dist / "study" / f"{sid}-{frame}-{name}.webp", lossless=True, method=3)
            metrics = ("psnr", "ssim", "lpips")
            scores = [{m: f["runs"][key][m] for m in metrics} for f in scene["frames"]]
            views[name] = dict(model=model, camera="dataset", recovery=report["methods"][key],
                               time=info["seconds"], anchors=scene["anchors"][key], splats=splats,
                               frames=scores, **{m: float(np.mean([r[m] for r in scores])) for m in metrics})
        print(sid, "recovery views", len(report["methods"]) - 1, flush=True)
    (dist / "scenes.json").write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    shutil.copy2(src / "recovery.json", dist)
    shutil.copy2(src / "frames.csv", masks)
