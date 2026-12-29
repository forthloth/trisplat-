#!/usr/bin/env python3
"""Write a paired, frame-level study and lossless web assets without private paths."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
BASE = OUT / "ablation"
RENDER = Path("mesh_render/DIRECT_triangle_mesh_post")
METRICS = ("psnr", "ssim", "lpips")
MODELS = {"mvsplat": "MVSplat + ZPressor++", "mvsplat_v1": "MVSplat + ZPressor",
          "pixelsplat": "pixelSplat + ZPressor++", "lvsm": "LVSM + ZPressor++"}
LABELS = {
    "six": "原始 6", "twelve": "原始 12", "shared": "12 仅输出共有 6",
    "pose": "6 换 12 位姿", "fixed": "12 仅输出共有 6 并换 6 位姿",
    "aligned_six": "对齐 6", "aligned_twelve": "对齐 12", "aligned_shared": "对齐 12 仅输出共有 6",
    "aligned_pose": "对齐 6 换 12 位姿", "aligned_fixed": "对齐共有 6 换 6 位姿",
    "rotation": "仅换旋转", "translation": "仅换平移", "geometry": "仅换点图", "attributes": "仅换图元属性",
    "gt6": "标注相机 6", "gt_shared": "标注相机 12 仅输出共有 6", "gt12": "标注相机 12",
}


def read(path):
    return json.loads(path.read_text())


def effects(runs, prefix="aligned_"):
    """Split the two-way interaction equally, then add the new views at fixed 12-view features."""
    a, b, c, d, e = (runs[prefix + key]["psnr"] for key in ("six", "twelve", "shared", "fixed", "pose"))
    return {"pose": ((e - a) + (c - d)) / 2, "local": ((d - a) + (c - e)) / 2,
            "extra": b - c, "delta": b - a, "interaction": c - d - e + a}


def web_image(src, dest):
    if not dest.exists() or dest.stat().st_mtime_ns < src.stat().st_mtime_ns:
        with Image.open(src) as image:
            if image.size != (224, 224) or image.mode != "RGB":
                raise ValueError(f"Unexpected image {src}")
            image.save(dest, lossless=True, method=3)


def collect(scene, name, models, locked, cap6):
    base = BASE / scene
    diag = read(base / "diagnostics.json")
    if set(diag["target_scales"]) != set(LABELS):
        raise ValueError(f"Incomplete interventions for {scene}")
    native = read(base / "six" / RENDER / "metrics.json")
    targets = native["target_indices"]
    runs = {}
    assets = BASE / "images"
    assets.mkdir(exist_ok=True)
    for frame in targets:
        web_image(base / "six" / RENDER / "gt" / f"{frame:06d}.png", assets / f"{scene}-{frame}-gt.webp")

    def add(key, folder, external=False):
        data = read(folder / "metrics.json")
        if (data["scene"] != scene or [f["frame_index"] for f in data["frames"]] != targets
                or set(targets).intersection(data["context_indices"])):
            raise ValueError(f"Unpaired measurements: {folder}")
        fields = METRICS if external else (*METRICS, "coverage")
        frames = [{k: row[k] for k in fields} for row in data["frames"]]
        run = {k: mean(f[k] for f in frames) for k in fields}
        run["frames"] = frames
        for field in fields:
            if not math.isclose(run[field], data[field + "_mean"], abs_tol=1e-7):
                raise ValueError(f"Wrong mean: {folder} {field}")
        if external:
            info = read(folder / "info.json")
            run.update({k: info[k] for k in ("anchors", "resolution", "budget")})
            run["pooled"] = info.get("max_spatial_tokens")
        for frame in targets:
            web_image(folder / f"{frame:06d}.png", assets / f"{scene}-{frame}-{key}.webp")
        runs[key] = run

    for key in LABELS:
        add(key, base / key / RENDER)
    for model in models:
        for suffix in ("", "_pred"):
            for n, variant in ((6, "wide"), (12, "dense")):
                add(f"{model}{suffix}_{n}", OUT / "zpressor" / f"{scene}-{variant}" / (model + suffix), True)
    if locked:
        add("lvsm_locked_12", OUT / "zpressor" / f"{scene}-dense/lvsm_locked", True)
        if runs["lvsm_locked_12"]["anchors"] != runs["lvsm_6"]["anchors"]:
            raise ValueError("LVSM anchor lock failed")
    if cap6:
        for key in ("mvsplat_cap6", "mvsplat_cap6_pred"):
            add(f"{key}_12", OUT / "zpressor" / f"{scene}-dense" / key, True)
            if len(runs[f"{key}_12"]["anchors"]) > 6:
                raise ValueError("MVSplat anchor cap failed")
    return {"id": scene, "name": name, "targets": targets, "runs": runs, "diag": diag,
            "raw": effects(runs, ""), "aligned": effects(runs)}


def table(headers, rows):
    yield "| " + " | ".join(headers) + " |"
    yield "|" + "---|" * len(headers)
    for row in rows:
        yield "| " + " | ".join(map(str, row)) + " |"
    yield ""


def report(scenes, models, locked, cap6):
    def avg(key, field="psnr", group=scenes):
        return mean(s["runs"][key][field] for s in group)

    yield "# TriSplat 长跨度加帧实验"
    yield ""
    yield "7 段 RealEstate10K 视频，每段固定 3 个未参与推理的目标帧，分辨率 224 × 224。用原 6 张覆盖全段，再在间隙加 6 张。先逐图计算指标，再按场景等权。"
    yield ""
    yield "## 尺度与位姿"
    yield ""
    yield "原流程将标注轨迹的最大相机间距设为 1，预测轨迹仅以首帧为原点。对齐时以预测轨迹的最大间距 B 为单位。复用同一 PLY，把目标相机平移乘 B，等效于把网格除以 B。没有用测试图或拟合目标来选择 B。"
    yield ""
    rows = []
    for label, group in (("全部", scenes), ("原始下降组", [s for s in scenes if s["raw"]["delta"] < 0]),
                         ("原始上升组", [s for s in scenes if s["raw"]["delta"] > 0])):
        if not group:
            continue
        for phase, a, b in (("原始", "six", "twelve"), ("尺度对齐", "aligned_six", "aligned_twelve"),
                            ("标注相机", "gt6", "gt12")):
            x, y = (avg(k, group=group) for k in (a, b))
            gains = sum(s["runs"][a]["psnr"] < s["runs"][b]["psnr"] for s in group)
            wins = sum(m["psnr"] < n["psnr"] for s in group for m, n in zip(
                s["runs"][a]["frames"], s["runs"][b]["frames"]))
            rows.append([label, phase, f"{x:.3f}", f"{y:.3f}", f"{y-x:+.3f}",
                         f"{gains}/{len(group)}", f"{wins}/{len(group)*3}",
                         *(f"{avg(b, k, group)-avg(a, k, group):+.4f}" for k in ("ssim", "lpips"))])
    yield from table(["分组", "条件", "6 dB", "12 dB", "变化", "改善场景", "改善帧", "ΔSSIM", "ΔLPIPS"], rows)
    yield "原始升降分组是事后描述。标注相机组只在构造三角形时替换输入相机，保持对应点图的尺度，不会消除点图误差。"
    yield ""
    rows = []
    for s in scenes:
        d = s["diag"]["cameras"]
        rows.append([s["name"], *(f"{d[k]['baseline']:.4f}" for k in ("six", "twelve")),
                     *(f"{d[k][phase][field]:.4f}" for phase, field in (
                         ("raw", "rotation"), ("raw", "translation"), ("aligned", "translation"))
                       for k in ("six", "twelve")), f"{s['diag']['depth_change']['aligned']:.2%}"])
    yield from table(["场景", "B6", "B12", "R6 °", "R12 °", "t6", "t12", "对齐 t6", "对齐 t12", "深度变化"], rows)
    yield "旋转和平移只统计共有 6 帧。深度变化是共有像素尺度对齐后相对变化绝对值的中位数，没有深度真值参与。"
    yield ""
    yield "## 同一批图元上的交叉替换"
    yield ""
    yield "统一尺度后，A 是 6 张原预测，E 只换位姿，D 只换局部预测，C 同时换两者且只输出共有 6 张，B 是完整 12 张。位姿项为 [(E−A)+(C−D)]/2，局部项为 [(D−A)+(C−E)]/2，新增项为 B−C。交互项 C−D−E+A 已在前两项平分，不能重复累加。"
    yield ""
    rows = []
    for s in scenes:
        a = s["aligned"]
        r = s["runs"]
        rows.append([s["name"], *(f"{v:+.3f}" for v in [s["raw"]["delta"], s["raw"]["delta"]-a["delta"],
                     a["pose"], a["local"], a["extra"], a["delta"], a["interaction"],
                     r["gt12"]["psnr"] - r["gt6"]["psnr"]])])
    yield from table(["场景", "原始 Δ", "尺度差额", "位姿", "局部预测", "新增面及清理", "对齐 Δ", "交互", "标注相机 Δ"], rows)
    yield "尺度差额是两种评测约定的差值。新增面还会改变网格过滤阈值及可见性。各项只描述当前输出路径上的条件差异，无法定位某一注意力层。"
    yield ""
    yield from table(["消融", "PSNR ↑", "SSIM ↑", "LPIPS ↓", "命中率 ↑"], [
        [label, f"{avg(k):.3f}", f"{avg(k,'ssim'):.4f}", f"{avg(k,'lpips'):.4f}", f"{avg(k,'coverage'):.3%}"]
        for k, label in LABELS.items()])
    if not models:
        return
    yield "## 同图同相机的新视角对比"
    yield ""
    yield "相机条件指输入相机。目标相机和图像不变。TriSplat 用完整网格最近命中，显式高斯用 CPU 光栅化，LVSM 直接生成图像。分数比较的是完整流程的出图质量，不能比较几何精度。"
    yield ""
    for suffix, title, first in (("_pred", "TriSplat 预测位姿，统一尺度", ("aligned_six", "aligned_twelve")),
                                 ("", "数据集位姿", ("gt6", "gt12"))):
        yield f"### {title}"
        yield ""
        combos = [("TriSplat", *first)] + [
            (MODELS[m], m + suffix + "_6", m + suffix + "_12") for m in models]
        if locked and not suffix:
            combos.append(("LVSM + ZPressor++ 固定锚帧", "lvsm_6", "lvsm_locked_12"))
        if cap6:
            combos.append(("MVSplat + ZPressor++ 上限 6", f"mvsplat{suffix}_6", f"mvsplat_cap6{suffix}_12"))
        rows = []
        for label, a, b in combos:
            rows.append([label, f"{avg(a):.3f}", f"{avg(b):.3f}", f"{avg(b)-avg(a):+.3f}",
                         *(f"{avg(k, m):.4f}" for m in ("ssim", "lpips") for k in (a, b)),
                         sum(s["runs"][b]["psnr"] > s["runs"][a]["psnr"] for s in scenes)])
        yield from table(["方法", "PSNR 6", "PSNR 12", "Δ", "SSIM 6", "SSIM 12", "LPIPS 6", "LPIPS 12", "改善场景数"], rows)
        yield from table(["场景", *(c[0] for c in combos)], [[s["name"], *(
            f"{s['runs'][a]['psnr']:.2f} → {s['runs'][b]['psnr']:.2f}" for _, a, b in combos)] for s in scenes])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=[])
    parser.add_argument("--locked", action="store_true")
    parser.add_argument("--cap6", action="store_true")
    args = parser.parse_args()
    if args.locked and "lvsm" not in args.models:
        parser.error("--locked requires lvsm")
    labels = read(ROOT / "assets/repro_labels.json")
    if args.cap6 and "mvsplat" not in args.models:
        parser.error("--cap6 requires mvsplat")
    scenes = [collect(scene, labels[scene], args.models, args.locked, args.cap6)
              for scene in read(ROOT / "assets/repro_cases.json")["paired"]]
    with (BASE / "frames.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scene", "name", "condition", "frame", *METRICS, "coverage", "anchor_frames"])
        for s in scenes:
            for k, run in s["runs"].items():
                for frame, values in zip(s["targets"], run["frames"]):
                    writer.writerow([s["id"], s["name"], k, frame, *(values[m] for m in METRICS),
                                     values.get("coverage", ""), " ".join(map(str, run.get("anchors", [])))])
    data = {"scenes": scenes, "models": {k: MODELS[k] for k in args.models},
            "locked": args.locked, "cap6": args.cap6, "labels": LABELS}
    (BASE / "study.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    (BASE / "summary.md").write_text("\n".join(report(scenes, args.models, args.locked, args.cap6)))
    print(BASE / "summary.md")


if __name__ == "__main__":
    main()
