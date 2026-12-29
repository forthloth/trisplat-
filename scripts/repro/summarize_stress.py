#!/usr/bin/env python3
"""Summarize run_stress.py and the corresponding four run_all20_scenes.sh baselines."""

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/stress"
MESH = "DIRECT_triangle_mesh_post"
PAIRED = ("short", "wide", "dense")
EXTERNAL = ("original", "extrapolate")
LABEL = dict(short="短跨度 6 帧", wide="长跨度 6 帧", dense="长跨度 12 帧",
             original="原范围内", extrapolate="范围外")
IMAGE = ("psnr", "ssim", "lpips", "coverage", "gap", "distance")
NUMERIC = IMAGE + ("span", "angle", "translation", "rotation", "seconds", "triangles", "mb")


def read(path):
    if not path.is_file():
        raise SystemExit(f"缺少 {path}。请先运行 run_all20_scenes.sh 和 run_stress.py。")
    return json.loads(path.read_text(encoding="utf-8"))


def avg(rows, fields=NUMERIC):
    return {k: statistics.fmean(r[k] for r in rows) for k in fields}


def diff(after, before, fields=NUMERIC):
    return {k: after[k] - before[k] for k in fields}


def centre(pose):
    return [pose[i][3] for i in range(3)]


def collect(scene, kind):
    # The original and extrapolated targets share the same inputs and pose predictions.
    original = kind == "original"
    case_dir = OUT / f"{scene}-{'extrapolate' if original else kind}"
    case = read(case_dir / "case.json")
    model = ROOT / "outputs/custom_mesh" / scene if original else case_dir / "model"
    inputs = ROOT / "outputs/repro_inputs" / scene if original else case_dir / "input"
    meta = read(inputs / "metadata.json")
    render = model / "mesh_render" / MESH
    metric = read(render / "metrics.json")
    ctx, target = meta["context_indices"], meta["target_indices"]
    if (metric["context_indices"] != ctx or case["context"] != ctx or len(target) != 3
            or [f["frame_index"] for f in metric["frames"]] != target
            or (not original and case["target"] != target) or set(ctx).intersection(target)):
        raise ValueError(f"{scene} {kind} 评测帧与输入记录不符")
    if original and read(model / "predicted_c2w.json") != read(case_dir / "model/predicted_c2w.json"):
        raise ValueError(f"{scene} 外推组未使用相同相机预测")
    centres = list(map(centre, meta["context_c2w_normalized"]))
    frames = []
    for frame, pose in zip(metric["frames"], meta["target_c2w_normalized"], strict=True):
        i = frame["frame_index"]
        frames.append({
            "frame": i, "gap": min(abs(i - c) for c in ctx),
            "distance": min(math.dist(centre(pose), c) for c in centres),
            **{name: frame[name] for name in IMAGE[:4]},
        })
    return {
        "context": ctx, "target": target, "frames": frames, **avg(frames, IMAGE),
        "span": case["span_frames"], "angle": case["rotation_span_deg"],
        "translation": case["pose_translation_mean"], "rotation": case["pose_rotation_deg_mean"],
        "seconds": read(model / "inference_summary.json")["encoder_time_sec"],
        "triangles": read(model / "mesh" / f"{MESH}_stats.json")["output_triangles"],
        "mb": (model / "mesh" / f"{MESH}.ply").stat().st_size / 1e6,
        "total": case["total_frames"], "usable": case["usable_frames"],
    }


def validate(groups):
    for scene, rows in groups.items():
        if "original" in rows:
            row = rows["extrapolate"]
            if any(row["context"][0] <= t <= row["context"][-1] for t in row["target"]):
                raise ValueError(f"{scene} 外推帧落在输入范围内")
            continue
        short, wide, dense = (rows[k] for k in PAIRED)
        if not (short["target"] == wide["target"] == dense["target"]
                and set(wide["context"]) < set(dense["context"])
                and [len(rows[k]["context"]) for k in PAIRED] == [6, 6, 12]):
            raise ValueError(f"{scene} 配对条件不一致")
        for i in short["target"]:
            gts = [OUT / f"{scene}-{k}" / "model/mesh_render" / MESH / "gt" / f"{i:06d}.png" for k in PAIRED]
            if len({path.read_bytes() for path in gts}) != 1:
                raise ValueError(f"{scene} 目标 {i} 的三组真值图不一致")


def write_csv(rows):
    fields = ("type", "scene", "name", "group", "n", "context", "target") + NUMERIC
    with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["类别", "场景 ID", "场景名", "组别或差值", "场景数", "输入帧", "测试帧",
                         "PSNR (dB)", "SSIM", "LPIPS", "射线命中率", "到最近输入的帧距",
                         "到最近输入的归一化距离", "输入跨度 (帧)", "最大相对旋转 (度)",
                         "相机平移误差", "相机旋转误差 (度)", "原始编码耗时 (秒)", "三角形数", "PLY (MB)"])
        for row in rows:
            writer.writerow([row.get(k, "") for k in fields])


def image_cols(row):
    return (f"{row['psnr']:.2f} | {row['ssim']:.4f} | {row['lpips']:.4f} | "
            f"{row['coverage']:.2%} | {row['gap']:.1f} | {row['distance']:.3f}")


def main():
    spec = read(ROOT / "assets/repro_cases.json")
    labels = read(ROOT / "assets/repro_labels.json")
    paired, external = spec["paired"], spec["extrapolate"]
    groups = {s: {k: collect(s, k) for k in (PAIRED if s in paired else EXTERNAL)}
              for s in paired + external}
    validate(groups)
    means = {k: avg([rows[k] for rows in groups.values() if k in rows]) for k in LABEL}
    csv_rows = []
    for scene, rows in groups.items():
        for k, row in rows.items():
            description = dict(scene=scene, name=labels[scene], group=LABEL[k], n=1)
            csv_rows.append(dict(type="场景", **description, **row))
            for frame in row["frames"]:
                csv_rows.append(dict(type="单帧", **description, context=row["context"],
                                     target=frame["frame"], **frame))
    for k, row in means.items():
        csv_rows.append(dict(type="分组均值", group=LABEL[k], n=len(paired if k in PAIRED else external), **row))
    deltas = {}
    for a, b in [("wide", "short"), ("dense", "wide"), ("dense", "short"), ("extrapolate", "original")]:
        name = f"{LABEL[a]} - {LABEL[b]}"
        pairs = {s: diff(rows[a], rows[b]) for s, rows in groups.items() if a in rows}
        deltas[name] = avg(list(pairs.values()))
        for scene, values in pairs.items():
            csv_rows.append(dict(type="配对差值", group=name, n=1, scene=scene, name=labels[scene], **values))
        csv_rows.append(dict(type="配对均值", group=name, n=len(pairs), **deltas[name]))

    n = len(paired)
    drop = sum(groups[s]["wide"]["psnr"] < groups[s]["short"]["psnr"] for s in paired)
    gains = [groups[s]["dense"]["psnr"] - groups[s]["wide"]["psnr"] for s in paired]
    gap = min(f["gap"] for s in paired for r in groups[s].values() for f in r["frames"])
    lines = [
        "# TriSplat 长轨迹与范围外视角测试", "",
        f"{n} 个新场景中，拉宽 6 帧输入跨度后，有 {drop} 个场景的 PSNR 下降，"
        f"平均变化 {means['wide']['psnr'] - means['short']['psnr']:+.2f} dB。"
        f"沿长轨迹补到 12 帧后，{sum(g > 0 for g in gains)} 个场景改善，"
        f"平均变化 {statistics.fmean(gains):+.2f} dB，中位数 {statistics.median(gains):+.2f} dB。",
        f"另取 {len(external)} 个原有场景，保持网格不变，从输入范围内改到范围外渲染后，"
        f"PSNR 从 {means['original']['psnr']:.2f} 降至 {means['extrapolate']['psnr']:.2f} dB，"
        f"射线命中率从 {means['original']['coverage']:.2%} 变为 {means['extrapolate']['coverage']:.2%}。", "",
        "## 同一场景、同一组测试帧", "",
        "短跨度取轨迹中心前后各 36 帧，均匀选 6 帧。长跨度沿可用轨迹从头到尾均匀选 6 帧，"
        "12 帧组保留这 6 帧，依次在最大间隔中插入新帧。"
        "在短跨度范围内，合并三个条件的全部输入，取最大的三个空隙的中点作共同测试帧。"
        f"本次测试帧与任一输入至少相隔 {gap} 帧。分数先按场景内 3 帧平均，再对场景等权平均。", "",
    ]
    for s in spec["frame_limits"]:
        row = groups[s]["wide"]
        lines += [f"{labels[s]} `{s}` 原视频共 {row['total']} 帧，末尾变暗，"
                  f"三个条件都只使用前 {row['usable']} 帧（0 至 {row['usable'] - 1}）。", ""]
    lines += [
        "| 场景 | 测试帧 | 短 6 | 长 6 | 长 12 | 拉宽 ΔdB | 加帧 ΔdB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in paired:
        a, b, c = (groups[s][k]["psnr"] for k in PAIRED)
        lines.append(f"| {labels[s]} | {groups[s]['short']['target']} | {a:.2f} | {b:.2f} | {c:.2f} "
                     f"| {b-a:+.2f} | {c-b:+.2f} |")
    header = [
        "| 条件 | PSNR (dB) | SSIM | LPIPS | 命中率 | 最近帧距 | 最近归一化距离 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += ["", "## 图像与相机误差", ""] + header
    lines += [f"| {LABEL[k]} | {image_cols(row)} |" for k, row in means.items()]
    lines += ["", "| 配对差值 | PSNR (dB) | SSIM | LPIPS | 命中率 (百分点) | 平移误差 | 旋转误差 (度) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in deltas.items():
        lines.append(f"| {name} | {row['psnr']:+.2f} | {row['ssim']:+.4f} | {row['lpips']:+.4f} | "
                     f"{100 * row['coverage']:+.2f} | {row['translation']:+.4f} | {row['rotation']:+.3f} |")
    lines += [
        "", "| 条件 | 跨度 (帧) | 旋转跨度 (度) | 平移误差 | 旋转误差 (度) | 编码 (秒) | 三角形 | PLY (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in PAIRED:
        row = means[k]
        lines.append(f"| {LABEL[k]} | {row['span']:.1f} | {row['angle']:.2f} | {row['translation']:.4f} | "
                     f"{row['rotation']:.3f} | {row['seconds']:.2f} | {row['triangles']:,.0f} | {row['mb']:.1f} |")
    lines += [
        "", "## 同一网格的范围外测试", "",
        "从 6 个输入的首尾选择剩余视频更长的一端，沿该方向向外走剩余帧数的 10%、50%、100%。"
        "近、中、远按视频帧数定义。下表分数均为 PSNR (dB)。", "",
        "| 场景 | 原测试帧 | 外推帧 | 原均值 | 近 | 中 | 远 | 外推均值 | 差值 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in external:
        a, b = (groups[s][k] for k in EXTERNAL)
        by_frame = " | ".join(f"{frame['psnr']:.2f}" for frame in b["frames"])
        lines.append(f"| {labels[s]} | {a['target']} | {b['target']} | {a['psnr']:.2f} | {by_frame} | "
                     f"{b['psnr']:.2f} | {b['psnr'] - a['psnr']:+.2f} |")
    lines += ["", "范围内按原评测帧的先后顺序编号。只按场景配对，范围内外对应的图像不同。", ""] + header
    for i, position in enumerate(("近", "中", "远")):
        for k, label in zip(EXTERNAL, (f"范围内第 {i+1} 帧", f"外推{position}"), strict=True):
            row = avg([groups[s][k]["frames"][i] for s in external], IMAGE)
            lines.append(f"| {label} | {image_cols(row)} |")
            csv_rows.append(dict(type="帧位均值", group=label, n=len(external), **row))
    lines += [
        "", "## 读数与限制", "",
        "- 使用 224 × 224 RGB 和裁剪后的内参，模型自行预测相机。"
        "按真实测试相机渲染后处理网格，Open3D 最近命中、无光照、2 倍超采样、GaussianBlur 半径 0.75。"
        "PSNR 和 SSIM 越高越好，LPIPS 越低越好。射线命中只表明有面片遮挡，无法证明颜色或深度正确。",
        "- 每组将真实相机最大两两中心距归一化为 1，首帧作原点。"
        "在这个坐标系直接比较全部输入的预测和真实相机，包括首帧，不再拟合尺度或刚体变换。"
        "平移误差取相机中心欧氏距离的均值，旋转误差取相对旋转角均值，旋转跨度取真实输入两两旋转角最大值。"
        "最近帧距和最近归一化距离分别按帧索引和相机中心求最小值再平均，两者对应的输入可能不同。",
        "- 测试样本为人工挑选的 RE10K 视频。拉长轨迹也会改变视图重叠、遮挡、可见内容和到目标的距离。"
        "这些结果只反映当前样本的长轨迹与稀疏视角重建，无法估算公制场景大小或城市级建模能力。",
        "- 编码时间为 CPU 单次前向计时，不含模型加载、网格导出或渲染，可能受并行负载影响。"
        "范围外组沿用已有网格，CSV 记录原编码耗时。三角形数和文件大小均取后处理 PLY。", "",
        "逐场景数值、原始帧号、逐帧分数和配对差值见 [summary.csv](summary.csv)。", "",
    ]
    write_csv(csv_rows)
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main()
