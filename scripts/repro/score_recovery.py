"""Score fixed-budget MVSplat + ZPressor++ variants on held-out views."""

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.repro import run_stress as stress
from scripts.repro.render_zp_cpu import _compositor, _screen_splats


OUT = ROOT / "outputs"
REC = OUT / "recovery"
SIDE = stress.SIDE
BUDGET = 6 * SIDE**2
ALPHA = .9
ERROR = 20
METHODS = {"base": "原始基线", "wide": "原 6 帧作锚", "coverage": "相机覆盖选锚",
           "anchorcolor": "仅锚帧校色", "color": "全输入校色", "combined": "覆盖选锚 + 全输入校色",
           "widecolor": "原 6 帧作锚 + 全输入校色"}
PASS_BITS = {k: 1 << (i + 2) for i, k in enumerate(k for k in METHODS if k != "base")}
COLORS = np.array([[22, 184, 148], [239, 77, 80], [248, 181, 28], [110, 107, 236]], dtype="u1")


def folder(scene, key):
    if key == "base":
        return OUT / "zpressor" / f"{scene}-dense" / "mvsplat_cap6"
    return REC / scene / key


def read_pack(scene, key, meta):
    path = folder(scene, key)
    info = stress.read(path / "info.json")
    data = torch.load(path / "gaussians.pt", map_location="cpu", weights_only=True)
    poses = torch.tensor(meta["target_c2w_normalized"], dtype=torch.float32)
    poses[:, :3, 3] *= meta["pose_norm_scale"]
    k = torch.tensor(meta["target_intrinsics_normalized_cropped"], dtype=torch.float32)
    inputs, targets = meta["context_indices"], meta["target_indices"]
    if (len(inputs) != 12 or len(targets) != 3 or len(set(inputs + targets)) != 15
            or info["context_indices"] != inputs or info["target_indices"] != targets
            or info["pose"] != "dataset" or info["unit_scale"] != meta["pose_norm_scale"]
            or info["budget"] != 6 or info["gaussians"] != BUDGET
            or len(info["anchors"]) != 6 or len(set(info["anchors"])) != 6
            or not set(info["anchors"]) <= set(inputs) or not set(info.get("fit_indices", [])) <= set(inputs)
            or any(len(data[k]) != BUDGET for k in ("means", "covariances", "harmonics", "opacities"))
            or not torch.equal(data["target_c2w"], poses) or not torch.equal(data["target_k"], k)
            or data["near"] != 1 or data["far"] != 100):
        raise ValueError(f"Inconsistent budget, pose or images in {path}")
    return info, data


def render_layers(pack):
    # Same blend weights as the reference RGB pass, reused for inverse depth.
    means = pack["means"]
    cov = pack["covariances"]
    cov = cov.triu() + cov.triu(1).transpose(-1, -2)
    for pose, k in zip(pack["target_c2w"], pack["target_k"], strict=True):
        rows, ids = _screen_splats(means, cov, pack["harmonics"], pack["opacities"],
                                   pose, k, SIDE, return_ids=True)
        if not np.isfinite(rows).all():
            raise ValueError("Invalid projected splats")
        layer = np.zeros((SIDE, SIDE, 4), dtype="f4")
        layer[..., 3] = 1
        _compositor()(len(rows), SIDE, rows, layer)
        rgb = np.rint(layer[..., :3].clip(0, 1) * 255).astype("u1")
        zrow = pose.inverse()[2]
        z = (means[ids] @ zrow[:3] + zrow[3]).numpy()
        rows[:, 6] = 1
        rows[:, 7] = 1 / z
        rows[:, 8] = 0
        layer[..., :3] = 0
        layer[..., 3] = 1
        _compositor()(len(rows), SIDE, rows, layer)
        alpha = layer[..., 0]
        depth = alpha / np.maximum(layer[..., 1], 1e-8)
        yield rgb, alpha, depth


def diagnostics(rgb, gt, alpha, depth):
    mae = np.abs(rgb.astype("f4") - gt).mean(-1)
    err = cv2.blur(mae, (3, 3))
    return {"mae": mae, "error": err, "alpha": alpha, "depth": depth,
            "bad": (err > ERROR) | (alpha < ALPHA)}


def depth_conflict(depth, estimate):
    return (depth > 1.25 * estimate) | (estimate > 1.25 * depth)


def classify(base, evidence):
    bad = base["bad"]
    seen = evidence["count"] >= 2
    conflict = depth_conflict(base["depth"], evidence["depth"]) & (base["alpha"] >= ALPHA)
    return np.select([~bad, ~seen, conflict], [0, 3, 1], default=2).astype("u1")


def count(mask):
    return int(np.count_nonzero(mask))


def region_score(diag, labels, holes, evidence):
    good = ~diag["bad"]
    seen = (labels == 1) | (labels == 2)
    filled = (diag["alpha"] >= ALPHA) & holes & seen
    consistent = ~depth_conflict(diag["depth"], evidence["depth"])
    subsets = [labels == i for i in range(4)]
    return dict(fixed=count(good & seen), broken=count(~good & subsets[0]),
                fixedByClass=[count(good & mask) for mask in subsets],
                holeFixed=count(filled), holeGood=count(filled & good),
                holeConsistent=count(filled & good & consistent),
                fixedConsistent=count(seen & consistent & good),
                bad=count(~good), holes=count(diag["alpha"] < ALPHA),
                mae=[float(diag["mae"][mask].mean()) if mask.any() else None for mask in subsets])


def summarize_frame(scene, frame, meta, anchors, rows):
    dest = REC / scene
    with np.load(dest / f"evidence-{frame}.npz") as source:
        evidence = dict(source)
    if evidence["frames"].tolist() != meta["context_indices"] or evidence["target"] != frame:
        raise ValueError("Mismatched correspondence audit")
    base = rows["base"]
    labels = classify(base, evidence)
    holes = base["alpha"] < ALPHA
    bits = sum(1 << meta["context_indices"].index(f) for f in anchors)
    matching = evidence["count"]
    seen = (matching >= 2) & base["bad"]
    flags = matching | (holes.astype("u1") << 7)
    # One byte per pixel holds the two-bit baseline class and six post-fit pass flags.
    outcomes = labels.copy()
    for key, bit in PASS_BITS.items():
        outcomes[~rows[key]["bad"]] |= bit
    binary = np.concatenate([outcomes[..., None], flags[..., None],
                             evidence["points"].reshape(SIDE, SIDE, 6)], axis=-1)
    binary.tofile(dest / f"{frame}.bin")
    Image.fromarray(COLORS[labels]).save(dest / f"{frame}-regions.png")
    nonanchor = seen & ((evidence["bits"] & bits) == 0)
    results = {key: {**v["scores"], **region_score(v, labels, holes, evidence),
                     "nonAnchorFixed": count(nonanchor & ~v["bad"]),
                     "nonAnchorHoleGood": count(nonanchor & holes & ~v["bad"]),
                     "newHoles": count(~holes & (v["alpha"] < ALPHA))}
               for key, v in rows.items()}
    sensitivity = []
    for error, opacity, views in ((20, .9, 1), (20, .9, 2), (20, .9, 3),
                                  (12, .9, 2), (30, .9, 2), (20, .8, 2), (20, .95, 2)):
        missing = (base["alpha"] < opacity) | (base["error"] > error)
        support = missing & (matching >= views)
        improved = (rows["combined"]["alpha"] >= opacity) & (rows["combined"]["error"] <= error)
        sensitivity.append([error, opacity, views, count(missing), count(support), count(improved & support)])
    hole_sensitivity = []
    for opacity in (.5, .8, .9, .95):
        mask = base["alpha"] < opacity
        hole_sensitivity.append([opacity, count(mask), *[count(mask & (matching >= v)) for v in (1, 2, 3)]])
    return dict(index=frame, counts=np.bincount(labels.flatten(), minlength=4).tolist(),
                supported=count(seen), nonAnchorOnly=count(nonanchor),
                wrong=count(base["bad"] & (evidence["wrong"] >= 2)),
                holes=dict(total=count(holes), supported=count(holes & seen), nonAnchor=count(holes & nonanchor)),
                runs=results, sensitivity=sensitivity, holeSensitivity=hole_sensitivity)


@torch.inference_mode()
def score_scene(scene, name):
    case = OUT / "stress" / f"{scene}-dense"
    meta = stress.read(case / "input/metadata.json")
    targets = meta["target_indices"]
    reference = case / "model/mesh_render" / stress.MESH / "gt"
    gt = []
    for frame in targets:
        with Image.open(reference / f"{frame:06d}.png") as image:
            gt.append(np.asarray(image.convert("RGB")))
    stacks = [{} for _ in targets]
    anchors = {}
    for key in METHODS:
        info, pack = read_pack(scene, key, meta)
        anchors[key] = info["anchors"]
        pred = []
        for i, (rgb, alpha, depth) in enumerate(render_layers(pack)):
            path = folder(scene, key) / f"{targets[i]:06d}.png"
            if key == "base":
                with Image.open(path) as old:
                    if not np.array_equal(rgb, np.asarray(old)):
                        raise ValueError(f"Baseline changed: {path}")
            else:
                Image.fromarray(rgb).save(path)
            pred.append(rgb)
            stacks[i][key] = diagnostics(rgb, gt[i], alpha, depth)
        metrics = stress.renderer.compute_image_metrics(gt, pred, torch.device("cpu"))
        for i, stack in enumerate(stacks):
            stack[key]["scores"] = {name: float(values[i]) for name, values in metrics.items()}
        del pack
    frames = [summarize_frame(scene, f, meta, anchors["base"], stack)
              for f, stack in zip(targets, stacks, strict=True)]
    row = dict(id=scene, name=name, inputs=meta["context_indices"], anchors=anchors, frames=frames)
    stress.save(REC / scene / "scores.json", row)
    print(scene, name, [round(np.mean([f["runs"][k]["psnr"] for f in frames]).item(), 3)
                        for k in METHODS], "masks", np.sum([f["counts"] for f in frames], axis=0), flush=True)


def percentage(a, b):
    return f"{100 * a / b:.2f}%" if b else "n/a"


def report(paired):
    scenes = [stress.read(REC / scene / "scores.json") for scene in paired]
    frames = [f for s in scenes for f in s["frames"]]
    report = dict(scenes=scenes, methods=METHODS, passBits=PASS_BITS, budget=BUDGET, alpha=ALPHA, error=ERROR)
    stress.save(REC / "recovery.json", report)
    with (REC / "frames.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["scene", "frame", "run", "psnr", "ssim", "lpips", "reliable", "conflict",
                         "candidate", "unknown", "supported", "fixed", "broken", "holes", "supported_holes",
                         "filled", "filled_good", "good_consistent", "nonanchor_only",
                         "nonanchor_fixed", "new_holes", "remaining_holes", "filled_good_consistent",
                         "nonanchor_holes", "nonanchor_holes_good"])
        for s in scenes:
            for f in s["frames"]:
                for key, r in f["runs"].items():
                    writer.writerow([s["id"], f["index"], key, r["psnr"], r["ssim"], r["lpips"],
                                     *f["counts"], f["supported"], r["fixed"], r["broken"], f["holes"]["total"],
                                     f["holes"]["supported"], r["holeFixed"], r["holeGood"],
                                     r["fixedConsistent"], f["nonAnchorOnly"], r["nonAnchorFixed"],
                                     r["newHoles"], r["holes"], r["holeConsistent"],
                                     f["holes"]["nonAnchor"], r["nonAnchorHoleGood"]])
    masks = np.sum([f["counts"] for f in frames], axis=0)
    bad = masks[1:].sum()
    seen = masks[1:3].sum()
    holes = sum(f["holes"]["total"] for f in frames)
    supported_holes = sum(f["holes"]["supported"] for f in frames)
    lines = ["# Missing Does Not Mean Unseen · RE10K 固定预算消融", "",
             f"7 个场景，各 12 张输入，6 个锚帧，{BUDGET:,} 个高斯。21 张测试图仅用于评分与事后匹配。",
             f"基线的可靠、深度冲突、可恢复候选和证据不足像素数依次为 {masks.tolist()}。",
             f"问题像素中有 {seen:,}/{bad:,} ({percentage(seen, bad)}) 获得至少两个输入支持。"
             f"其中 {sum(f['nonAnchorOnly'] for f in frames):,} 仅在非锚帧通过匹配。",
             f"输入相机循环错开 6 位后仍通过的比例为 {percentage(sum(f['wrong'] for f in frames), bad)}。",
             f"单看低覆盖，{supported_holes:,}/{holes:,} ({percentage(supported_holes, holes)}) 有支持，"
             f"其中 {sum(f['holes']['nonAnchor'] for f in frames):,} 个仅有非锚帧支持。", "",
             "|实验|PSNR|SSIM|LPIPS|有支持转好|同时深度一致|原可靠转差|有支持空洞覆盖达标|同时外观达标|",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, name in METHODS.items():
        rows = [f["runs"][key] for f in frames]
        means = [np.mean([r[m] for r in rows]) for m in ("psnr", "ssim", "lpips")]
        rates = [percentage(sum(r[m] for r in rows), d) for m, d in
                 zip(("fixed", "fixedConsistent", "broken", "holeFixed", "holeGood"),
                     (seen, seen, masks[0], supported_holes, supported_holes), strict=True)]
        lines.append(f"|{name}|{means[0]:.3f}|{means[1]:.4f}|{means[2]:.4f}|" + "|".join(rates) + "|")
    lines.extend(["", "|实验|有支持空洞覆盖达标|同时外观达标|再加深度达标|新增空洞|全图剩余空洞|仅非锚帧支持的空洞覆盖及外观达标|",
                  "|---|---|---|---|---|---|---|"])
    for key, name in METHODS.items():
        counts = [sum(f["runs"][key][m] for f in frames)
                  for m in ("holeFixed", "holeGood", "holeConsistent", "newHoles", "holes", "nonAnchorHoleGood")]
        lines.append(f"|{name}|" + "|".join(map(str, counts)) + "|")
    lines.extend(["", "|覆盖阈值|低覆盖像素|至少 1 帧|至少 2 帧|至少 3 帧|",
                  "|---|---|---|---|---|"])
    for variants in zip(*(f["holeSensitivity"] for f in frames), strict=True):
        n, *matches = np.sum([v[1:] for v in variants], axis=0)
        lines.append(f"|{variants[0][0]}|{n}|" + "|".join(percentage(m, n) for m in matches) + "|")
    lines.extend(["", "|场景|问题像素|有支持|基线 dB|覆盖选锚+校色 dB|该组转好 / 有支持|原 6 帧作锚+校色 dB|该组转好 / 有支持|",
                  "|---|---|---|---|---|---|---|---|"])
    for scene in scenes:
        fs = scene["frames"]
        b = sum(sum(f["counts"][1:]) for f in fs)
        n = sum(f["supported"] for f in fs)
        scores = [np.mean([f["runs"][k]["psnr"] for f in fs]) for k in ("base", "combined", "widecolor")]
        fixed = [sum(f["runs"][k]["fixed"] for f in fs) for k in ("combined", "widecolor")]
        lines.append(f"|{scene['name']}|{b}|{n} ({percentage(n, b)})|{scores[0]:.2f}|{scores[1]:.2f}|"
                     f"{percentage(fixed[0], n)}|{scores[2]:.2f}|{percentage(fixed[1], n)}|")
    lines.extend(["", "|RGB 误差阈值|覆盖阈值|最少匹配视图|问题像素|有支持占比|覆盖选锚+校色转好率|",
                  "|---|---|---|---|---|---|"])
    for variants in zip(*(f["sensitivity"] for f in frames), strict=True):
        err, alpha, views = variants[0][:3]
        n, s, r = np.sum([v[3:] for v in variants], axis=0)
        lines.append(f"|{err}|{alpha}|{views}|{n}|{percentage(s, n)}|{percentage(r, s)}|")
    lines.extend(["", "各像素指标按测试图像素合并。PSNR、SSIM、LPIPS 为逐图等权均值。",
                  "匹配来自独立测试照片与输入图的双向光流和多视图三角化。无深度真值，"
                  "未通过可能源于低纹理、远景、姿态或光流误差。区域定义及控制见 scripts/repro/RECOVERY.md。"])
    (REC / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    paired = stress.read(ROOT / "assets/repro_cases.json")["paired"]
    labels = stress.read(ROOT / "assets/repro_labels.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", choices=paired, default=paired)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(5)
    if not args.report_only:
        for scene in args.scene:
            score_scene(scene, labels[scene])
    if args.report_only or len(set(args.scene)) == len(paired):
        report(paired)
