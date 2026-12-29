#!/usr/bin/env python3
"""Aggregate the per-scene TriSplat mesh-render metrics (20 official RE10K scenes).

Reads:
  outputs/custom_mesh/<scene>/mesh_render/DIRECT_triangle_mesh_post/metrics.json
Writes:
  outputs/all20/summary.json   (machine readable, per-scene + overall stats)
  outputs/all20/summary.md     (markdown table)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBDIR = "DIRECT_triangle_mesh_post"


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def std(xs: list[float]) -> float:
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-index", type=Path, default=REPO_ROOT / "assets/evaluation_index_re10k_mesh_6ctx.json")
    parser.add_argument("--mesh-root", type=Path, default=REPO_ROOT / "outputs/custom_mesh")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/all20")
    args = parser.parse_args()

    scenes = list(json.loads(args.eval_index.read_text(encoding="utf-8")).keys())
    rows = []
    frames = []
    missing = []
    for scene in scenes:
        mpath = args.mesh_root / scene / "mesh_render" / SUBDIR / "metrics.json"
        if not mpath.exists():
            missing.append(scene)
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        rows.append(
            {
                "scene": scene,
                "psnr_mean": m["psnr_mean"],
                "ssim_mean": m["ssim_mean"],
                "lpips_mean": m["lpips_mean"],
                "coverage_mean": m.get("coverage_mean"),
                "num_frames": m["num_frames"],
                "frames": [
                    {
                        "frame_index": f["frame_index"],
                        "psnr": f["psnr"],
                        "ssim": f["ssim"],
                        "lpips": f["lpips"],
                        "coverage": f.get("coverage"),
                    }
                    for f in m["frames"]
                ],
            }
        )
        frames.extend(rows[-1]["frames"])

    import statistics

    psnr_frame = [f["psnr"] for f in frames]
    ssim_frame = [f["ssim"] for f in frames]
    lpips_frame = [f["lpips"] for f in frames]
    psnr_scene = [r["psnr_mean"] for r in rows]
    ssim_scene = [r["ssim_mean"] for r in rows]
    lpips_scene = [r["lpips_mean"] for r in rows]

    overall = {
        "num_required_scenes": len(scenes),
        "num_completed_scenes": len(rows),
        "num_target_frames": len(frames),
        "per_frame": {
            "psnr_mean": mean(psnr_frame),
            "psnr_std": std(psnr_frame),
            "ssim_mean": mean(ssim_frame),
            "ssim_std": std(ssim_frame),
            "lpips_mean": mean(lpips_frame),
            "lpips_std": std(lpips_frame),
            "psnr_median": statistics.median(psnr_frame),
            "ssim_median": statistics.median(ssim_frame),
            "lpips_median": statistics.median(lpips_frame),
        },
        "per_scene": {
            "psnr_mean": mean(psnr_scene),
            "psnr_std": std(psnr_scene),
            "ssim_mean": mean(ssim_scene),
            "ssim_std": std(ssim_scene),
            "lpips_mean": mean(lpips_scene),
            "lpips_std": std(lpips_scene),
        },
        "paper_table3_6view": {"psnr": 24.69, "ssim": 0.798, "lpips": 0.269},
        "missing_scenes": missing,
    }

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps({"overall": overall, "scenes": rows}, indent=2), encoding="utf-8"
    )

    lines = []
    lines.append("# TriSplat 官方 RE10K mesh-eval：20 场景复现指标")
    lines.append("")
    lines.append(f"- 完成场景：{len(rows)}/{len(scenes)}，目标帧总数：{len(frames)}")
    lines.append(
        f"- **帧级均值**：PSNR {mean(psnr_frame):.2f} ± {std(psnr_frame):.2f}，"
        f"SSIM {mean(ssim_frame):.4f} ± {std(ssim_frame):.4f}，"
        f"LPIPS {mean(lpips_frame):.4f} ± {std(lpips_frame):.4f}"
    )
    lines.append(
        f"- **场景级均值**：PSNR {mean(psnr_scene):.2f} ± {std(psnr_scene):.2f}，"
        f"SSIM {mean(ssim_scene):.4f} ± {std(ssim_scene):.4f}，"
        f"LPIPS {mean(lpips_scene):.4f} ± {std(lpips_scene):.4f}"
    )
    lines.append(
        "- 论文 Table 3（RE10K，6 视角，mesh rendering）：PSNR 24.69 / SSIM 0.798 / LPIPS 0.269"
    )
    if missing:
        lines.append(f"- 缺失场景：{', '.join(missing)}")
    lines.append("")
    lines.append("| # | scene | PSNR | SSIM | LPIPS | coverage |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for i, r in enumerate(rows, 1):
        cov = f"{r['coverage_mean']:.4f}" if r["coverage_mean"] is not None else "-"
        lines.append(
            f"| {i} | `{r['scene']}` | {r['psnr_mean']:.2f} | {r['ssim_mean']:.4f} | {r['lpips_mean']:.4f} | {cov} |"
        )
    covs = [r["coverage_mean"] for r in rows if r["coverage_mean"] is not None]
    if covs:
        lines.append(f"| | **mean** | **{mean(psnr_scene):.2f}** | **{mean(ssim_scene):.4f}** | **{mean(lpips_scene):.4f}** | **{mean(covs):.4f}** |")
    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    if missing:
        raise SystemExit(f"Missing scenes: {missing}")


if __name__ == "__main__":
    main()
