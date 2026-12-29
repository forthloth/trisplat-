#!/usr/bin/env bash
# End-to-end single-scene reproduction of TriSplat on CPU (Apple Silicon friendly).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PY="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
SCENE="${SCENE:-5aca87f95a9412c6}"
CKPT="${CKPT:-checkpoints/re10k_trisplat.ckpt}"
CHUNK="${CHUNK:-data/re10k/test/000000.torch}"
EVAL_INDEX="${EVAL_INDEX:-assets/evaluation_index_re10k_mesh_6ctx_single.json}"
DEVICE="${DEVICE:-cpu}"

INPUT_DIR="outputs/repro_inputs/${SCENE}"
OUT_DIR="outputs/custom_mesh/${SCENE}"
REPORT_DIR="${REPORT_DIR:-outputs/repro_report}"
MESH_PATH="${OUT_DIR}/mesh/DIRECT_triangle_mesh_post.ply"
METRICS_PATH="${OUT_DIR}/mesh_render/DIRECT_triangle_mesh_post/metrics.json"

for path in "${PY}" "${CKPT}" "${CHUNK}" "${EVAL_INDEX}" "data/re10k/test/index.json"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required file: ${path}" >&2
    exit 1
  fi
done

echo "[1/4] Preparing cropped context views, intrinsics, and normalized GT cameras ..."
"${PY}" scripts/repro/prepare_re10k_scene.py \
  --chunk "${CHUNK}" \
  --scene "${SCENE}" \
  --eval-index "${EVAL_INDEX}" \
  --out-dir "${INPUT_DIR}"

echo "[2/4] Running TriSplat pose-free encoder and direct triangle-mesh export ..."
PYTHONPATH="${REPO_ROOT}" "${PY}" -u -m src.scripts.infer_custom_mesh \
  --image-dir "${INPUT_DIR}/images" \
  --ckpt "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --experiment trisplat_re10k_triangle_refiner_unet_10m_test \
  --num-views 6 \
  --view-indices 0,1,2,3,4,5 \
  --image-shape 224 224 \
  --intrinsics-json "${INPUT_DIR}/intrinsics.json" \
  --scene "${SCENE}" \
  --device "${DEVICE}" \
  --override model.encoder.triangle_adapter.triangle_scale_min=0.25 \
  --override model.encoder.triangle_adapter.triangle_scale_max=9.0 \
  --force

echo "[3/4] Rendering the exported mesh from GT target cameras (official Open3D script) ..."
"${PY}" -u scripts/eval/render_mesh_open3d.py \
  --data_root data/re10k \
  --split test \
  --test_output outputs/custom_mesh \
  --eval_index "${EVAL_INDEX}" \
  --scene "${SCENE}" \
  --mesh_path "${MESH_PATH}" \
  --frames target \
  --image_shape 224 224 \
  --orig_image_shape 360 640 \
  --pose_norm_method max_pairwise_d \
  --relative_pose \
  --save_gt \
  --write_metrics_json \
  --metric_device cpu \
  --shading none \
  --hit_mode nearest \
  --supersample 2 | tee outputs/render_mesh.log

echo "[4/4] Building comparison sheet and turntable ..."
"${PY}" scripts/repro/make_report.py \
  --input-dir "${INPUT_DIR}" \
  --scene-dir "${OUT_DIR}" \
  --metrics "${METRICS_PATH}" \
  --mesh "${MESH_PATH}" \
  --out-dir "${REPORT_DIR}"

echo "Done. Outputs:"
echo "  mesh:       ${MESH_PATH}"
echo "  metrics:    ${OUT_DIR}/mesh_render/DIRECT_triangle_mesh_post/metrics.json"
echo "  comparison: ${REPORT_DIR}/comparison.png"
echo "  turntable:  ${REPORT_DIR}/turntable.gif"
