#!/usr/bin/env bash
# Run the minimal TriSplat reproduction (prepare -> infer -> mesh export -> Open3D render)
# over all 20 official RE10K mesh-eval scenes. Requires the three test chunks
# 000000/000001/000002.torch under data/re10k/test/.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PY="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
CKPT="${CKPT:-checkpoints/re10k_trisplat.ckpt}"
EVAL_INDEX="${EVAL_INDEX:-assets/evaluation_index_re10k_mesh_6ctx.json}"
DEVICE="${DEVICE:-cpu}"
FORCE="${FORCE:-0}"
LOG_DIR="${LOG_DIR:-outputs/all20/logs}"
mkdir -p "${LOG_DIR}"

SCENES=$("${PY}" -c "import json; print(' '.join(json.load(open('assets/evaluation_index_re10k_mesh_6ctx.json')).keys()))")

total=0
done_n=0
for SCENE in ${SCENES}; do
  total=$((total + 1))
  CHUNK=$("${PY}" -c "import json,sys; idx=json.load(open('data/re10k/test/index.json')); print('data/re10k/test/'+idx[sys.argv[1]])" "${SCENE}")
  INPUT_DIR="outputs/repro_inputs/${SCENE}"
  OUT_DIR="outputs/custom_mesh/${SCENE}"
  MESH_PATH="${OUT_DIR}/mesh/DIRECT_triangle_mesh_post.ply"
  METRICS_PATH="${OUT_DIR}/mesh_render/DIRECT_triangle_mesh_post/metrics.json"
  LOG="${LOG_DIR}/${SCENE}.log"

  if [[ "${FORCE}" != "1" && -s "${METRICS_PATH}" && -s "${MESH_PATH}" ]]; then
    echo "[skip] ${SCENE} (already done)"
    done_n=$((done_n + 1))
    continue
  fi

  echo "[run ] ${SCENE}  chunk=${CHUNK##*/}"
  {
    echo "=== ${SCENE} (${CHUNK}) ==="
    "${PY}" scripts/repro/prepare_re10k_scene.py \
      --chunk "${CHUNK}" \
      --scene "${SCENE}" \
      --eval-index "${EVAL_INDEX}" \
      --out-dir "${INPUT_DIR}" || exit 1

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
      --force || exit 1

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
      --supersample 2 || exit 1
  } > "${LOG}" 2>&1

  if [[ -s "${METRICS_PATH}" && -s "${MESH_PATH}" ]]; then
    done_n=$((done_n + 1))
    echo "[ ok ] ${SCENE}"
  else
    echo "[fail] ${SCENE}  (see ${LOG})"
  fi
done

echo "Completed ${done_n}/${total} scenes."
[[ "${done_n}" == "${total}" ]]
