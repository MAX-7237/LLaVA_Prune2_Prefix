#!/bin/bash

set -e

# =========================
# 基本设置
# =========================
SPLIT="mmbench_dev_cn_20231003"

MODEL_PATH="/data/users/airprofly/FastV/llava-v1.5-7b"
EXP_NAME="llava-v1.5-7b_prune2_prefix"

OLD_PATH="/data/users/Actor/DualHeadPruningActor/playground/data/eval/mmbench_cn"
NEW_PATH="/data/users/Actor/LLaVA_Prune2_Prefix/test_results/mmbench_cn"
QUESTION_FILE="${OLD_PATH}/${SPLIT}.tsv"
ANSWER_DIR="${NEW_PATH}/answers/${SPLIT}"
UPLOAD_DIR="${NEW_PATH}/answers_upload/${SPLIT}"
ANSWERS_FILE="${ANSWER_DIR}/${EXP_NAME}.jsonl"

# =========================
# 剪枝参数
# =========================
export CUDA_VISIBLE_DEVICES=3
export SYS_PROMPT_LEN=35
export IMAGE_TOKEN_LEN=576

# 从第几层开始，每经过一层剪一次
export PRUNE_START_LAYER=2
# 每层剪掉当前最前面的多少个视觉 token
export PRUNE_EACH_LAYER_K=50
# 最少保留多少视觉 token
export MIN_IMAGE_TOKEN_LEN=0

echo "=================================================="
echo "Running MMBench with prune2_prefix settings"
echo "MODEL_PATH=${MODEL_PATH}"
echo "SPLIT=${SPLIT}"
echo "SYS_PROMPT_LEN=${SYS_PROMPT_LEN}"
echo "IMAGE_TOKEN_LEN=${IMAGE_TOKEN_LEN}"
echo "PRUNE_START_LAYER=${PRUNE_START_LAYER}"
echo "PRUNE_EACH_LAYER_K=${PRUNE_EACH_LAYER_K}"
echo "MIN_IMAGE_TOKEN_LEN=${MIN_IMAGE_TOKEN_LEN}"
echo "ANSWERS_FILE=${ANSWERS_FILE}"
echo "=================================================="
mkdir -p "${ANSWER_DIR}"
mkdir -p "${UPLOAD_DIR}"

# python -m llava.eval.model_vqa_mmbench \
#     --model-path "${MODEL_PATH}" \
#     --question-file "${QUESTION_FILE}" \
#     --answers-file "${ANSWERS_FILE}" \
#     --single-pred-prompt \
#     --temperature 0 \
#     --conv-mode vicuna_v1

python scripts/convert_mmbench_for_submission.py \
    --annotation-file "${QUESTION_FILE}" \
    --result-dir "${ANSWER_DIR}" \
    --upload-dir "${UPLOAD_DIR}" \
    --experiment "${EXP_NAME}"
