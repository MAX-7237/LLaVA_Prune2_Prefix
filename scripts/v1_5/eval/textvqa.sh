#!/bin/bash

# 使用方式:
#   bash textvqa.sh <MODEL_PATH> <ACTOR_CKPT>
# 示例:
#   bash textvqa.sh /data/users/Actor/CrossAttentionActor/1_results_datacleaned /data/users/Actor/CrossAttentionActor/1_results_datacleaned/actor_visualizations/actor_weights_step_13000.pt

MODEL_PATH=${1:-"/data/users/airprofly/FastV/llava-v1.5-7b"}
OLD_PATH="/data/users/Actor/DualHeadPruningActor/playground/data/eval/textvqa"
NEW_PATH="/data/users/Actor/LLaVA_Prune2_Prefix/test_results/textvqa"

# =========================
# 剪枝参数
# =========================
export CUDA_VISIBLE_DEVICES=1
export SYS_PROMPT_LEN=35
export IMAGE_TOKEN_LEN=576

# 从第几层开始，每经过一层剪一次
export PRUNE_START_LAYER=2
# 每层剪掉当前最前面的多少个视觉 token
export PRUNE_EACH_LAYER_K=50
# 最少保留多少视觉 token
export MIN_IMAGE_TOKEN_LEN=0

echo "=================================================="
echo "Running TextVQA with prune2_prefix settings"
echo "MODEL_PATH=${MODEL_PATH}"
echo "SYS_PROMPT_LEN=${SYS_PROMPT_LEN}"
echo "IMAGE_TOKEN_LEN=${IMAGE_TOKEN_LEN}"
echo "PRUNE_START_LAYER=${PRUNE_START_LAYER}"
echo "PRUNE_EACH_LAYER_K=${PRUNE_EACH_LAYER_K}"
echo "MIN_IMAGE_TOKEN_LEN=${MIN_IMAGE_TOKEN_LEN}"
echo "OLD_PATH=${OLD_PATH}"
echo "NEW_PATH=${NEW_PATH}"
echo "=================================================="
python -m llava.eval.model_vqa_loader \
    --model-path ${MODEL_PATH} \
    --question-file ${OLD_PATH}/llava_textvqa_val_v051_ocr.jsonl \
    --image-folder ${OLD_PATH}/train_images \
    --answers-file ${NEW_PATH}/answers/llava-v1.5-7b.jsonl \
    --temperature 0 \
    --conv-mode vicuna_v1

python -m llava.eval.eval_textvqa \
    --annotation-file ${OLD_PATH}/TextVQA_0.5.1_val.json \
    --result-file ${NEW_PATH}/answers/llava-v1.5-7b.jsonl
