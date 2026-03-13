#!/bin/bash

# 使用方式:
#   bash mme.sh <MODEL_PATH> <ACTOR_CKPT>
# 示例:
#   bash mme.sh /data/users/Actor/CrossAttentionActor/1_results_datacleaned /data/users/Actor/CrossAttentionActor/1_results_datacleaned/actor_visualizations/actor_weights_step_13000.pt

MODEL_PATH=${1:-"/data/users/airprofly/FastV/llava-v1.5-7b"}
NEW_PATH="/data/users/Actor/LLaVA_Prune2_Prefix/test_results/mme"
OLD_PATH="/data/users/Actor/DualHeadPruningActor/playground/data/eval/MME"

# =========================
# 剪枝参数
# =========================
export CUDA_VISIBLE_DEVICES=2
export SYS_PROMPT_LEN=35
export IMAGE_TOKEN_LEN=576

#merge参数
export LAMBDA_PERCENT=0.5
export DENSITY_DN=0.5
export EPS=1e-8

mkdir -p $NEW_PATH/answers

python -m llava.eval.model_vqa_loader \
    --model-path ${MODEL_PATH} \
    --question-file ${OLD_PATH}/llava_mme.jsonl \
    --image-folder ${OLD_PATH}/MME_Benchmark_release_version \
    --answers-file $NEW_PATH/answers/llava-v1.5-7b.jsonl \
    --temperature 0 \
    --conv-mode vicuna_v1 
EXP_NAME="llava-v1.5-7b"
cd /data/users/Actor/DualHeadPruningActor/playground/data/eval/MME

python convert_answer_to_mme.py --experiment ${EXP_NAME} --result-file $NEW_PATH/answers/llava-v1.5-7b.jsonl

cd eval_tool

python calculation.py --results_dir answers/${EXP_NAME}
