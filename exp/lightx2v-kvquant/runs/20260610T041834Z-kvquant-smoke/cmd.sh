#!/usr/bin/env bash
# lingbot-world-fast i2v + KIVI int4 KV-quant smoke run, single GPU.
# NOTE: /storage is FULL (quota) as of 2026-06-10 — all writes go to local /tmp.
set -u
lightx2v_path=/storage/jinyx5/repo/LightX2V
model_path=/storage/model_zoo/lingbot-world-fast
EXP=/tmp/lightx2v-kvquant

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH=${PYTHONPATH:-}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$EXP/tmp
export TRITON_CACHE_DIR=$EXP/triton_cache
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$EXP/outputs"
ulimit -n 65536

source ${lightx2v_path}/scripts/base/base.sh

exec ${lightx2v_path}/.venv/bin/python -m lightx2v.infer \
    --model_cls lingbot_world_fast \
    --task i2v \
    --model_path $model_path \
    --config_json $EXP/configs/lingbot_fast_i2v_kv_kiviquant_sdpa.json \
    --prompt "A serene lakeside scene with a lone tree standing in calm water, surrounded by distant snow-capped mountains under a bright blue sky with drifting white clouds — gentle ripples reflect the tree and sky, creating a tranquil, meditative atmosphere." \
    --negative_prompt "" \
    --image_path /storage/zhangjiangjie/tele_fuser/lingbot-world/examples/03/image.jpg \
    --action_path /storage/zhangjiangjie/tele_fuser/lingbot-world/examples/03/ \
    --save_result_path $EXP/outputs/lingbot_fast_kvquant_smoke.mp4
