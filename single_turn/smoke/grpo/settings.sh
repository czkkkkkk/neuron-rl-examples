# Sourced by this experiment's host entry points.
model=Qwen3-0.6B
recipe=
runtime=
options "$@"
case "$model" in
    Qwen3-0.6B|Qwen3.8-27B) ;;
    *) echo "Unsupported model: $model" >&2; exit 2 ;;
esac
if [[ $model == Qwen3.8-27B ]]; then
    recipe=${recipe:-gsm8k_512}
    runtime=${runtime:-trn2_1node_27b}
fi
recipe=$(selection recipes "${recipe:-gsm8k_1k}")
runtime=$(selection runtime "${runtime:-trn2_1node}")
case "$model:$runtime" in
    Qwen3-0.6B:trn2_1node_27b|Qwen3.8-27B:trn2_1node)
        echo "Runtime $runtime does not match $model" >&2; exit 2 ;;
esac
image=${IMAGE:-${VERL_DEV_IMAGE:-$USER-rl:single_turn-smoke-grpo-trn2}}
model_path=$(realpath -m "${MODEL_PATH:-$storage/data/$model}")
data_path=$(realpath -m "${DATA_PATH:-$storage/data/gsm8k}")
