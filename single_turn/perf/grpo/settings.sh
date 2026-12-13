# Sourced by this experiment's host entry points.
model=Qwen3-8B
recipe=
runtime=
options "$@"
case "$model" in
    Qwen3-8B) ;;
    *) echo "Unsupported model: $model" >&2; exit 2 ;;
esac
recipe=$(selection recipes "${recipe:-gsm8k_2k}")
runtime=$(selection runtime "${runtime:-trn2_1node}")
image=${IMAGE:-${VERL_DEV_IMAGE:-$USER-rl:single_turn-perf-grpo-trn2}}
model_path=$(realpath -m "${MODEL_PATH:-$storage/data/$model}")
data_path=$(realpath -m "${DATA_PATH:-$storage/data/gsm8k}")
