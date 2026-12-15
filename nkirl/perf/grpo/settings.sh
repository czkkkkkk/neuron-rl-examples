# Sourced by this experiment's host entry points.
model=Qwen3-32B
recipe=
runtime=
options "$@"
case "$model" in
    Qwen3-32B) runtime=${runtime:-trn2_8node} ;;
    Qwen3.8-27B) runtime=${runtime:-trn2_8node_27b} ;;
    *) echo "Unsupported model: $model" >&2; exit 2 ;;
esac
recipe=$(selection recipes "${recipe:-nkirl_16k}")
runtime=$(selection runtime "$runtime")
case "$model/$runtime" in
    Qwen3-32B/trn2_8node|Qwen3.8-27B/trn2_8node_27b) ;;
    *) echo "Select the runtime for $model" >&2; exit 2 ;;
esac
image=${IMAGE:-${VERL_DEV_IMAGE:-${USER:-$(id -un)}-rl:nkirl-perf-grpo-trn2}}
model_path=$(realpath -m "${MODEL_PATH:-$storage/data/$model}")
data_path=$(realpath -m "${DATA_PATH:-$storage/data/nkirl}")
