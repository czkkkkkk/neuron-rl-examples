# Sourced by this experiment's host entry points: the default recipe and runtime of each model, and the image.
case "${model:-}" in
    Qwen3-32B) recipe=${recipe:-swe_rebench_16k} runtime=${runtime:-trn2_qwen3_32b} ;;
    Qwen3.8-27B) recipe=${recipe:-swe_rebench_64k} runtime=${runtime:-trn2_qwen38_27b} ;;
    "") ;;
    *) echo "Unsupported model: $model (Qwen3-32B or Qwen3.8-27B)" >&2; exit 2 ;;
esac
image=${IMAGE:-${VERL_DEV_IMAGE:-${USER:-neuron}-rl:swe_rebench-perf-grpo-trn2}}
