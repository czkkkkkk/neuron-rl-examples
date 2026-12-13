# Sourced by this experiment's host entry points.
model=Qwen3-8B
recipe=
runtime=
options "$@"
case "$model" in
    Qwen3-8B|Qwen3.8-27B) ;;
    *) echo "Unsupported model: $model" >&2; exit 2 ;;
esac
if [[ $model == Qwen3.8-27B ]]; then runtime=${runtime:-gpu_2node}; fi
runtime=$(selection runtime "${runtime:-gpu_1node}")
if [[ $runtime == trn2_1node ]]; then recipe=${recipe:-gsm8k_staleness}; fi
recipe=$(selection recipes "${recipe:-gsm8k_4k}")
platform=gpu
image=${IMAGE:-${GPU_BASELINE_IMAGE:-$USER-rl:single_turn-acc-grpo-gpu}}
if [[ $runtime == trn2_1node ]]; then
    [[ $model == Qwen3-8B && $recipe == gsm8k_staleness ]] || { echo "The Trn2 study uses Qwen3-8B and gsm8k_staleness" >&2; exit 2; }
    platform=trn2
    image=${IMAGE:-${VERL_DEV_IMAGE:-$USER-rl:single_turn-acc-grpo-trn2}}
fi
model_path=$(realpath -m "${MODEL_PATH:-$storage/models/$model}")
stream=fixed
data_dir=gsm8k_4k
if [[ $recipe == gsm8k_staleness ]]; then stream=staleness; data_dir=gsm8k_staleness; fi
data_path=$(realpath -m "${DATA_PATH:-$storage/$data_dir}")
