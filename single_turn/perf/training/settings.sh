model=Qwen3.8-27B
recipe=c4_2k
runtime=trn2_1node
options "$@"
[[ $model == Qwen3.8-27B ]] || { echo "The C4 sweep supports Qwen3.8-27B" >&2; exit 2; }
recipe=$(selection recipes "$recipe")
runtime=$(selection runtime "$runtime")
image=${IMAGE:-$USER-rl:single_turn-perf-training-trn2}
model_path=$(realpath -m "${MODEL_PATH:-$storage/data/$model}")
if [[ -n ${TORCHTITAN_DIR:-} ]]; then
    VERL_DEV_TORCHTITAN_DIR=$(realpath -m "$TORCHTITAN_DIR")
fi
TORCHTITAN_DIR=$(cd "$root" && realpath -m "${VERL_DEV_TORCHTITAN_DIR:-../torchtitan-neuron}")
data_path=$TORCHTITAN_DIR
