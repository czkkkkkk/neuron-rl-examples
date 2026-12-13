model=Qwen3.8-27B
recipe=c4_2k
runtime=trn2_1node
options "$@"
[[ $model == Qwen3.8-27B ]] || { echo "The C4 sweep supports Qwen3.8-27B" >&2; exit 2; }
recipe=$(selection recipes "$recipe")
runtime=$(selection runtime "$runtime")
image=${IMAGE:-$USER-rl:single_turn-perf-training-trn2}
model_path=$(realpath -m "${MODEL_PATH:-$storage/data/$model}")
TORCHTITAN_DIR=$(realpath -m "${TORCHTITAN_DIR:-$root/../torchtitan-neuron}")
data_path=$TORCHTITAN_DIR
