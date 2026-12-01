#!/usr/bin/env bash
# Launch the MemAgent recipe on an exclusive trn2.48xlarge.
set -euo pipefail
: "${MEMAGENT_IMAGE:?Set MEMAGENT_IMAGE to the built MemAgent image}"
: "${MODEL_PATH:?Set MODEL_PATH to the prepared checkpoint directory}"
: "${DATA_PATH:?Set DATA_PATH to the prepared HotpotQA directory}"
: "${WORK_PATH:?Set WORK_PATH to a writable directory for runs and caches}"

# Say what is missing: a bare `test` under `set -e` would exit silently.
need() { compgen -G "$1" > /dev/null || { echo "Missing $1 - run prepare.sh first" >&2; exit 1; }; }
need "$MODEL_PATH/config.json"
need "$MODEL_PATH/*.safetensors"
need "$DATA_PATH/hotpotqa_train_32k.parquet"
need "$DATA_PATH/hotpotqa_dev.parquet"
mkdir -p "$WORK_PATH/runs" "$WORK_PATH/cache"

# Mount at the paths the image itself expects, so a stale image fails at its own name rather than
# downloading into an unmounted directory and losing it.
model_dst=$(docker run --rm --entrypoint printenv "$MEMAGENT_IMAGE" MODEL_DIR)
data_dst=$(docker run --rm --entrypoint printenv "$MEMAGENT_IMAGE" DATA_DIR)
run_name=$(python3 -c 'import uuid; print("memagent-" + uuid.uuid4().hex)')
echo "Training output: $WORK_PATH/runs/$run_name"

devices=(--device /dev/infiniband)
for idx in {0..15}; do devices+=(--device "/dev/neuron$idx"); done
secrets=()
[[ -n ${WANDB_API_KEY:-} ]] && secrets=(-e WANDB_API_KEY)
exec docker run --rm --init --network=host --shm-size=160g --ulimit memlock=-1:-1 "${devices[@]}" \
    --mount "type=bind,src=$(realpath "$MODEL_PATH"),dst=$model_dst,readonly" \
    --mount "type=bind,src=$(realpath "$DATA_PATH"),dst=$data_dst,readonly" \
    --mount "type=bind,src=$(realpath "$WORK_PATH/cache"),dst=/cache" \
    --mount "type=bind,src=$(realpath "$WORK_PATH/runs"),dst=/runs" \
    -e RUN_DIR="/runs/$run_name" "${secrets[@]}" "$MEMAGENT_IMAGE" \
    bash -ec 'mkdir -m 0755 "$RUN_DIR"; exec bash run_grpo.sh "$@"' -- "$@"
