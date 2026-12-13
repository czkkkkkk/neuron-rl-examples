#!/usr/bin/env bash
# Host helpers sourced by experiment scripts. Each caller launches its own task.
experiment=$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)
root=$(cd "$experiment/../../.." && pwd)
application=$(basename "$(dirname "$(dirname "$experiment")")")
location=${experiment#"$root/$application/"}
storage=${WORK_PATH:-${VERL_DEV_STORAGE:-$root/.docker-data}}
storage=$(realpath -m "$storage")
read -ra docker <<< "${DOCKER:-docker}"

# Replace this shell with a non-interactive Compose job. Render as the host user
# so DOCKER="sudo -n docker" also receives the selected image.
exec_job() {
    local config project="${COMPOSE_PROJECT_NAME:-neuron-rl}-jobs"
    config=$(JOB_IMAGE="$image" docker compose -p "$project" -f "$root/compose.yaml" --profile jobs config) || return 1
    exec "${docker[@]}" compose -p "$project" -f - run --rm --no-deps -T --interactive=false "$@" <<< "$config"
}

options() {
    extra=()
    run_dir=${RUN_DIR:-}
    wait_job=false
    while (($#)); do
        case "$1" in
            --model|--runtime|--recipe|--run-dir)
                if (($# < 2)); then echo "Missing value for $1" >&2; return 2; fi
                case "$1" in
                    --model) model=$2 ;;
                    --runtime) runtime=$2 ;;
                    --recipe) recipe=$2 ;;
                    --run-dir) run_dir=$2 ;;
                esac
                shift 2 ;;
            -h|--help)
                printf 'Usage: %s [--model NAME] [--recipe recipes/NAME.yaml] [--runtime runtime/NAME.yaml] [--run-dir DIR] [overrides ...]\n' "$0"
                exit 0 ;;
            --wait) wait_job=true; shift ;;
            --) shift; extra+=("$@"); break ;;
            *) extra+=("$1"); shift ;;
        esac
    done
}

# Translate an experiment-relative YAML path to a Hydra config group selection.
selection() {
    local group=$1 name=$2
    name=${name#"$experiment/"}
    name=${name#./}
    name=${name#"$group/"}
    name=${name%.yaml}
    if [[ $name == */* || ! -f "$experiment/$group/$name.yaml" ]]; then
        echo "Unknown $group selection: $name ($experiment)" >&2
        return 2
    fi
    printf '%s\n' "$name"
}

# Add a checkout to the build and record its host Git revision. Linked
# worktrees can resolve HEAD here even when their .git file points elsewhere.
add_source_context() {
    local name=$1 checkout=$2 revision_arg=$3 revision changes
    if [[ $checkout != /* ]]; then checkout=$root/$checkout; fi
    revision=$(git -C "$checkout" rev-parse HEAD) || return 1
    changes=$(git -C "$checkout" status --porcelain) || return 1
    if [[ -n $changes ]]; then revision+=-dirty; fi
    flags+=(--build-context "$name=$checkout" --build-arg "$revision_arg=$revision")
}

build_image() {
    local platform=$1
    shift
    local flags=("$@")
    if [[ $platform == trn2 ]]; then
        flags+=(--platform linux/amd64)
        if [[ -n ${BASE_IMAGE:-} && $BASE_IMAGE != base ]]; then
            flags+=(--build-arg "BASE_IMAGE=$BASE_IMAGE")
        else
            add_source_context upstream-to-verl-hardware-plugin "${VERL_DEV_PLUGIN_DIR:-../upstream-to-verl-hardware-plugin}" PLUGIN_REVISION
            add_source_context torchtitan-neuron "${VERL_DEV_TORCHTITAN_DIR:-../torchtitan-neuron}" TORCHTITAN_REVISION
            add_source_context vllm-neuron "${VERL_DEV_VLLM_DIR:-../vllm-neuron}" VLLM_NEURON_REVISION
        fi
    fi
    docker build "${flags[@]}" -f "$root/docker/Dockerfile.$platform" \
        --build-arg "APPLICATION=$application" --build-arg "EXPERIMENT=$location" -t "$image" "$root"
}

new_run() {
    if [[ -z $run_dir ]]; then
        mkdir -p "$storage/runs"
        run_dir=$(mktemp -d "$storage/runs/$application-${location//\//-}-XXXXXX")
    fi
    mkdir -p "$run_dir"
    run_dir=$(realpath "$run_dir")
    mkdir "$run_dir/metadata" || { echo "Select a fresh run directory: $run_dir" >&2; return 1; }
    printf '%s\n' "$model" > "$run_dir/metadata/model"
    printf '%s\n' "$recipe" > "$run_dir/metadata/recipe"
    printf '%s\n' "$runtime" > "$run_dir/metadata/runtime"
    printf '%s\n' "$image" > "$run_dir/metadata/image"
    local entry config_dir="/workspace/$application/$location"
    config_mounts=()
    if [[ -f "$experiment/config.yaml" ]]; then
        for entry in config.yaml recipes runtime; do
            config_mounts+=(-v "$experiment/$entry:$config_dir/$entry:ro")
        done
    fi
    local input path
    for input in model data; do
        if [[ $input == model ]]; then path=$model_path; else path=$data_path; fi
        printf '%s\n' "$path" > "$run_dir/metadata/$input-path"
        if [[ -s "$path/REVISION" ]]; then
            cp "$path/REVISION" "$run_dir/metadata/$input-revision"
        elif [[ -s "$path/.cache/huggingface/download/config.json.metadata" ]]; then
            head -1 "$path/.cache/huggingface/download/config.json.metadata" > "$run_dir/metadata/$input-revision"
        else
            echo "user-supplied (revision unavailable)" > "$run_dir/metadata/$input-revision"
        fi
    done
    echo "Run directory: $run_dir"
}

# Shared Docker mount layout for the single-node Neuron GRPO launchers.
neuron_run_mounts() {
    [[ -s "$model_path/config.json" && -s "$data_path/$1" && -s "$data_path/$2" ]] || {
        echo "Prepare the model and data with ./prepare_inputs.sh first" >&2; return 1;
    }
    new_run
    "${docker[@]}" image inspect --format '{{.Id}}' "$image" > "$run_dir/metadata/image-id"
    mkdir -p "$storage/cache"
    mounts=("${config_mounts[@]}" -v "$model_path:/model:ro" -v "$data_path:/inputs:ro"
            -v "$run_dir:/runs" -v "$storage/cache:/cache")
    config=("recipes=$recipe" "runtime=$runtime")
}
