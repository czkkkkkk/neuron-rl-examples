# Environment for every process of an RL run (Ray head, Ray workers, the trainer). It is the environment the
# plugin's scripts/accelerators/neuron/run_neuron.sh sets; that script starts its own single-node Ray, so a
# multi-node run sources this instead and joins a cluster started with ray_node.sh.
export VERL_PLATFORM=aws TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=""
export NEURON_RT_MAP_HBM=1 NEURON_RT_ENABLE_P2P=0 FI_EFA_ENABLE_SHM_TRANSFER=0
export NEURON_LOGICAL_NC_CONFIG=${NEURON_LOGICAL_NC_CONFIG:-2}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export VERL_NEURON_PROCESS_ROLE=controller
export NKI_COMPILE_CACHE_URL=${NKI_COMPILE_CACHE_URL:-/cache/nki}
export LD_LIBRARY_PATH="$(dirname "$VERL_NEURON_PYTHON")/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 VERL_LOGGING_LEVEL=INFO
export TORCH_CACHING_PRECOMPILE=0 VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
export TORCH_NEURONX_NEFF_CACHE_DIR=/cache/neff TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=/cache/neff_local
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=7200
# A device OOM then prints the runtime's per-HBM usage table
export NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1
# Rollout graphs persist in the shared cache, so a second run of a profile skips compilation
export NEURON_COMPILE_CACHE_URL=${NEURON_COMPILE_CACHE_URL:-/cache/neuron-compile-cache/rl}
