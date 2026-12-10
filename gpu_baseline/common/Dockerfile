# syntax=docker/dockerfile:1
# GPU baseline image shared by the Qwen3-8B and Qwen3.8-27B recipes: verl 0.9.1 with a TorchTitan actor and vLLM
# rollout on CUDA. Build from the repository root: docker build -f gpu_baseline/common/Dockerfile -t <tag> .
FROM vllm/vllm-openai@sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
RUN uv pip install --system --python python3 \
        'torch==2.13.0' 'vllm==0.29.0' 'transformers==5.10.4' 'verl==0.9.1' \
        'torchdata==0.11.0' 'tensordict==0.10.0' 'spmd-types==0.2.1' 'fla-core==0.6.0' \
        'TransferQueue==0.1.11' 'ray[default]==2.55.0' pyarrow tyro tensorboard

# The CUDA TorchTitan core with the Qwen3.8 text model, and the plugin's plain-PyTorch engine helpers (padding,
# export, snapshots). No Neuron package is installed.
RUN mkdir -p /opt/titan /opt/qwen && \
    curl -fsSL --retry 3 https://codeload.github.com/czkkkkkk/torchtitan-neuron/tar.gz/f7a0ca1e6999d9c08901535729f57b769a9f488d \
      | tar -xz --strip-components=1 -C /opt/titan && \
    curl -fsSL --retry 3 https://codeload.github.com/amazon-contributing/upstream-to-verl-hardware-plugin/tar.gz/cfbdcf0c7c52f0fd783d7e0e86fa80f549aed378 \
      | tar -xz --strip-components=4 -C /opt/qwen upstream-to-verl-hardware-plugin-cfbdcf0c7c52f0fd783d7e0e86fa80f549aed378/verl_hardware_plugin/accelerators/neuron/engines
ENV PYTHONPATH=/opt/gpu_baseline/common:/opt/qwen:/opt/titan UV_CACHE_DIR=/tmp/uv-cache
WORKDIR /opt/gpu_baseline
COPY gsm8k/prepare_gsm8k.py /opt/verl/examples/gsm8k/prepare_gsm8k.py
COPY gpu_baseline/common/*.py gpu_baseline/common/*.sh common/
COPY gpu_baseline/gsm8k/*.py gpu_baseline/gsm8k/*.sh gsm8k/
COPY gpu_baseline/gsm8k/config/*.yaml gsm8k/config/
RUN uv run --no-project python common/install_adapter.py && uv run --no-project python common/check.py
ENTRYPOINT []
CMD ["uv", "run", "--no-project", "python", "common/check.py"]
