# syntax=docker/dockerfile:1
# Build the base target of the root Dockerfile first.
ARG BASE_IMAGE=neuron-rl-base:2.34
FROM ${BASE_IMAGE}
COPY gsm8k/prepare_gsm8k.py /opt/verl/examples/gsm8k/prepare_gsm8k.py
COPY --chown=ubuntu:ubuntu qwen3_8/ /opt/verl/examples/qwen3_8/
ENV VLLM_USE_V2_MODEL_RUNNER=1 \
    MODEL_REVISION=37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    MODEL_DIR=/data/Qwen3.8-27B DATA_DIR=/data/gsm8k
USER ubuntu
WORKDIR /opt/verl/examples/qwen3_8
CMD ["python", "/opt/verl/build/check_sdk.py", "both", "--hardware"]
