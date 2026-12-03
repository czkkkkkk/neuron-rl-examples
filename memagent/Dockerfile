# syntax=docker/dockerfile:1
# Build the base target of the root Dockerfile first.
ARG BASE_IMAGE=neuron-rl-base:2.33
FROM ${BASE_IMAGE}
USER root
ARG TITAN_REV=f7a0ca1e6999d9c08901535729f57b769a9f488d
ARG VLLM_REV=330691a3545685c36d4edf62882c0de052dd3e4d
# Carries the actor's seq_buckets pad-width ladder and the NIXL control-store port fix.
ARG VERL_PLUGIN_REV=3a248edcf93c39a77e8e47b72322909f17985212
# uni-agent release v0.1.1
ARG UNI_AGENT_REV=1fd09f8d8efb66cc3404c688d80b87b4f8fef085
ENV UNI_AGENT_DIR=/opt/verl/sources/uni-agent
COPY memagent/install.sh /tmp/install-memagent.sh
RUN bash /tmp/install-memagent.sh && rm /tmp/install-memagent.sh
COPY --chown=ubuntu:ubuntu memagent/ /opt/verl/examples/memagent/
ENV MODEL_REVISION=b968826d9c46dd6066d109eabc6255188de91218 \
    MODEL_DIR=/data/Qwen3-8B DATA_DIR=/data/hotpotqa
USER ubuntu
WORKDIR /opt/verl/examples/memagent
RUN python check_sdk.py
CMD ["python", "check_sdk.py", "--hardware"]
