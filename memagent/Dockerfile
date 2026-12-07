# syntax=docker/dockerfile:1
# Build the base target of the root Dockerfile first.
ARG BASE_IMAGE=neuron-rl-base:2.34
FROM ${BASE_IMAGE}
USER root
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
