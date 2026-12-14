#!/usr/bin/env bash
# Build the experiment image on this host (docker/Dockerfile.trn2 with swe_rebench/deps and deps/ applied).
# Multi-node runs need the same image on every node: build it on each, or push it to a registry they share.
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
build_image trn2
