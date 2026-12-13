# Shared Docker environment for RL on Neuron

The Trainium2 image installs the hardware plugin, TorchTitan-Neuron and
vLLM-Neuron from local checkouts. An experiment’s `prepare_env.sh` builds a
standalone image that includes those sources. For development, Docker Compose
builds the shared base and mounts the same checkouts at their editable install
paths.

## 1. Check the host and enter the repository

Running the Trainium examples requires a Linux Trainium2 host with Docker Compose 2.30 or later, Neuron driver
`2.32.6.0`, and EFA drivers/devices already installed. The image supplies userspace
libraries. You can build the image on a host without Neuron devices.

**Host:**

```bash
# Replace this with the location of your neuron-rl-examples checkout.
cd /path/to/neuron-rl-examples

docker info
docker compose version
cat /sys/module/neuron/version
ls -l /dev/neuron{0..15} /dev/infiniband
```

`docker info` must connect to the Docker daemon. The driver version should be
`2.32.6.0`, and the listed device paths must exist before starting the development
container. The recipe's hardware check enforces that driver version.

Use the repository root as the working directory for all following host commands.

## 2. Select the source checkouts

By default, both builds read the three directories next to this examples checkout.
For new clones, use the branches for Neuron SDK 2.34.

```bash
git clone -b neuron-staging https://github.com/amazon-contributing/upstream-to-verl-hardware-plugin.git ../upstream-to-verl-hardware-plugin
git clone -b staging-2.34 https://github.com/czkkkkkk/torchtitan-neuron.git ../torchtitan-neuron
git clone -b staging-2.34 https://github.com/czkkkkkk/vllm-neuron.git ../vllm-neuron
```

| Host directory | Environment override | Container path |
| --- | --- | --- |
| `../upstream-to-verl-hardware-plugin` | `VERL_DEV_PLUGIN_DIR` | `/opt/verl/sources/verl-hardware-plugin` |
| `../torchtitan-neuron` | `VERL_DEV_TORCHTITAN_DIR` | `/opt/verl/sources/torchtitan-neuron` |
| `../vllm-neuron` | `VERL_DEV_VLLM_DIR` | `/opt/verl/sources/vllm-neuron` |

Each directory can be a regular clone or a linked Git worktree. For worktrees in
other locations, export any of the overrides before building or starting Docker.

```bash
export VERL_DEV_PLUGIN_DIR=/path/to/plugin-worktree
export VERL_DEV_TORCHTITAN_DIR=/path/to/torchtitan-worktree
export VERL_DEV_VLLM_DIR=/path/to/vllm-worktree
```

The SDK 2.34 reference commits were `7b2642087eb7` (plugin), `98afedf24478`
(TorchTitan) and `3337166f7eed` (vLLM-Neuron). Builds include the selected
working files, including uncommitted source edits.

## 3. Build the shared base

From the examples root, use Docker Compose with BuildKit for the three named
build contexts. Choose your own image tag and project name on a shared host.

```bash
export BASE_IMAGE="$USER-rl:trn2-base"
export COMPOSE_PROJECT_NAME="$USER-neuron-rl"
docker compose build trn2
```

Leave `BASE_IMAGE` set to reuse this base in an experiment’s `prepare_env.sh`.
With `BASE_IMAGE` unset, the script builds from the selected checkouts and
records each Git commit and dirty status in
`/opt/verl/source-revisions.txt`. Compose builds label those inputs
`local-working-tree`. Rebuild the image to package subsequent source edits.

For a direct BuildKit build, pass the same three named contexts to Docker.

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.trn2 --target base \
  --build-context "upstream-to-verl-hardware-plugin=${VERL_DEV_PLUGIN_DIR:-../upstream-to-verl-hardware-plugin}" \
  --build-context "torchtitan-neuron=${VERL_DEV_TORCHTITAN_DIR:-../torchtitan-neuron}" \
  --build-context "vllm-neuron=${VERL_DEV_VLLM_DIR:-../vllm-neuron}" \
  -t "$BASE_IMAGE" .
```

The build checks the SDK packages, editable import paths and native compiler
libraries. The base includes Python 3.12.13, pinned RL dependencies, Neuron
runtime and collectives, EFA userspace libraries, CUDA stubs for NIXL, Git,
GitHub CLI and pytest. Ubuntu 26.04 supplies GLIBC 2.43 for TorchNeuron.

The CUDA baseline uses its own Dockerfile. CUDA execution requires the NVIDIA
Container Toolkit and a CUDA 13 compatible driver.

```bash
docker build -f docker/Dockerfile.gpu --target base -t "$USER-rl:gpu-base" .
```

### Python dependency compatibility

All roles use `/opt/verl/venv/bin/python`. The training and rollout processes
load their respective Neuron runtimes from that environment.

| Package in the image | Declared Transformers requirement |
| --- | --- |
| verl 0.9.1 | `>=5.5.3,!=5.6.0,<5.11` |
| vLLM 0.32.0 | `>=5.16.1,<5.20.0` |
| vLLM-Neuron 0.32.0.1.3.0 | `<5.18.0` |
| TorchTitan-Neuron 0.2.2+neuron.2 | No runtime Transformers constraint |

The verl and vLLM ranges do not overlap. The image deliberately installs
`transformers==5.17.0` with `--no-deps`, so a dependency checker will report a
conflict with verl. End-to-end GRPO runs completed on Trainium2 with dense
Qwen3-8B and Qwen3.8-27B at CP1 and CP2. Dense Qwen3-8B CP2 remains
experimental because two parameter gradients exceeded the CP1 comparison
tolerances. [Pinned packages](requirements.lock) · [Dense verification](../single_turn/perf/grpo/README.md)

## 4. Develop in the container

Compose mounts the examples checkout at `/workspace` and the three dependencies
at the paths in the table. Edits appear on the host and in new Python processes
inside the container. Data, caches and runs use writable host directories.
Create them as the host user before the first launch.

```bash
mkdir -p "${VERL_DEV_STORAGE:-.docker-data}"/{data,cache,runs}
```

**Git in linked worktrees.** To use Git inside a mounted linked worktree,
generate the Compose mounts for its Git metadata once after selecting the
checkouts. This handles absolute and relative `.git` pointers for all four
repositories. Repeat these commands when switching to a different set of
worktrees. Ordinary clones and standalone image builds can skip this step.

```bash
mkdir -p .docker-data
python3 docker/worktree_mounts.py > .docker-data/worktrees.json
export COMPOSE_FILE=compose.yaml:.docker-data/worktrees.json
```

Start the service and open a shell. Use a distinct `COMPOSE_PROJECT_NAME` for
each set of checkouts you want to run concurrently.

```bash
docker compose up -d --build trn2
docker compose exec trn2 bash
```

Inside the shell, the `ubuntu` user owns the virtual environment. Check the
actor and rollout runtimes on hardware and inspect the selected branches.

```bash
python /opt/verl/build/check_sdk.py both --hardware
for repo in /workspace /opt/verl/sources/*; do git -C "$repo" status -sb; done
```

The `trn2` development service and the `trn2-job` experiment service share one
full-node configuration in the root `compose.yaml`. Both expose all 16 Trainium2
devices (`/dev/neuron0` through `/dev/neuron15`) and EFA (`/dev/infiniband`),
with host networking, 160 GiB of shared memory and unlimited locked memory.
Each experiment’s runtime config sets its worker counts and parallelism.

A plain `docker compose up -d` starts the development service. The experiment
scripts select a service from the `jobs` profile and supply the built image,
mounts and command. After building the default GSM8K
smoke image, you can check it on CPU from the repository root:

```bash
docker compose run --rm cpu python /opt/verl/build/check_sdk.py both
```

Set `JOB_IMAGE` to check a different image. [Compose services](../compose.yaml) · [Experiments](../README.md#examples)

Run Git commands in the mounted repositories to commit changes. For GitHub
access, configure your Git author and run `gh auth login` and `gh auth setup-git`
inside the container. If package metadata or entry points change, rebuild the
image or refresh the editable installations in the container.

```bash
uv pip install --python "$VERL_NEURON_PYTHON" --no-deps --no-build-isolation \
  -e /opt/verl/sources/torchtitan-neuron \
  -e /opt/verl/sources/vllm-neuron \
  -e /opt/verl/sources/verl-hardware-plugin
```

Exit the shell to return to the host. `docker compose exec trn2 bash` opens
another shell. Use `docker compose stop` and `docker compose start` to preserve
packages and credentials added to the container. Use `docker compose up -d --build`
after changing the Dockerfile or installed dependencies.

| Persistent host directory | Container path |
| --- | --- |
| `.docker-data/data` | `/data` |
| `.docker-data/cache` | `/cache` |
| `.docker-data/runs` | `/runs` |

`VERL_DEV_STORAGE` selects another host storage directory for these mounts.
Keep the container paths stable because compiled graphs refer to NKI binaries
by absolute path. Start with a fresh compiler cache when changing SDK versions.
