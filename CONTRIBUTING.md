# Contributing

This guide describes how to contribute to the repositories behind RL on AWS
Neuron and how changes move from our development branches to upstream.

## Repositories at a glance

| Repository | Development repo and branch (raise PRs here) | Upstream target |
| --- | --- | --- |
| verl-hardware-plugin | [`amazon-contributing/upstream-to-verl-hardware-plugin`](https://github.com/amazon-contributing/upstream-to-verl-hardware-plugin), branch `neuron-staging` | [`verl-project/verl-hardware-plugin`](https://github.com/verl-project/verl-hardware-plugin) |
| neuron-rl-examples (this repo) | [`czkkkkkk/neuron-rl-examples`](https://github.com/czkkkkkk/neuron-rl-examples), branch `main` | None |
| torchtitan-neuron | [`czkkkkkk/torchtitan-neuron`](https://github.com/czkkkkkk/torchtitan-neuron), branch `staging-2.34` | See [torchtitan-neuron](#torchtitan-neuron) |
| vllm-neuron | [`czkkkkkk/vllm-neuron`](https://github.com/czkkkkkk/vllm-neuron), branch `staging-2.34` | To be aligned with the vllm-neuron team |

The `staging-2.34` branches track the Neuron SDK 2.34 release that the shared
[Docker environment](docker/README.md) uses. When we move to a new SDK, we cut
a new `staging-<sdk version>` branch (for example `staging-2.35`) and update
this guide and the Docker guide to point to it.

Docker Compose mounts sibling checkouts named `torchtitan-neuron`,
`vllm-neuron`, and `upstream-to-verl-hardware-plugin`. For other locations, select your worktrees using the
[source directory overrides](docker/README.md#2-select-the-source-checkouts).

## Development workflow

The workflow is the same for every repository. Substitute the repository and
base branch from the table above.

1. Clone the development repository and check out its base branch:
   `neuron-staging` (verl-hardware-plugin), `staging-2.34` (torchtitan-neuron,
   vllm-neuron), or `main` (neuron-rl-examples).
2. Create a feature branch from the base branch, for example
   `git switch -c <your-alias>/<short-topic> staging-2.34`.
3. Make your change, then test it in the development container with
   `docker compose exec trn2 bash`. Describe what you ran and the result in the PR.
   [Container setup](docker/README.md#4-develop-in-the-container)
4. Open a PR against the base branch of the development repository, not
   against `main` or any upstream repository.
5. Get a review, then merge.

PR expectations:

- Keep PRs small and focused on one change. Separate refactors from behavior
  changes.
- Do not commit credentials, tokens, internal hostnames, or customer data.
- Keep changes that could land upstream free of Neuron-internal references so
  they can be upstreamed as they are.
- Follow the formatting and lint rules of the repository you change.
- Use inclusive language: `primary`/`main` instead of `master`, `allowlist`/
  `denylist` instead of `whitelist`/`blacklist`.

## Upstream process

We do not upstream every change. Each month we hold an upstream review and
decide which features to upstream and to which repository. The developer who
owns the feature raises the upstream PRs.

For each feature selected:

1. Confirm the change is merged into the development branch and validated
   (accuracy and, where relevant, performance).
2. Create a branch from the **upstream target's** default branch, not from the
   staging branch.
3. Port the change to it. Squash and rewrite history so the PR contains only
   the selected feature, with no staging-only or SDK-specific changes.
4. Open the PR to the upstream repository and follow its contribution
   guidelines (tests, style, sign-off, and so on).
5. Address upstream review feedback. Where the change also lives on the
   staging branch, port the review fixes back so the two stay in sync.
6. After the upstream PR merges, record it. When the next Neuron SDK release
   is out, rebase the staging branch onto the upstream change as part of
   cutting the new `staging-<sdk version>` branch.

### verl-hardware-plugin

- Develop on the `neuron-staging` branch of
  `amazon-contributing/upstream-to-verl-hardware-plugin`.
- Upstream by raising PRs to `verl-project/verl-hardware-plugin`.
- Neuron-specific hardware support goes through the plugin system. Do not
  change OSS Verl core unless the change is needed for the plugin interface.

### torchtitan-neuron

- Develop on the `staging-2.34` branch of `czkkkkkk/torchtitan-neuron`.
- Upstream: the torchtitan-neuron team is migrating to a private GitHub
  repository. Until the migration finishes, raise upstream PRs to the
  `upstream_jul08` branch of the `NeuronTorchTitan` package on
  [code.amazon.com](https://code.amazon.com/packages/NeuronTorchTitan/trees/mainline).
  After the migration, raise PRs to the GitHub repository instead. Check with
  the torchtitan-neuron team for the current location before you open an
  upstream PR.

### vllm-neuron

- Develop on the `staging-2.34` branch of `czkkkkkk/vllm-neuron`.
- Upstream: the target repository and branch are to be aligned with the
  vllm-neuron team. Agree on the target with them before you open an
  upstream PR.

### neuron-rl-examples

This repository is our own and has no upstream. Raise PRs to `main`. Each
experiment owns its launch scripts, recipes, runtime configs and README under
its application. Share dataset preparation and scoring within the application.
Update the experiment's README and the table in the
top-level [README](README.md) when you add or change an example.

## CI

We maintain a private repository,
[`aws-neuron/verl-hardware-plugin-staging`](https://github.com/aws-neuron/verl-hardware-plugin-staging),
for nightly CI that validates the official `verl-hardware-plugin` on Neuron.
If an upstream change breaks the nightly run, fix it on the development branch
first and then raise the upstream PR.

We will also set up CI in this repository (`neuron-rl-examples`) on a dedicated
Trn2 node. It will run against the staging branches (`neuron-staging` for
verl-hardware-plugin and `staging-2.34` for torchtitan-neuron and vllm-neuron)
to catch performance and accuracy degradation during development, before a
change reaches upstream. This CI is planned and not yet in place.
