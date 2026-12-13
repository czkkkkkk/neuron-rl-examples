# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Benchmark instrumentation for every process of an NKIRL run, loaded through PYTHONPATH.

``run_profiled.sh`` puts this directory on PYTHONPATH, which the recipe forwards to every Ray worker. A
meta-path finder runs a patch right after each target module executes, so the recipe code stays
unchanged. With ``NKIRL_BENCH_TRACE_DIR`` unset, nothing is installed.
"""

import importlib.abc
import importlib.util
import os
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _reward_core(module):
    from nkirl_bench import call_trace

    call_trace.install_reward_core(module)


def _tool(module):
    from nkirl_bench import call_trace

    call_trace.install_tool(module)


def _llm_server(module):
    from nkirl_bench import call_trace

    call_trace.install_generation(module)


_PATCHES = {}
if os.environ.get("NKIRL_BENCH_TRACE_DIR"):
    _PATCHES.update(
        {
            "nkirl.reward.nki_reward_profiler_local": _reward_core,
            "nkirl.reward.nkirl_tool": _tool,
            "verl.workers.rollout.llm_server": _llm_server,
        }
    )


class _Loader(importlib.abc.Loader):
    def __init__(self, loader, patch):
        self._loader = loader
        self._patch = patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        try:
            self._patch(module)
        except Exception as error:  # noqa: BLE001 - instrumentation must never stop the run
            print(f"nki-rl benchmark: patching {module.__name__} failed: {error!r}", file=sys.stderr)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._busy = set()

    def find_spec(self, name, path, target=None):
        patch = _PATCHES.get(name)
        if patch is None or name in self._busy:
            return None
        self._busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self._busy.discard(name)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, patch)
        return spec


if _PATCHES:
    sys.meta_path.insert(0, _Finder())
