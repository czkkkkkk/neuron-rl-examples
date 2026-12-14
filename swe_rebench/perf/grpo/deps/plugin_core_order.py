"""Add a ``tp4_cp16`` actor core order to the verl hardware plugin (applied by deps/install.sh at image build).

The plugin places actor ranks by ``VERL_NEURON_ACTOR_CORE_ORDER`` and supports only ``tp8_fsdp8``. With TP4 x CP16
on a 64-core node, the default order (rank r on core r) fails in the first backward pass's all-to-all. That is
the same failure ``single_turn/perf/training`` avoids by giving each CP group one row of the chip torus. ``tp4_cp16`` uses
that placement: rank ``cp * 4 + tp`` (TorchTitan's mesh order with one data-parallel shard) runs on core
``16 * tp + cp``.
"""

import sys
from pathlib import Path

path = Path(sys.argv[1]) / "verl_hardware_plugin" / "accelerators" / "neuron" / "runtime.py"
text = path.read_text()
old = """def actor_core(order, node_rank):
    if order != "tp8_fsdp8":
        raise ValueError(f"Unknown {ACTOR_CORE_ORDER}: {order!r} (supported: tp8_fsdp8)")
    if not 0 <= node_rank < CORES_PER_NODE:
        raise ValueError(f"Node rank {node_rank} is outside a {CORES_PER_NODE}-core node")
"""
new = """def actor_core(order, node_rank):
    if order not in ("tp8_fsdp8", "tp4_cp16"):
        raise ValueError(f"Unknown {ACTOR_CORE_ORDER}: {order!r} (supported: tp8_fsdp8, tp4_cp16)")
    if not 0 <= node_rank < CORES_PER_NODE:
        raise ValueError(f"Node rank {node_rank} is outside a {CORES_PER_NODE}-core node")
    if order == "tp4_cp16":  # each CP group on one torus row, as single_turn/perf/training places TP4 x CP16
        cp_rank, tp_rank = divmod(node_rank, 4)
        return 16 * tp_rank + cp_rank
"""
if new in text:
    sys.exit(0)
if text.count(old) != 1:
    sys.exit(f"{path}: unexpected actor_core; review the patch for this plugin revision")
path.write_text(text.replace(old, new))
print(f"patched {path}")
