"""Connect released CUDA verl to the pinned Qwen text actor; no Neuron runtime is used.

Supports the Qwen3.8-27B text decoder and dense Qwen3 (Qwen3-8B). The learning-rate schedule follows verl's
total_training_steps (as on Neuron) and the padded width is the engine's max_seq_len.
"""

from pathlib import Path
from functools import partial
from unittest.mock import patch


def install(m):
    import torch
    from torch.distributed.tensor import DTensor
    from torchtitan.models import qwen3_5
    from torchtitan.components.loss import _LossParallelCrossEntropy as CE
    from engines.batch import padded_inputs
    from engines.qwen_export import QwenTextExport
    from engines.snapshots import save_model_parts, restore_model_parts

    C = m.TorchTitanEngineWithLMHead
    old_init = C.__init__

    def init(self, model_config, engine_config, optimizer_config, checkpoint_config):
        config = model_config.hf_config
        hybrid = getattr(config, "model_type", None) == "qwen3_5"
        if hybrid:
            assert (
                config.text_config.model_type == "qwen3_5_text"
                and config.text_config.num_hidden_layers == 64
            )
        else:
            assert config.model_type == "qwen3", config.model_type
        self._ws1_hybrid = hybrid
        self._ws1_width = int(engine_config.max_seq_len)
        core = qwen3_5.model_registry

        def text(flavor, *, attn_backend):
            s = core(flavor, attn_backend="sdpa")
            s.model.vision_encoder = None
            return s

        # Match the public Neuron engine's translation of verl's optimizer fields.
        # Otherwise TorchTitan's default 10,000-step decay silently overrides the three-step run.
        native_train = m.TrainingConfig

        def training(*args, **kwargs):
            if optimizer_config is not None:
                kwargs["max_norm"] = optimizer_config.clip_grad
                assert optimizer_config.total_training_steps > 0
                kwargs["steps"] = optimizer_config.total_training_steps
            return native_train(*args, **kwargs)

        from contextlib import ExitStack

        stack = ExitStack()
        if hybrid:
            stack.enter_context(patch.object(m, "derive_torchtitan_name_and_flavor", return_value=("qwen3_5", "27B")))
            stack.enter_context(patch.object(qwen3_5, "model_registry", text))
        else:
            # forward_step feeds padded rows without masks (causal SDPA), as on the hybrid path; verl's config only
            # admits flex/varlen, whose attention requires a BlockMask / varlen metadata.
            from torchtitan.models import qwen3

            dense = qwen3.model_registry
            stack.enter_context(patch.object(qwen3, "model_registry", lambda flavor, **_: dense(flavor, attn_backend="sdpa")))
        with stack, patch.object(
            m,
            "ParallelismConfig",
            partial(m.ParallelismConfig, enable_sequence_parallel=False),
        ), patch.object(m, "TrainingConfig", training), patch.object(
            m.OptimizersContainer,
            "Config",
            partial(m.OptimizersContainer.Config, implementation="for-loop"),
        ):
            old_init(
                self, model_config, engine_config, optimizer_config, checkpoint_config
            )
        from verl.experimental.separation.engine_workers import DetachActorWorker

        base = DetachActorWorker._get_strategy_handlers
        if not getattr(base, "q38", False):

            def handle(w):
                if w.config.actor.strategy == "torchtitan":
                    return save_model_parts, restore_model_parts
                return base(w)

            handle.q38 = True
            DetachActorWorker._get_strategy_handlers = handle

    def forward(self, micro_batch, loss_function, forward_only):
        # Public padding/token-statistics path, running CUDA FLA/NCCL in the model itself.
        tu = m.tu
        ids = micro_batch["input_ids"].cpu()
        pad = tu.get_non_tensor_data(micro_batch, "pad_token_id", None)
        if pad is None:
            pad = 248044 if self._ws1_hybrid else 151643
        x, pos, labels, offsets = padded_inputs(ids, self._ws1_width, int(pad))
        device = self.trainer.device
        x, pos, labels = (t.to(device) for t in (x, pos, labels))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = self.module[0](x, positions=pos, attention_masks=None)
            assert isinstance(y, DTensor) and y.placements[0].dim % 3 == 2
            temp = micro_batch["temperature"]
            temp = (
                temp
                if not isinstance(temp, torch.Tensor)
                else temp.to(device).reshape(-1, 1, 1)
            )
            logits = y.to_local().float() / temp
            probs = -CE.apply(
                logits, labels, y.device_mesh.get_group(), y.shape[-1], "none"
            ).reshape(labels.shape)
            from engines.batch import host_jagged

            out = {"log_probs": host_jagged(probs, offsets)}
            if tu.get_non_tensor_data(micro_batch, "calculate_entropy", False):
                from engines.tensor_parallel import _VocabularyEntropy

                out["entropy"] = host_jagged(
                    _VocabularyEntropy.apply(logits, y.device_mesh.get_group()), offsets
                )
            if loss_function is not None:
                loss, metrics = loss_function(
                    model_output=out,
                    data=micro_batch.cpu(),
                    dp_group=self.get_data_parallel_group(),
                )
            else:
                assert forward_only
                loss, metrics = torch.zeros(()), {}
        return loss, {
            "model_output": m.detach_tree(out),
            "loss": loss.detach().item(),
            "metrics": metrics,
        }

    def export(self, **kwargs):
        state = self.module[0].state_dict()
        if not self._ws1_hybrid:
            # Dense Qwen3: gather each full tensor, then the stock adapter's HF names (Qwen3ForCausalLM layout).
            def dense():
                full = {}
                for k, v in state.items():
                    t = v.detach().to(torch.bfloat16)
                    full[k] = t.full_tensor() if isinstance(t, DTensor) else t
                for name, t in self.checkpointer.sd_adapter.to_hf(full).items():
                    yield name, t.contiguous()

            return dense(), None
        e = QwenTextExport(state, self.checkpointer.sd_adapter)

        def tensors():
            # CUDA vLLM loads the full HF VLM; use the original language_model prefix.
            # Gather the three GDN shards independently before fusing to preserve global Q,K,V order.
            for name in sorted(e.sources):
                parts = []
                for k in e.sources[name]:
                    t = state[k].detach().to(torch.bfloat16)
                    if isinstance(t, DTensor):
                        t = t.full_tensor()
                    parts.append(t)
                target = (
                    "model.language_model." + name[6:]
                    if name.startswith("model.")
                    else name
                )
                yield (
                    target,
                    (parts[0] if len(parts) == 1 else torch.cat(parts)).contiguous(),
                )

        return tensors(), None

    def save(
        self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None, **kwargs
    ):
        assert not hdfs_path
        Path(local_path).mkdir(parents=True, exist_ok=True)
        self.checkpointer.folder = str(local_path)
        self.checkpointer.interval = 1
        self.trainer.step = global_step
        assert self.checkpointer.save(curr_step=global_step)
        torch.distributed.barrier()

    C.__init__ = init
    C.forward_step = forward
    C.get_per_tensor_param = export
    C.save_checkpoint = save
