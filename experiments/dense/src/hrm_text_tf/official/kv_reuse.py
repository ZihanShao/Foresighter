"""Native HRM cycles with explicit, differentiable reuse of whole KV banks.

Sources are one-based H-cycle indices. A writer owns one bank per L-pass/layer
and H-layer; readers use those same banks, including the current token. Only
writers allocate generation caches. Q, gate, residuals and MLP remain fresh.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import MethodType

import torch


@dataclass(frozen=True)
class CycleKVReuse:
    sources: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.sources, (list, tuple)) or not self.sources:
            raise ValueError("kv_reuse_cycle_sources must be a nonempty list")
        sources = tuple(self.sources)
        for cycle, source in enumerate(sources, 1):
            if type(source) is not int or not 1 <= source <= cycle:
                raise ValueError("KV source must be an earlier or current one-based cycle")
            if sources[source - 1] != source:
                raise ValueError("KV source must own a fresh bank; alias chains are unsupported")
        object.__setattr__(self, "sources", sources)

    @property
    def writers(self):
        return tuple(i for i, source in enumerate(self.sources, 1) if i == source)

    def validate_arch(self, config):
        if config.get("H_cycles", 2) != len(self.sources):
            raise ValueError("kv_reuse_cycle_sources must cover every H cycle")
        steps = len(self.sources) * (config.get("L_cycles", 3) + 1)
        if (config.get("bp_min_steps") != steps or config.get("bp_max_steps") != steps
                or config.get("bp_warmup_ratio") != 0):
            raise ValueError(f"KV reuse requires full BP{steps} with zero warmup")
        if config.get("attn_type") != "causal":
            raise ValueError("KV reuse requires causal attention")

    def receipt(self):
        return {"cycle_sources": list(self.sources), "scope": "all_layers_all_L_passes_and_H",
                "current_token": "reuse", "source_gradient": "attached"}


def _attention(attn, hidden, cos_sin=None, cache=None, cache_lengths=None,
               reuse_kv=None, read_only=False, **seq_info):
    from models import layers

    projected = attn.gqkv_proj(hidden)
    projected = projected.reshape(*projected.shape[:-1],
                                  2 * attn.num_heads + 2 * attn.num_key_value_heads,
                                  attn.head_dim)
    gate, query, key, value = projected.split(
        (attn.num_heads, attn.num_heads, attn.num_key_value_heads, attn.num_key_value_heads), -2)
    if cos_sin is not None:
        query = layers.apply_rotary_pos_emb(query, cos_sin)
        key = layers.apply_rotary_pos_emb(key, cos_sin)
    if reuse_kv is not None:
        key, value = reuse_kv
    if cache is None:
        output = layers.flash_attn_varlen_prefixlm(
            query, key, value, True,
            **{name: layers.unwrap_tensor(tensor) for name, tensor in seq_info.items()})
    else:
        output = layers.flash_attn_with_kvcache(
            q=query, k=key, v=value, k_cache=cache.keys, v_cache=cache.values,
            cache_seqlens=cache_lengths, causal=True, num_splits=1, read_only=read_only)
    output = (torch.sigmoid(gate) * output).flatten(-2)
    return attn.o_proj(output), (key, value)


def _block_forward(self, x, capture_kv=False, **seq_info):
    attn, kv = _attention(self.attn, self.norm(x) if self._kv_pre_norm else x, **seq_info)
    if self._kv_pre_norm:
        x = x + attn
        x = x + self.mlp(self.norm(x))
    else:
        x = self.norm(x + attn)
        x = self.norm(x + self.mlp(x))
    # Explicit outputs survive checkpoint recomputation and block compilation.
    return (x, kv) if capture_kv else x


def prepare_block(block, config):
    if not getattr(block, "_kv_reuse_ready", False):
        block._kv_pre_norm = config.norm_type == "pre"
        block.forward = MethodType(_block_forward, block)
        block._kv_reuse_ready = True


def _run_level(level, state, injection, *, cache, bank, capture, read_only, seq_info):
    core = level.core
    info = dict(seq_info)
    positions = info.pop("position_ids", None)
    info["cos_sin"] = core.rotary_emb(positions) if hasattr(core, "rotary_emb") else None
    x = state + injection
    captured = []
    for index, block in enumerate(core.layers):
        result = block(x, **info, cache=None if cache is None else cache[index],
                       reuse_kv=None if bank is None else bank[index],
                       capture_kv=capture, read_only=read_only)
        if capture:
            x, kv = result
            captured.append(kv)
        else:
            x = result
    return core.norm_f(x), captured if capture else None


@lru_cache(maxsize=None)
def reuse_model_class(native_class):
    """Keep native parameter names, modules, initialization and optimizer layout."""
    class KVReuseHRM(native_class):
        def __init__(self, config_dict):
            self.kv_reuse = CycleKVReuse(config_dict["kv_reuse_cycle_sources"])
            self.kv_reuse.validate_arch(config_dict)
            super().__init__(config_dict)
            # Eager evaluation prepares existing blocks. Training prepares them
            # in __init__ before the trainer installs compile/checkpoint wrappers.
            from models.transformer import TransformerConfig
            for level, override in ((self.L_level, {}), (self.H_level, config_dict.get("H_override", {}))):
                config = TransformerConfig(**(config_dict | override))
                for block in level.core.layers:
                    prepare_block(block, config)
            self.create_cache = self._create_reuse_cache

        def _create_reuse_cache(self, **kwargs):
            writers = len(self.kv_reuse.writers)
            return {"H": [self.H_level.create_cache(**kwargs) for _ in range(writers)],
                    "L": [self.L_level.create_cache(**kwargs) for _ in range(writers * self.L_cycles)]}

        def forward(self, carry, x, cache=None, bp_steps=None, **seq_info):
            full_bp = self.H_cycles * (self.L_cycles + 1)
            if bp_steps is not None and bp_steps != full_bp:
                raise ValueError(f"KV reuse requires full BP{full_bp}")
            if cache is not None and torch.is_grad_enabled():
                raise ValueError("Mutable generation caches require inference/no_grad mode")
            z_h, z_l = x, self.zL_init
            # Non-cached banks live only within this forward, with gradients.
            h_banks, l_banks = {}, {}
            for cycle, source in enumerate(self.kv_reuse.sources, 1):
                writer = cycle == source
                slot = self.kv_reuse.writers.index(source)
                capture = cache is None and writer
                for repeat in range(self.L_cycles):
                    z_l, bank = _run_level(
                        self.L_level, z_l, z_h,
                        cache=None if cache is None else cache["L"][slot * self.L_cycles + repeat],
                        bank=None if writer or cache is not None else l_banks[(source, repeat)],
                        capture=capture, read_only=not writer, seq_info=seq_info)
                    if capture:
                        l_banks[(cycle, repeat)] = bank
                z_h, bank = _run_level(
                    self.H_level, z_h, z_l,
                    cache=None if cache is None else cache["H"][slot],
                    bank=None if writer or cache is not None else h_banks[source],
                    capture=capture, read_only=not writer, seq_info=seq_info)
                if capture:
                    h_banks[cycle] = bank
            return None, z_h

    return KVReuseHRM


def install_builder(official):
    """Install before training's block execution wrappers in a fresh process."""
    from models.baselines.hrm_nocarry_bp_warmup import HierarchicalReasoningModel
    from models.transformer import TransformerBlock

    original_init = TransformerBlock.__init__

    def initialize_block(self, config):
        original_init(self, config)
        prepare_block(self, config)

    TransformerBlock.__init__ = initialize_block
    original_load = official.load_model_class

    def load_model_class(name):
        cls = original_load(name)
        return reuse_model_class(cls) if cls is HierarchicalReasoningModel else cls

    official.load_model_class = load_model_class
