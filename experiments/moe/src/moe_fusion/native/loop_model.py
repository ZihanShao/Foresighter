"""Looped variants of Marin's grug MoE hero Transformer for the T6 arms L-Full and L-KV (Marin main 8577d258).

The whole layer stack runs `traversals` times with shared weights; every traversal after the first starts from the
previous traversal's final-normalized hidden state.
kv="own" (L-Full): every traversal's attention uses its own keys and values. kv="reuse_first" (L-KV): from the second
traversal on, each attention layer reads the first traversal's keys and values of the same layer, gradients attached,
and projects none of its own; the stored keys are taken after the K short conv, head alignment and QK-norm, so the
same RoPE code reproduces them exactly next to the new queries.

QB routing: Marin estimates each layer's routing quantile once per layer call. Here a layer is called once per
traversal, so its bias for the next step is the mean of the per-traversal betas (first-order equal to the quantile of
the pooled margins, and the correction keeps one traversal's strength, as the Megatron arms divide their router loss
coefficients by the traversal count). Every other router metric is reported per (traversal, layer), traversal-major:
train/router/layer_{i} with i >= num_layers is traversal i // num_layers.

`install(traversals=2, kv="own")` before the training loop builds the model: the loop builds its state with
experiments.grug.moe_hero_ep.train.Transformer.init, which this points at LoopTransformer. It also makes the trainer's
assignment accounting (`_drop_metrics`) and analytic FLOPs (`_compute_flops`, i.e. MFU) count traversals x layers.
The forward code below is copied from model.py's CausalSelfAttention / Block / Transformer and differs only where
marked.
"""
from __future__ import annotations

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from haliax.jax_utils import tree_checkpoint_name
from jax.sharding import get_abstract_mesh, reshard
from jax.sharding import PartitionSpec as P

import experiments.grug.moe_hero_ep.model as gm

KV_MODES = ("own", "reuse_first")
_SPEC = {"traversals": 2, "kv": "own"}


def _attention(attn, x, mask, disable_rope, is_global, kv=None):
    """CausalSelfAttention.__call__ that also returns this call's (keys before RoPE, values) and, given `kv`, uses
    those instead of projecting its own."""
    cfg = attn.cfg
    head_dim = cfg.inferred_head_dim
    seq_len = x.shape[1]
    residual_seq_axis = gm._sequence_axis_of(x)

    q_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_q)
    q = rearrange(q_flat, "... (n d) -> ... n d", d=head_dim)
    if kv is None:
        k_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_k)
        v_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_v)
        _seg = mask.segment_ids if isinstance(mask, gm.AttentionMask) else None
        sconv_segment_ids = _seg[0] if _seg is not None else None
        if attn.sconv_k is not None:
            k_flat = attn.sconv_k(k_flat, sconv_segment_ids)
        k = rearrange(k_flat, "... (m d) -> ... m d", d=head_dim)
        v = rearrange(v_flat, "... (m d) -> ... m d", d=head_dim)
        if cfg.local_kv_heads is not None and cfg.global_kv_heads is not None:
            stored_kv_heads = cfg.stored_kv_heads
            kv_spec = P(gm._BATCH_AXES, residual_seq_axis, None, None)

            def _logical_kv(projection, num_kv_heads):
                projection = reshard(projection, kv_spec)
                if num_kv_heads == stored_kv_heads:
                    return projection
                return gm.align_kv_heads(projection[:, :, :num_kv_heads, :], num_q_heads=stored_kv_heads)

            k, v = jax.lax.cond(
                jnp.asarray(is_global, dtype=jnp.bool_),
                lambda pair: (_logical_kv(pair[0], cfg.global_kv_heads), _logical_kv(pair[1], cfg.global_kv_heads)),
                lambda pair: (_logical_kv(pair[0], cfg.local_kv_heads), _logical_kv(pair[1], cfg.local_kv_heads)),
                (k, v),
            )
        k = gm.rms_norm(k)
    else:
        k, v = kv
    kv_out = (k, v)
    q = gm.rms_norm(q)

    if cfg.rope_fused:
        q, k = gm._apply_rotary_embedding_fused(
            q, k, seq_len=seq_len, head_dim=head_dim, rotary_dim=head_dim // 2, rope=cfg.rope, disable_rope=disable_rope
        )
    else:

        def _rope(qh, kh):
            half = head_dim // 2
            q_rot, k_rot = gm.apply_rotary_embedding(
                qh[..., :half], kh[..., :half], seq_len=seq_len, head_dim=half, rope=cfg.rope
            )
            return jnp.concatenate([q_rot, qh[..., half:]], axis=-1), jnp.concatenate([k_rot, kh[..., half:]], axis=-1)

        if isinstance(disable_rope, bool):
            if not disable_rope:
                q, k = _rope(q, k)
        else:
            q_roped, k_roped = _rope(q, k)
            keep = ~jnp.asarray(disable_rope, dtype=jnp.bool_)
            q = jnp.where(keep, q_roped, q)
            k = jnp.where(keep, k_roped, k)
    q = q * cfg.qk_mult
    if cfg.qk_mult_long_scale != 1.0:
        q = q * jnp.where(is_global, cfg.qk_mult_long_scale, 1.0)
    seq_axis = gm._seq_axis(get_abstract_mesh())
    v_local = v
    if seq_axis is not None:
        q = gm._reshard_sequence_axis(q, seq_axis)
        k = gm._reshard_sequence_axis(k, None)
        v = gm._reshard_sequence_axis(v, None)
    attn_out = gm.attention(q, k, v, mask, implementation=cfg.attention_implementation)
    if seq_axis is not None:
        attn_out = gm._reshard_sequence_axis(attn_out, residual_seq_axis)
    aligned_v = gm.align_kv_heads(v_local, num_q_heads=attn_out.shape[2])
    aligned_v = reshard(aligned_v, gm._partition_spec_of(attn_out) or P(gm._BATCH_AXES, None, None, "model"))
    dot = jnp.sum(attn_out * aligned_v, axis=-1, keepdims=True)
    v_norm_sq = jnp.sum(aligned_v * aligned_v, axis=-1, keepdims=True)
    attn_out = attn_out - (dot / (v_norm_sq + 1e-6)) * aligned_v
    gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dn->bsn", x, attn.attn_gate))[..., None]
    attn_out = gate * attn_out
    attn_out = jnp.reshape(
        attn_out,
        (*attn_out.shape[:-2], attn_out.shape[-2] * attn_out.shape[-1]),
        out_sharding=P(gm._BATCH_AXES, residual_seq_axis, "model"),
    )
    out = jnp.einsum("bsh,hd->bsd", attn_out, attn.w_o, out_sharding=P(gm._BATCH_AXES, residual_seq_axis, None))
    return out, kv_out


def _block(block, x, mask, disable_rope, is_global, kv=None):
    """Block.__call__ through `_attention`; returns (hidden, router stats, this layer's keys and values)."""
    x = tree_checkpoint_name(x, gm.LAYER_CARRY_REMAT_NAME)
    _seg = mask.segment_ids if isinstance(mask, gm.AttentionMask) else None
    sconv_segment_ids = _seg[0] if _seg is not None else None
    attn_in = block.attn_gated_norm(block.rms_attn(x))
    attn_out, kv_out = _attention(block.attn, attn_in, mask, disable_rope, is_global, kv)
    if block.sconv_attn is not None:
        attn_out = block.sconv_attn(attn_out, sconv_segment_ids)
    x = x + attn_out
    mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
    token_valid = gm.token_validity_from_attention_mask(mask, batch_size=x.shape[0], sequence_length=x.shape[1])
    mlp_out, router_stats = block.mlp(mlp_in, token_valid)
    if block.shared is not None:
        for shared_expert in block.shared:
            mlp_out = mlp_out + shared_expert(mlp_in, activation=gm.ActivationFunctionEnum.silu)
    if block.sconv_mlp is not None:
        mlp_out = block.sconv_mlp(mlp_out, sconv_segment_ids)
    x = x + mlp_out
    return x, router_stats, kv_out


class LoopTransformer(gm.Transformer):
    traversals: int = eqx.field(static=True, default=2)
    kv: str = eqx.field(static=True, default="own")

    @staticmethod
    def init(cfg_or_vocab, config=None, *, key) -> "LoopTransformer":
        base = gm.Transformer.init(cfg_or_vocab, config, key=key)
        fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
        return LoopTransformer(**fields, traversals=_SPEC["traversals"], kv=_SPEC["kv"])

    def __call__(self, token_ids, mask=None):
        if mask is None:
            mask = gm.AttentionMask.causal()
        cfg = self.config
        hidden = gm._embedding_gather(self.token_embed, token_ids)
        hidden = self.embed_gated_norm(self.embed_norm(hidden))

        segment_ids = None
        if isinstance(mask, gm.AttentionMask) and mask.segment_ids is not None:
            q_segment_ids, _ = mask.segment_ids
            q_segment_ids = gm._batch_reshard(q_segment_ids)
            segment_ids = (q_segment_ids, q_segment_ids)
        short_mask = gm.AttentionMask(is_causal=True, sliding_window=cfg.sliding_window, segment_ids=segment_ids)
        long_mask = gm.AttentionMask(is_causal=True, sliding_window=None, segment_ids=segment_ids)

        if cfg.remat_mode == "save_moe":
            remat_policy = jax.checkpoint_policies.save_only_these_names(*gm.MOE_REMAT_SAVE_NAMES)
        elif cfg.remat_mode == gm.OFFLOAD_CARRY_REMAT_MODE:
            remat_policy = jax.checkpoint_policies.save_and_offload_only_these_names(
                names_which_can_be_saved=[gm.MOE_OUTPUT_REMAT_NAME],
                names_which_can_be_offloaded=[gm.LAYER_CARRY_REMAT_NAME],
                offload_src="device",
                offload_dst="pinned_host",
            )
        else:
            remat_policy = None

        mask_schedule = gm._long_layer_schedule(cfg.num_layers, cfg.global_every)
        batch_size, seq_len = hidden.shape[0], hidden.shape[1]
        long_lower_bounds, valid = gm.fa4_cute_segment_bounds(
            long_mask, batch_size=batch_size, seq_len=seq_len, sliding_window=None
        )
        short_lower_bounds, _ = gm.fa4_cute_segment_bounds(
            short_mask, batch_size=batch_size, seq_len=seq_len, sliding_window=cfg.sliding_window
        )
        bounds_spec = P(gm._BATCH_AXES, gm._seq_axis(get_abstract_mesh()))
        long_lower_bounds = reshard(long_lower_bounds, bounds_spec)
        short_lower_bounds = reshard(short_lower_bounds, bounds_spec)
        valid = reshard(valid, bounds_spec)

        def _layer(carry_hidden, layer, layer_use_long_mask, kv):
            use_long = jnp.asarray(layer_use_long_mask, dtype=jnp.bool_)
            lower_bounds = jnp.where(use_long, long_lower_bounds, short_lower_bounds)
            layer_mask = long_mask.with_fa4_bounds(lower_bounds, valid)
            return eqx.filter_checkpoint(_block, policy=remat_policy)(
                layer, carry_hidden, layer_mask, use_long, use_long, kv
            )

        # Differs from Transformer.__call__ from here: one layer scan per traversal.
        per_traversal_stats = []
        first_kv = None
        for t in range(self.traversals):
            if t > 0:
                hidden = self.final_gated_norm(self.final_norm(hidden))
            if self.kv == "reuse_first" and t > 0:

                def _scan_reuse(carry, xs):
                    layer, flag, k, v = xs
                    out, stats, _ = _layer(carry, layer, flag, (k, v))
                    return out, stats

                hidden, stats = jax.lax.scan(
                    _scan_reuse, hidden, xs=(self.stacked_blocks.stacked, mask_schedule, first_kv[0], first_kv[1])
                )
            else:
                keep_kv = self.kv == "reuse_first" and t == 0

                def _scan_own(carry, xs, keep_kv=keep_kv):
                    layer, flag = xs
                    out, stats, kv = _layer(carry, layer, flag, None)
                    return out, ((stats, kv) if keep_kv else stats)

                hidden, ys = jax.lax.scan(_scan_own, hidden, xs=(self.stacked_blocks.stacked, mask_schedule))
                if keep_kv:
                    stats, first_kv = ys
                else:
                    stats = ys
            per_traversal_stats.append(stats)

        stacked_router_stats = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *per_traversal_stats)
        reduced = gm.reduce_moe_routing_stats(
            stacked_router_stats, num_experts=cfg.num_experts, num_experts_per_token=cfg.num_experts_per_token
        )
        qb_beta = reduced["qb_beta"]
        qb_beta = jnp.mean(jnp.reshape(qb_beta, (self.traversals, cfg.num_layers, *qb_beta.shape[1:])), axis=0)
        router_metrics = {
            "routing_entropy_per_layer": reduced["routing_entropy"],
            "routing_counts_per_layer": reduced["routing_counts"],
            "load_balancing_loss_per_layer": reduced["load_balancing_loss"],
            "router_z_loss_per_layer": reduced["router_z_loss"],
            "qb_beta_per_layer": qb_beta,
            "capacity_overflow_per_layer": stacked_router_stats["capacity_overflow"],
            "sender_capacity_overflow_per_layer": stacked_router_stats["sender_capacity_overflow"],
            "receiver_capacity_overflow_per_layer": stacked_router_stats["receiver_capacity_overflow"],
            "skipped_assignments_per_layer": stacked_router_stats["skipped_assignments"],
            "margin_min_per_layer": stacked_router_stats["margin_min"],
            "margin_max_per_layer": stacked_router_stats["margin_max"],
        }
        hidden = self.final_gated_norm(self.final_norm(hidden))
        return hidden, router_metrics


def install(*, traversals: int, kv: str) -> None:
    if kv not in KV_MODES:
        raise ValueError(f"kv must be one of {KV_MODES}, got {kv!r}")
    if traversals < 1:
        raise ValueError("traversals must be >= 1")
    import experiments.grug.moe_hero_ep.train as grug_train

    if grug_train.Transformer is LoopTransformer:
        raise RuntimeError("loop_model.install() was already called")
    _SPEC.update(traversals=traversals, kv=kv)
    grug_train.Transformer = LoopTransformer
    drop_metrics, compute_flops = grug_train._drop_metrics, grug_train._compute_flops

    # The router stats carry one entry per (traversal, layer) call, and the trainer checks that their valid plus
    # skipped assignments add up to batch x sequence x top_k x num_layers.
    def _drop_metrics(*args, num_layers: int, **kwargs):
        return drop_metrics(*args, num_layers=num_layers * traversals, **kwargs)

    # Prices the layer stack once per traversal; L-KV's skipped K / V projections of later traversals are ignored.
    def _compute_flops(*, model_config):
        return compute_flops(model_config=dataclasses.replace(model_config, num_layers=model_config.num_layers * traversals))

    grug_train._drop_metrics = _drop_metrics
    grug_train._compute_flops = _compute_flops
