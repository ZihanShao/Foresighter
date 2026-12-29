"""Foresighter for the Marin Grug MoE backbone at revision 8577d258.

The main model uses a single soft draft and post-refinement forecast reuse.

For every root t, in parallel:
1. current traversal: the layer stack over x_<=t gives the final-normalized state h_t. Every layer also keeps what one
   decoding step at position t + 1 reads from it: keys (after the K short conv, head alignment, QK-norm and RoPE) and
   values, and the inputs of its three short convs (K projection, attention branch, MoE branch);
2. draft: the shared head's logits of h_t, top-K ids (no gradient), a softmax over their logits (with gradient) and the
   weighted mean of their input embeddings e_t; a_t = (W_a h_t) * sigmoid(W_e e_t);
3. hypothetical traversal: the same layers run a_t as the token at position t + 1, i.e. one decoding step on the prefix
   x_<=t: attention reads the current keys and values root t's query may see (same document, same window) plus its own
   key and value under one softmax; every short conv reads the current traversal's inputs at t - 2 .. t (same document)
   plus its own; the MoE routes the hypothetical token. Final norm -> u_t;
4. fusion and refiner: h + sigmoid(W_g [Norm_h(h); Norm_u(u)] + b) * W_u Norm_u(u) (b = -1 at init) through a dense
   refiner (Marin blocks with a dense SwiGLU in place of the MoE, and their own final norm) gives the final prediction
   of x_{t+1};
5. loss: final CE (with the recipe's z-loss) + future_lambda * future CE, where the shared head reads u_t and predicts
   x_{t+2}, counted where x_t and x_{t+1} are not end-of-document tokens and x_{t+2} is inside the window.

Refiner with refiner_reuse (layout C): no refiner weights of its
own; the listed backbone layers run again, in that order, on the fused stream, each reading the current traversal's
keys and values of the same layer (loop_model's reuse_first), then the backbone's final norm. Persistent KV stays V's.

candidates = K > 1 (F-B3, planning package independent_candidates_B3): step 2 takes the draft's top-K ids as hard
candidates instead of a soft embedding; each candidate's a = (W_a h) * sigmoid(W_e embed(id)) runs its own hypothetical
traversal, and u is the mixture of their future states weighted by the softmax of the K draft logits.

Exact one-softmax attention: FA4 returns the current-key part with its log-sum-exp L; with the own score s the output is
(1 - sigmoid(s - L)) out_cur + sigmoid(s - L) v_own. The FA4 backward reads the forward output only for
rowsum(out * dout), so handing it out - (dL / |dout|^2) dout adds the log-sum-exp cotangent dL.

Draft top-K: the logits are never materialized for the whole vocabulary. Each 32-token vocabulary group keeps its top
logit and the exact top-K is taken over those group winners, so a true top-K token is missed only where a higher logit
shares its group (on average about 2 of 128 tail tokens; the top 10 are kept unless such a collision hits, < 0.3%).

QB routing counts both backbone traversals (mean of the two betas, as loop_model.py does). install() points the trainer
at ForesightTransformer and makes its assignment accounting and analytic FLOPs count two traversals (refiner and draft
not priced).
"""
from __future__ import annotations

import dataclasses
import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from einops import rearrange
from haliax.jax_utils import tree_checkpoint_name
from jax import random, shard_map
from jax.sharding import PartitionSpec as P
from jax.sharding import auto_axes, get_abstract_mesh, reshard

import experiments.grug.moe_hero_ep.model as gm
from moe_fusion.previous_pseudo import PreviousPseudoFusion, previous_raw_states

_SPEC = {"future_lambda": 0.2, "draft_topk": 128, "refiner_layers": 3, "refiner_ffn": 3072, "eod_id": -1,
         "refiner_reuse": (), "candidates": 1}
FUSION_GATE_BIAS = -1.0
DRAFT_GROUP = 32
_VOCAB_CHUNK = 8192
_TOKEN_CHUNK_SELECT = 8192
_TOKEN_CHUNK_EMBED = 2048


# ---------------------------------------------------------------------------------------------------------- attention
def _rope_fused_at(x, positions, *, head_dim: int, rotary_dim: int, rope, disable_rope):
    """gm._apply_rotary_embedding_fused for one tensor at the given positions (it uses arange(seq_len))."""
    half = rotary_dim // 2
    inv_freq = 1.0 / (rope.theta ** (jnp.arange(0, half, dtype=jnp.float32) / half))
    angles = positions.astype(jnp.float32)[:, None] * inv_freq[None, :]
    n = positions.shape[0]
    first = jnp.repeat(jnp.cos(angles), 2, axis=-1)
    second = jnp.reshape(jnp.stack([-jnp.sin(angles), jnp.sin(angles)], axis=-1), (n, rotary_dim))
    if rotary_dim < head_dim:
        pad = head_dim - rotary_dim
        first = jnp.concatenate([first, jnp.ones((n, pad), first.dtype)], axis=-1)
        second = jnp.concatenate([second, jnp.zeros((n, pad), second.dtype)], axis=-1)
    first = jnp.where(disable_rope, 1.0, first)[None, :, None, :]
    second = jnp.where(disable_rope, 0.0, second)[None, :, None, :]
    flipped = jnp.flip(x.reshape(*x.shape[:-1], head_dim // 2, 2), axis=-1).reshape(x.shape)
    return (first * x + second * flipped).astype(x.dtype)


def _lse_reference_math(q, k, v, lower_bounds, valid):
    num_q_heads = q.shape[2]
    k = gm.align_kv_heads(k, num_q_heads=num_q_heads)
    v = gm.align_kv_heads(v, num_q_heads=num_q_heads)
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = jnp.einsum("bqhd,bkhd->bhqk", q * scale, k).astype(jnp.float32)
    i = jnp.arange(q.shape[1])[:, None]
    j = jnp.arange(k.shape[1])[None, :]
    allowed = (j <= i)[None] & (j >= lower_bounds[:, :, None]) & valid[:, :, None]
    scores = jnp.where(allowed[:, None], scores, -jnp.inf)
    lse = jax.nn.logsumexp(scores, axis=-1)
    probs = jnp.exp(scores - lse[..., None])
    out = jnp.einsum("bhqk,bkhd->bqhd", probs.astype(v.dtype), v)
    return out, jnp.swapaxes(lse, 1, 2)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7))
def _fa4_lse(q, k, v, lower_bounds, valid, q_offset, softmax_scale, kernel_config):
    from levanter.grug.attention._fa4_cute_backend import segmented_flash_attention_forward

    return segmented_flash_attention_forward(
        q, k, v, lower_bounds, valid, softmax_scale=softmax_scale, kernel_config=kernel_config, q_offset=q_offset
    )


def _fa4_lse_fwd(q, k, v, lower_bounds, valid, q_offset, softmax_scale, kernel_config):
    out, lse = _fa4_lse(q, k, v, lower_bounds, valid, q_offset, softmax_scale, kernel_config)
    return (out, lse), (q, k, v, out, lse, lower_bounds, valid, q_offset)


def _fa4_lse_bwd(softmax_scale, kernel_config, residuals, cotangents):
    from levanter.grug.attention._fa4_cute_backend import segmented_flash_attention_backward

    q, k, v, out, lse, lower_bounds, valid, q_offset = residuals
    dout, dlse = cotangents
    dout32 = dout.astype(jnp.float32)
    g = jnp.swapaxes(dlse.astype(jnp.float32), 1, 2)[..., None]
    norm2 = jnp.sum(dout32 * dout32, axis=-1, keepdims=True)
    shift = jnp.where(norm2 > 0, g / jnp.where(norm2 > 0, norm2, 1.0), 0.0)
    out_adjusted = (out.astype(jnp.float32) - shift * dout32).astype(out.dtype)
    dq, dk, dv = segmented_flash_attention_backward(
        q, k, v, out_adjusted, dout.astype(q.dtype), lse, lower_bounds, valid,
        softmax_scale=softmax_scale, kernel_config=kernel_config, q_offset=q_offset,
    )
    return dq, dk, dv, None, None, None


_fa4_lse.defvjp(_fa4_lse_fwd, _fa4_lse_bwd)


def attention_with_lse(q, k, v, lower_bounds, valid, implementation: str):
    """Causal attention of q[:, i] over k / v at positions lower_bounds[:, i] .. i; returns (out, lse [B, S, Hq])."""
    batch_spec = P(gm._BATCH_AXES, None, None, None)
    meta_spec = P(gm._BATCH_AXES, None)
    q, k, v = (reshard(x, batch_spec) for x in (q, k, v))
    lower_bounds, valid = reshard(lower_bounds, meta_spec), reshard(valid, meta_spec)
    if implementation == "reference":
        return auto_axes(_lse_reference_math, out_sharding=(batch_spec, P(gm._BATCH_AXES, None, None)))(
            q, k, v, lower_bounds, valid
        )
    if implementation != "gpu_fa4_cute":
        raise NotImplementedError(f"foresight attention supports reference and gpu_fa4_cute, not {implementation}")
    from levanter.grug.attention._fa4_cute import _segmented_kernel_config

    kernel_config = _segmented_kernel_config(q.shape[-1])
    softmax_scale = 1.0 / math.sqrt(q.shape[-1])

    def _local(q, k, v, lower_bounds, valid):
        return _fa4_lse(q, k, v, lower_bounds, valid.astype(jnp.bool_), jnp.zeros((1,), jnp.int32), softmax_scale, kernel_config)

    out, lse = shard_map(
        _local, mesh=get_abstract_mesh(), in_specs=(batch_spec, batch_spec, batch_spec, meta_spec, meta_spec),
        out_specs=(batch_spec, P(gm._BATCH_AXES, None, None)), check_vma=False,
    )(q, k, v, lower_bounds, valid)
    return out, jnp.swapaxes(lse, 1, 2)


def _logical_kv(attn, k, v, is_global, residual_seq_axis):
    """CausalSelfAttention's local / global KV-head selection (the cond in its __call__)."""
    cfg = attn.cfg
    if cfg.local_kv_heads is None or cfg.global_kv_heads is None:
        return k, v
    stored_kv_heads = cfg.stored_kv_heads
    kv_spec = P(gm._BATCH_AXES, residual_seq_axis, None, None)

    def _select(projection, num_kv_heads):
        projection = reshard(projection, kv_spec)
        if num_kv_heads == stored_kv_heads:
            return projection
        return gm.align_kv_heads(projection[:, :, :num_kv_heads, :], num_q_heads=stored_kv_heads)

    return jax.lax.cond(
        jnp.asarray(is_global, dtype=jnp.bool_),
        lambda pair: (_select(pair[0], cfg.global_kv_heads), _select(pair[1], cfg.global_kv_heads)),
        lambda pair: (_select(pair[0], cfg.local_kv_heads), _select(pair[1], cfg.local_kv_heads)),
        (k, v),
    )


def _rope_pair(cfg, q, k, *, positions, disable_rope):
    head_dim = cfg.inferred_head_dim
    if not cfg.rope_fused:
        raise NotImplementedError("foresight_model needs rope_fused=True (the hero / ladder setting)")
    kwargs = dict(head_dim=head_dim, rotary_dim=head_dim // 2, rope=cfg.rope, disable_rope=disable_rope)
    return _rope_fused_at(q, positions, **kwargs), _rope_fused_at(k, positions, **kwargs)


def _finish_attention(attn, x, attn_out, own_v, residual_seq_axis):
    """XSA against the query position's own value, head gate, output projection (CausalSelfAttention's tail)."""
    aligned_v = gm.align_kv_heads(own_v, num_q_heads=attn_out.shape[2])
    aligned_v = reshard(aligned_v, gm._partition_spec_of(attn_out) or P(gm._BATCH_AXES, None, None, "model"))
    dot = jnp.sum(attn_out * aligned_v, axis=-1, keepdims=True)
    v_norm_sq = jnp.sum(aligned_v * aligned_v, axis=-1, keepdims=True)
    attn_out = attn_out - (dot / (v_norm_sq + 1e-6)) * aligned_v
    gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dn->bsn", x, attn.attn_gate))[..., None]
    attn_out = gate * attn_out
    attn_out = jnp.reshape(attn_out, (*attn_out.shape[:-2], attn_out.shape[-2] * attn_out.shape[-1]),
                           out_sharding=P(gm._BATCH_AXES, residual_seq_axis, "model"))
    return jnp.einsum("bsh,hd->bsd", attn_out, attn.w_o, out_sharding=P(gm._BATCH_AXES, residual_seq_axis, None))


def _attention_current(attn, x, mask, disable_rope, is_global):
    """CausalSelfAttention.__call__ (no context parallelism) that also returns the cache of one decoding step:
    (out, keys after RoPE, values, K projection before its short conv)."""
    cfg = attn.cfg
    head_dim = cfg.inferred_head_dim
    seq_len = x.shape[1]
    residual_seq_axis = gm._sequence_axis_of(x)
    if gm._seq_axis(get_abstract_mesh()) is not None:
        raise NotImplementedError("foresight_model does not support context parallelism")
    q = rearrange(jnp.einsum("bsh,hd->bsd", x, attn.w_q), "... (n d) -> ... n d", d=head_dim)
    k_flat_in = jnp.einsum("bsh,hd->bsd", x, attn.w_k)
    v_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_v)
    seg = _segments(mask)
    k_flat = attn.sconv_k(k_flat_in, seg) if attn.sconv_k is not None else k_flat_in
    k = rearrange(k_flat, "... (m d) -> ... m d", d=head_dim)
    v = rearrange(v_flat, "... (m d) -> ... m d", d=head_dim)
    k, v = _logical_kv(attn, k, v, is_global, residual_seq_axis)
    q, k = gm.rms_norm(q), gm.rms_norm(k)
    q, k = _rope_pair(cfg, q, k, positions=jnp.arange(seq_len), disable_rope=disable_rope)
    q = q * cfg.qk_mult
    if cfg.qk_mult_long_scale != 1.0:
        q = q * jnp.where(is_global, cfg.qk_mult_long_scale, 1.0)
    attn_out = gm.attention(q, k, v, mask, implementation=cfg.attention_implementation)
    return _finish_attention(attn, x, attn_out, v, residual_seq_axis), k, v, k_flat_in


def _attention_hypothetical(attn, x, cache, mask, lower_bounds, valid, disable_rope, is_global):
    """One decoding step per root: the query at position t + 1 reads the current keys / values that the bounds allow
    plus its own, under one softmax."""
    cfg = attn.cfg
    head_dim = cfg.inferred_head_dim
    seq_len = x.shape[1]
    residual_seq_axis = gm._sequence_axis_of(x)
    k_cur, v_cur, k_flat_cur = cache["k"], cache["v"], cache["k_flat"]
    q = rearrange(jnp.einsum("bsh,hd->bsd", x, attn.w_q), "... (n d) -> ... n d", d=head_dim)
    k_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_k)
    v_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_v)
    if attn.sconv_k is not None:
        k_flat = _short_conv_next(attn.sconv_k, k_flat, k_flat_cur, _segments(mask))
    k = rearrange(k_flat, "... (m d) -> ... m d", d=head_dim)
    v = rearrange(v_flat, "... (m d) -> ... m d", d=head_dim)
    k, v = _logical_kv(attn, k, v, is_global, residual_seq_axis)
    q, k = gm.rms_norm(q), gm.rms_norm(k)
    q, k = _rope_pair(cfg, q, k, positions=jnp.arange(seq_len) + 1, disable_rope=disable_rope)
    q = q * cfg.qk_mult
    if cfg.qk_mult_long_scale != 1.0:
        q = q * jnp.where(is_global, cfg.qk_mult_long_scale, 1.0)
    out_cur, lse = attention_with_lse(q, k_cur, v_cur, lower_bounds, valid, cfg.attention_implementation)
    num_q_heads = q.shape[2]
    k_own = reshard(gm.align_kv_heads(k, num_q_heads=num_q_heads), P(gm._BATCH_AXES, None, None, None))
    v_own = reshard(gm.align_kv_heads(v, num_q_heads=num_q_heads), P(gm._BATCH_AXES, None, None, None))
    q32 = reshard(q, P(gm._BATCH_AXES, None, None, None)).astype(jnp.float32)
    own_score = jnp.sum(q32 * k_own.astype(jnp.float32), axis=-1) / math.sqrt(head_dim)
    own_weight = jax.nn.sigmoid(own_score - lse)[..., None]
    attn_out = ((1.0 - own_weight) * out_cur.astype(jnp.float32) + own_weight * v_own.astype(jnp.float32)).astype(out_cur.dtype)
    return _finish_attention(attn, x, attn_out, v, residual_seq_axis)


# ------------------------------------------------------------------------------------------------------------ blocks
def _segments(mask):
    return mask.segment_ids[0] if isinstance(mask, gm.AttentionMask) and mask.segment_ids is not None else None


def _short_conv_next(conv, x_next, x_cur, segment_ids):
    """ShortConv output of the token at position t + 1 whose input is x_next[:, t], reading x_cur at t, t - 1, ...
    (same op order as levanter's short_conv_reference)."""
    weight = reshard(conv.weight, P(None, None))
    seq_len = x_next.shape[1]
    out = weight[0] * x_next
    for lag in range(1, weight.shape[0]):
        shift = lag - 1
        shifted = x_cur if shift == 0 else jnp.pad(x_cur, ((0, 0), (shift, 0), (0, 0)))[:, :seq_len, :]
        if segment_ids is not None and shift:
            seg_shifted = jnp.pad(segment_ids, ((0, 0), (shift, 0)), constant_values=-1)[:, :seq_len]
            shifted = jnp.where((seg_shifted == segment_ids)[..., None], shifted, 0.0)
        out = out + weight[lag] * shifted
    return out


def _block_current(block, x, mask, disable_rope, is_global):
    """Block.__call__ that also returns the layer's decoding cache."""
    x = tree_checkpoint_name(x, gm.LAYER_CARRY_REMAT_NAME)
    seg = _segments(mask)
    attn_in = block.attn_gated_norm(block.rms_attn(x))
    attn_branch, k, v, k_flat = _attention_current(block.attn, attn_in, mask, disable_rope, is_global)
    attn_out = block.sconv_attn(attn_branch, seg) if block.sconv_attn is not None else attn_branch
    x = x + attn_out
    mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
    token_valid = gm.token_validity_from_attention_mask(mask, batch_size=x.shape[0], sequence_length=x.shape[1])
    mlp_branch, router_stats = block.mlp(mlp_in, token_valid)
    if block.shared is not None:
        for shared_expert in block.shared:
            mlp_branch = mlp_branch + shared_expert(mlp_in, activation=gm.ActivationFunctionEnum.silu)
    mlp_out = block.sconv_mlp(mlp_branch, seg) if block.sconv_mlp is not None else mlp_branch
    x = x + mlp_out
    cache = {"k": k, "v": v, "k_flat": k_flat, "attn_branch": attn_branch, "mlp_branch": mlp_branch}
    return x, router_stats, cache


def _block_hypothetical(block, x, cache, mask, lower_bounds, valid, disable_rope, is_global):
    x = tree_checkpoint_name(x, gm.LAYER_CARRY_REMAT_NAME)
    seg = _segments(mask)
    attn_in = block.attn_gated_norm(block.rms_attn(x))
    attn_out = _attention_hypothetical(block.attn, attn_in, cache, mask, lower_bounds, valid, disable_rope, is_global)
    if block.sconv_attn is not None:
        attn_out = _short_conv_next(block.sconv_attn, attn_out, cache["attn_branch"], seg)
    x = x + attn_out
    mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
    token_valid = gm.token_validity_from_attention_mask(mask, batch_size=x.shape[0], sequence_length=x.shape[1])
    mlp_out, router_stats = block.mlp(mlp_in, token_valid)
    if block.shared is not None:
        for shared_expert in block.shared:
            mlp_out = mlp_out + shared_expert(mlp_in, activation=gm.ActivationFunctionEnum.silu)
    if block.sconv_mlp is not None:
        mlp_out = _short_conv_next(block.sconv_mlp, mlp_out, cache["mlp_branch"], seg)
    return x + mlp_out, router_stats


def _layer_slice(tree, layer_id: int):
    """Layer `layer_id` of a layer-stacked pytree, each leaf resharded to its own spec minus the layer axis (explicit
    sharding: without it the slice's cotangent comes back unsharded and the transpose rejects it)."""

    def take(w):
        spec = tuple(jax.typeof(w).sharding.spec)
        return reshard(w[layer_id], P(*spec[1:]))

    return jax.tree.map(take, tree)


def _attention_reuse(attn, x, k, v, mask, disable_rope, is_global):
    """CausalSelfAttention.__call__ whose keys (after RoPE) and values come from another traversal of the same layer."""
    cfg = attn.cfg
    head_dim = cfg.inferred_head_dim
    if not cfg.rope_fused:
        raise NotImplementedError("foresight_model needs rope_fused=True (the hero / ladder setting)")
    q = rearrange(jnp.einsum("bsh,hd->bsd", x, attn.w_q), "... (n d) -> ... n d", d=head_dim)
    q = _rope_fused_at(gm.rms_norm(q), jnp.arange(x.shape[1]), head_dim=head_dim, rotary_dim=head_dim // 2, rope=cfg.rope,
                       disable_rope=disable_rope)
    q = q * cfg.qk_mult
    if cfg.qk_mult_long_scale != 1.0:
        q = q * jnp.where(is_global, cfg.qk_mult_long_scale, 1.0)
    attn_out = gm.attention(q, k, v, mask, implementation=cfg.attention_implementation)
    return _finish_attention(attn, x, attn_out, v, gm._sequence_axis_of(x))


def _block_reuse(block, x, cache, mask, disable_rope, is_global):
    """Block.__call__ on another stream whose attention reads this layer's current-traversal keys and values."""
    x = tree_checkpoint_name(x, gm.LAYER_CARRY_REMAT_NAME)
    seg = _segments(mask)
    attn_in = block.attn_gated_norm(block.rms_attn(x))
    attn_out = _attention_reuse(block.attn, attn_in, cache["k"], cache["v"], mask, disable_rope, is_global)
    if block.sconv_attn is not None:
        attn_out = block.sconv_attn(attn_out, seg)
    x = x + attn_out
    mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
    token_valid = gm.token_validity_from_attention_mask(mask, batch_size=x.shape[0], sequence_length=x.shape[1])
    mlp_out, router_stats = block.mlp(mlp_in, token_valid)
    if block.shared is not None:
        for shared_expert in block.shared:
            mlp_out = mlp_out + shared_expert(mlp_in, activation=gm.ActivationFunctionEnum.silu)
    if block.sconv_mlp is not None:
        mlp_out = block.sconv_mlp(mlp_out, seg)
    return x + mlp_out, router_stats


class RefinerBlock(eqx.Module):
    """Marin's Block with a dense SwiGLU in place of the MoE (and no shared experts)."""

    rms_attn: gm.RMSNorm
    attn_gated_norm: gm.GatedNorm
    attn: gm.CausalSelfAttention
    rms_mlp: gm.RMSNorm
    mlp_gated_norm: gm.GatedNorm
    mlp: gm.DenseMLP
    sconv_attn: gm.ShortConv | None
    sconv_mlp: gm.ShortConv | None

    @staticmethod
    def init(cfg, ffn: int, *, key) -> "RefinerBlock":
        k_attn, k_mlp, k_g1, k_g2 = random.split(key, 4)
        sconv = lambda site: gm.ShortConv.init(cfg.hidden_dim, cfg.sconv_kernel) if cfg.sconv and site in cfg.sconv_sites else None
        return RefinerBlock(
            rms_attn=gm.RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            attn_gated_norm=gm.GatedNorm.init(cfg.hidden_dim, cfg.initializer_std, key=k_g1),
            attn=gm.CausalSelfAttention.init(cfg, key=k_attn),
            rms_mlp=gm.RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            mlp_gated_norm=gm.GatedNorm.init(cfg.hidden_dim, cfg.initializer_std, key=k_g2),
            mlp=gm.DenseMLP.init(cfg.hidden_dim, ffn, cfg.initializer_std, key=k_mlp),
            sconv_attn=sconv("attn"), sconv_mlp=sconv("mlp"),
        )

    def __call__(self, x, mask, disable_rope, is_global):
        x = tree_checkpoint_name(x, gm.LAYER_CARRY_REMAT_NAME)
        seg = _segments(mask)
        attn_out = self.attn(self.attn_gated_norm(self.rms_attn(x)), mask, disable_rope=disable_rope, is_global=is_global)
        if self.sconv_attn is not None:
            attn_out = self.sconv_attn(attn_out, seg)
        x = x + attn_out
        mlp_out = self.mlp(self.mlp_gated_norm(self.rms_mlp(x)), activation=gm.ActivationFunctionEnum.silu)
        if self.sconv_mlp is not None:
            mlp_out = self.sconv_mlp(mlp_out, seg)
        return x + mlp_out


# ------------------------------------------------------------------------------------------------------------- draft
def _draft_ids(x, w_head, topk: int, vocab: int):
    """x [N, D] (no gradient), w_head [D, Vp] -> ids [N, topk]: exact top-k over the per-group (DRAFT_GROUP) winners."""
    n, d = x.shape
    vp = w_head.shape[1]
    groups = _VOCAB_CHUNK // DRAFT_GROUP

    def per_tokens(xc):
        def body(_, start):
            logits = jnp.dot(xc, jax.lax.dynamic_slice_in_dim(w_head, start, _VOCAB_CHUNK, axis=1),
                             preferred_element_type=jnp.float32)
            ids = start + jnp.arange(_VOCAB_CHUNK, dtype=jnp.int32)
            logits = jnp.where(ids[None, :] < vocab, logits, -jnp.inf).reshape(xc.shape[0], groups, DRAFT_GROUP)
            best = jnp.argmax(logits, axis=-1).astype(jnp.int32)
            return None, (jnp.max(logits, axis=-1), start + jnp.arange(groups, dtype=jnp.int32)[None, :] * DRAFT_GROUP + best)

        _, (gmax, gid) = jax.lax.scan(body, None, jnp.arange(0, vp, _VOCAB_CHUNK, dtype=jnp.int32))
        gmax = jnp.moveaxis(gmax, 0, 1).reshape(xc.shape[0], -1)
        gid = jnp.moveaxis(gid, 0, 1).reshape(xc.shape[0], -1)
        _, sel = jax.lax.top_k(gmax, topk)
        return jnp.take_along_axis(gid, sel, axis=-1)

    chunk = min(_TOKEN_CHUNK_SELECT, n)
    pad = (-n) % chunk
    xs = jnp.pad(x, ((0, pad), (0, 0))).reshape(-1, chunk, d)
    return jax.lax.map(per_tokens, xs).reshape(-1, topk)[:n]


def _soft_embedding(x, ids, head_rows, table):
    """x [N, D], ids [N, K], head_rows = output_proj.T [V, D] -> sum_k softmax(x . head_rows[ids])_k table[ids_k], in
    token chunks under remat. Both tables are gathered by row (a column gather of [D, V] was 8x slower)."""
    n, d = x.shape
    k = ids.shape[1]

    @jax.checkpoint
    def per_tokens(args):
        xc, ic = args
        logits = jnp.einsum("td,tkd->tk", xc, jnp.take(head_rows, ic, axis=0), preferred_element_type=jnp.float32)
        weights = jax.nn.softmax(logits, axis=-1)
        rows = jnp.take(table, ic, axis=0)
        return jnp.einsum("tk,tkd->td", weights.astype(rows.dtype), rows, preferred_element_type=jnp.float32)

    chunk = min(_TOKEN_CHUNK_EMBED, n)
    pad = (-n) % chunk
    xs = jnp.pad(x, ((0, pad), (0, 0))).reshape(-1, chunk, d)
    ic = jnp.pad(ids, ((0, pad), (0, 0))).reshape(-1, chunk, k)
    return jax.lax.map(per_tokens, (xs, ic)).reshape(-1, d)[:n]


def draft_embedding(model, h):
    """e_t for every position of h [B, S, D] (local per batch shard; the vocabulary tables are gathered once)."""
    cfg = model.config
    vocab = cfg.vocab_size
    vp = -(-vocab // _VOCAB_CHUNK) * _VOCAB_CHUNK
    spec = P(gm._BATCH_AXES, None, None)
    w_head = reshard(model.output_proj, P(None, None))
    table = reshard(model.token_embed, P(None, None))

    def _local(h, w_head, table):
        b, s, d = h.shape
        flat = h.reshape(b * s, d)
        w_pad = jnp.pad(jax.lax.stop_gradient(w_head), ((0, 0), (0, vp - vocab)))
        ids = jax.lax.stop_gradient(_draft_ids(jax.lax.stop_gradient(flat), w_pad.astype(flat.dtype), model.draft_topk, vocab))
        return _soft_embedding(flat, ids, w_head.T.astype(flat.dtype), table.astype(flat.dtype)).astype(h.dtype).reshape(b, s, d)

    return shard_map(_local, mesh=get_abstract_mesh(), in_specs=(spec, P(None, None), P(None, None)), out_specs=spec,
                     check_vma=False)(reshard(h, spec), w_head, table)


def draft_candidates(model, h, k: int):
    """Top-k draft candidates for every position of h [B, S, D]: (softmax of their k logits [B, S, k], input embeddings
    [B, S, k, D]); ids as in draft_embedding, gradient through the selected logits and embedding rows."""
    cfg = model.config
    vocab = cfg.vocab_size
    vp = -(-vocab // _VOCAB_CHUNK) * _VOCAB_CHUNK
    spec = P(gm._BATCH_AXES, None, None)
    w_head = reshard(model.output_proj, P(None, None))
    table = reshard(model.token_embed, P(None, None))

    def _local(h, w_head, table):
        b, s, d = h.shape
        flat = h.reshape(b * s, d)
        w_pad = jnp.pad(jax.lax.stop_gradient(w_head), ((0, 0), (0, vp - vocab)))
        ids = jax.lax.stop_gradient(_draft_ids(jax.lax.stop_gradient(flat), w_pad.astype(flat.dtype), k, vocab))
        rows = jnp.take(w_head.T.astype(flat.dtype), ids, axis=0)
        logits = jnp.einsum("nd,nkd->nk", flat, rows, preferred_element_type=jnp.float32)
        emb = jnp.take(table.astype(flat.dtype), ids, axis=0)
        return jax.nn.softmax(logits, axis=-1).reshape(b, s, k), emb.reshape(b, s, k, d)

    return shard_map(_local, mesh=get_abstract_mesh(), in_specs=(spec, P(None, None), P(None, None)),
                     out_specs=(spec, P(gm._BATCH_AXES, None, None, None)), check_vma=False)(reshard(h, spec), w_head, table)


# ------------------------------------------------------------------------------------------------------------- model
class ForesightTransformer(gm.Transformer):
    a2_state: jax.Array
    a2_embed: jax.Array
    fusion_norm_h: gm.RMSNorm
    fusion_norm_u: gm.RMSNorm
    fusion_gate: jax.Array
    fusion_gate_bias: jax.Array
    fusion_out: jax.Array
    refiner: tuple
    refiner_norm: gm.RMSNorm | None
    refiner_gated_norm: gm.GatedNorm | None
    previous_fusion: PreviousPseudoFusion | None = None
    future_lambda: float = eqx.field(static=True, default=0.2)
    draft_topk: int = eqx.field(static=True, default=128)
    eod_id: int = eqx.field(static=True, default=-1)
    refiner_reuse: tuple = eqx.field(static=True, default=())
    candidates: int = eqx.field(static=True, default=1)
    fusion_position: str = eqx.field(static=True, default="pre_refiner")

    @staticmethod
    def init(cfg_or_vocab, config=None, *, key) -> "ForesightTransformer":
        base = gm.Transformer.init(cfg_or_vocab, config, key=key)
        cfg = base.config
        d, std = cfg.hidden_dim, cfg.initializer_std
        keys = random.split(random.fold_in(key, 20261026), 6)
        matrix = lambda k, shape: reshard(gm._init_weight(k, shape, std), P(None, None))
        fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
        reuse = tuple(int(i) for i in _SPEC["refiner_reuse"])
        if any(not 0 <= i < cfg.num_layers for i in reuse):
            raise ValueError(f"refiner_reuse {reuse} must index the {cfg.num_layers} backbone layers")
        return ForesightTransformer(
            **fields,
            a2_state=matrix(keys[0], (d, d)),
            a2_embed=matrix(keys[1], (d, d)),
            fusion_norm_h=gm.RMSNorm.init(d, cfg.layer_norm_eps),
            fusion_norm_u=gm.RMSNorm.init(d, cfg.layer_norm_eps),
            fusion_gate=matrix(keys[2], (2 * d, d)),
            fusion_gate_bias=jnp.full((d,), FUSION_GATE_BIAS, dtype=jnp.float32),
            fusion_out=matrix(keys[3], (d, d)),
            refiner=() if reuse else tuple(RefinerBlock.init(cfg, _SPEC["refiner_ffn"], key=k)
                                           for k in random.split(keys[4], _SPEC["refiner_layers"])),
            refiner_norm=None if reuse else gm.RMSNorm.init(d, cfg.layer_norm_eps),
            refiner_gated_norm=None if reuse else gm.GatedNorm.init(d, std, key=keys[5]),
            future_lambda=float(_SPEC["future_lambda"]),
            draft_topk=int(_SPEC["draft_topk"]),
            eod_id=int(_SPEC["eod_id"]),
            refiner_reuse=reuse,
            candidates=int(_SPEC["candidates"]),
            fusion_position=str(_SPEC.get("fusion_position", "pre_refiner")),
            previous_fusion=(PreviousPseudoFusion.init(d, 192, cfg.layer_norm_eps, std,
                             key=random.fold_in(key, 20261103))
                             if _SPEC.get("previous_fusion", False) else None),
        )

    def foresight(self, token_ids, mask=None, internals: bool = False):
        """(refined state for the final prediction, future state u, router metrics of both traversals); internals=True
        appends {h, e, a} (current state, draft embedding, hypothetical input) for tests."""
        if mask is None:
            mask = gm.AttentionMask.causal()
        cfg = self.config
        token_embedding = gm._embedding_gather(self.token_embed, token_ids)
        hidden = self.embed_gated_norm(self.embed_norm(token_embedding))
        segment_ids = None
        if isinstance(mask, gm.AttentionMask) and mask.segment_ids is not None:
            q_segment_ids = gm._batch_reshard(mask.segment_ids[0])
            segment_ids = (q_segment_ids, q_segment_ids)
        short_mask = gm.AttentionMask(is_causal=True, sliding_window=cfg.sliding_window, segment_ids=segment_ids)
        long_mask = gm.AttentionMask(is_causal=True, sliding_window=None, segment_ids=segment_ids)
        if cfg.remat_mode == "save_moe":
            remat_policy = jax.checkpoint_policies.save_only_these_names(*gm.MOE_REMAT_SAVE_NAMES)
        elif cfg.remat_mode == gm.OFFLOAD_CARRY_REMAT_MODE:
            remat_policy = jax.checkpoint_policies.save_and_offload_only_these_names(
                names_which_can_be_saved=[gm.MOE_OUTPUT_REMAT_NAME], names_which_can_be_offloaded=[gm.LAYER_CARRY_REMAT_NAME],
                offload_src="device", offload_dst="pinned_host")
        else:
            remat_policy = None
        mask_schedule = gm._long_layer_schedule(cfg.num_layers, cfg.global_every)
        batch_size, seq_len = hidden.shape[0], hidden.shape[1]
        long_lb, valid = gm.fa4_cute_segment_bounds(long_mask, batch_size=batch_size, seq_len=seq_len, sliding_window=None)
        short_lb, _ = gm.fa4_cute_segment_bounds(short_mask, batch_size=batch_size, seq_len=seq_len,
                                                 sliding_window=cfg.sliding_window)
        bounds_spec = P(gm._BATCH_AXES, None)
        long_lb, short_lb, valid = (reshard(x, bounds_spec) for x in (long_lb, short_lb, valid))
        # The hypothetical token sits at t + 1, so a windowed layer's view starts one key later. Marin's reference
        # attention ignores the window bounds, so the reference path keeps the segment bounds for every layer.
        if cfg.attention_implementation == "reference" or cfg.sliding_window is None:
            hyp_short_lb = long_lb
        else:
            hyp_short_lb = jnp.maximum(short_lb, jnp.arange(seq_len, dtype=short_lb.dtype)[None, :] + 2 - cfg.sliding_window)

        def _current(carry, xs):
            layer, flag = xs
            use_long = jnp.asarray(flag, dtype=jnp.bool_)
            layer_mask = long_mask.with_fa4_bounds(jnp.where(use_long, long_lb, short_lb), valid)
            out, stats, cache = eqx.filter_checkpoint(_block_current, policy=remat_policy)(layer, carry, layer_mask, use_long, use_long)
            return out, (stats, cache)

        hidden, (stats_current, caches) = jax.lax.scan(_current, hidden, xs=(self.stacked_blocks.stacked, mask_schedule))
        h = self.final_gated_norm(self.final_norm(hidden))

        e, probs = None, None
        ha = jnp.einsum("bsd,de->bse", h, self.a2_state)
        if self.candidates > 1:
            probs, cand = draft_candidates(self, h, self.candidates)
            inputs = [ha * jax.nn.sigmoid(jnp.einsum("bsd,de->bse", cand[:, :, c], self.a2_embed))
                      for c in range(self.candidates)]
        else:
            e = draft_embedding(self, h)
            inputs = [ha * jax.nn.sigmoid(jnp.einsum("bsd,de->bse", e, self.a2_embed))]

        def _hypothetical(carry, xs):
            layer, flag, cache = xs
            use_long = jnp.asarray(flag, dtype=jnp.bool_)
            lb = jnp.where(use_long, long_lb, hyp_short_lb)
            layer_mask = long_mask.with_fa4_bounds(lb, valid)
            return eqx.filter_checkpoint(_block_hypothetical, policy=remat_policy)(
                layer, carry, cache, layer_mask, lb, valid, use_long, use_long)

        futures, stats_hyp = [], []
        for a in inputs:
            hidden_h, stats = jax.lax.scan(_hypothetical, a, xs=(self.stacked_blocks.stacked, mask_schedule, caches))
            futures.append(self.final_gated_norm(self.final_norm(hidden_h)))
            stats_hyp.append(stats)
        if probs is None:
            u = futures[0]
        else:
            u = sum(probs[..., c, None] * futures[c].astype(jnp.float32) for c in range(len(futures))).astype(futures[0].dtype)

        # Rematerialize this pointwise fusion block, preserving the source's
        # logical microbatches/QB statistics and complete gradients on H10080GB.
        fuse = eqx.filter_checkpoint(self.fuse_main) if self.previous_fusion is not None else self.fuse_main
        x, fusion_input = fuse(h, u, token_embedding, token_ids, valid,
                              q_segment_ids if segment_ids is not None else None)
        stats_ref = []
        if self.refiner_reuse:
            with jax.ensure_compile_time_eval():
                long_flags = [bool(f) for f in np.asarray(gm._long_layer_schedule(cfg.num_layers, cfg.global_every))]
            for layer_id in self.refiner_reuse:
                block = _layer_slice(self.stacked_blocks.stacked, layer_id)
                cache = _layer_slice(caches, layer_id)
                layer_mask = long_mask.with_fa4_bounds(long_lb if long_flags[layer_id] else short_lb, valid)
                flag = jnp.asarray(long_flags[layer_id])
                x, stats = eqx.filter_checkpoint(_block_reuse, policy=remat_policy)(block, x, cache, layer_mask, flag, flag)
                stats_ref.append(jax.tree.map(lambda s: s[None], stats))
            refined = self.final_gated_norm(self.final_norm(x))
        else:
            n_ref = len(self.refiner)
            for i, block in enumerate(self.refiner):
                is_long = (i + 1) % cfg.global_every == 0 or i == n_ref - 1
                layer_mask = long_mask.with_fa4_bounds(long_lb if is_long else short_lb, valid)
                flag = jnp.asarray(is_long)
                x = eqx.filter_checkpoint(lambda b, x_, m, f: b(x_, m, f, f), policy=remat_policy)(block, x, layer_mask, flag)
            refined = self.refiner_gated_norm(self.refiner_norm(x))

        refined_before_private = refined
        if self.previous_fusion is not None and self.fusion_position == "post_refiner":
            # Same shifted raw pseudo/token module and initialization as PRE.
            # Raw R/U, native current fusion and the whole refiner above stay
            # untouched. The residual base is the final native readout state.
            refined = eqx.filter_checkpoint(self.fuse_previous)(
                refined, u, token_embedding, token_ids, valid,
                q_segment_ids if segment_ids is not None else None)

        stacked = jax.tree.map(lambda *parts: jnp.concatenate(parts, axis=0), stats_current, *stats_hyp, *stats_ref)
        reduced = gm.reduce_moe_routing_stats(stacked, num_experts=cfg.num_experts, num_experts_per_token=cfg.num_experts_per_token)
        # Every MoE call of a step (current, each hypothetical, each reused refiner layer) estimates its layer's QB beta;
        # a layer's bias update is the mean of its calls' estimates.
        layer_of = np.asarray(list(range(cfg.num_layers)) * (1 + len(stats_hyp)) + list(self.refiner_reuse))
        average = np.eye(cfg.num_layers, dtype=np.float32)[layer_of].T
        average /= average.sum(axis=1, keepdims=True)
        qb_beta = jnp.einsum("ln,ne->le", jnp.asarray(average), reduced["qb_beta"].astype(jnp.float32)).astype(reduced["qb_beta"].dtype)
        router_metrics = {
            "routing_entropy_per_layer": reduced["routing_entropy"],
            "routing_counts_per_layer": reduced["routing_counts"],
            "load_balancing_loss_per_layer": reduced["load_balancing_loss"],
            "router_z_loss_per_layer": reduced["router_z_loss"],
            "qb_beta_per_layer": qb_beta,
            "capacity_overflow_per_layer": stacked["capacity_overflow"],
            "sender_capacity_overflow_per_layer": stacked["sender_capacity_overflow"],
            "receiver_capacity_overflow_per_layer": stacked["receiver_capacity_overflow"],
            "skipped_assignments_per_layer": stacked["skipped_assignments"],
            "margin_min_per_layer": stacked["margin_min"],
            "margin_max_per_layer": stacked["margin_max"],
        }
        if internals:
            return refined, u, router_metrics, {"h": h, "fusion_input": fusion_input, "e": e, "a": inputs[0], "inputs": inputs, "futures": futures,
                                                "probs": probs, "refined_before_private": refined_before_private}
        return refined, u, router_metrics

    def fuse_main(self, h, u, embedding, token_ids, valid, segment_ids):
        fusion_input = h
        if self.previous_fusion is not None and self.fusion_position == "pre_refiner":
            fusion_input = self.fuse_previous(h, u, embedding, token_ids, valid, segment_ids)
        hn, un = self.fusion_norm_h(fusion_input), self.fusion_norm_u(u)
        gate = jax.nn.sigmoid(jnp.einsum("bsd,de->bse", jnp.concatenate([hn, un], axis=-1), self.fusion_gate)
                              + self.fusion_gate_bias.astype(hn.dtype))
        return fusion_input + gate * jnp.einsum("bsd,de->bse", un, self.fusion_out), fusion_input

    def fuse_previous(self, current, u, embedding, token_ids, valid, segment_ids):
        previous, enabled = previous_raw_states(u, token_ids, valid, self.eod_id, segment_ids)
        return self.previous_fusion(current, previous, embedding, enabled)

    def __call__(self, token_ids, mask=None):
        refined, _, router_metrics = self.foresight(token_ids, mask)
        return refined, router_metrics

    def next_token_loss(self, token_ids, loss_weight, *, mask=None, reduction="mean", logsumexp_weight=None,
                        loss_dtype=jnp.float32, return_router_metrics=False):
        refined, u, router_metrics = self.foresight(token_ids, mask=mask)
        labels = jnp.pad(token_ids[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32)
        loss_weight = loss_weight.astype(loss_dtype)
        block = self.config.ce_grad_in_forward_token_block_size if reduction != "none" else None

        def ce(hidden, targets, weight, red, z):
            return gm.fused_linear_softmax_cross_entropy_loss(
                hidden, self.output_proj, targets, weight=weight, reduction=red, logsumexp_weight=z, dtype=loss_dtype,
                implementation=None if block is not None else "xla_fast_bwd",
                block_sizes=None if block is not None else gm._CE_BLOCK_SIZES,
                grad_in_forward_token_block_size=block,
            )

        final = ce(refined, labels, loss_weight, reduction, logsumexp_weight)
        if reduction == "none":
            return final
        loss, future = final, None
        if self.future_lambda > 0:
            future_labels = jnp.pad(token_ids[:, 2:], ((0, 0), (0, 2))).astype(jnp.int32)
            next_weight = jnp.pad(loss_weight[:, 1:], ((0, 0), (0, 1)))
            future_weight = loss_weight * next_weight * (token_ids != self.eod_id) * (labels != self.eod_id)
            future = ce(u, future_labels, future_weight.astype(loss_dtype), reduction, None)
            loss = final + self.future_lambda * future
        if not return_router_metrics:
            return loss
        metrics = gm._summarize_router_metrics(router_metrics)
        metrics["train/cross_entropy_loss"] = final
        if future is not None:
            metrics["train/future_cross_entropy_loss"] = future
        n_calls = router_metrics["router_z_loss_per_layer"].shape[0]
        metrics["train/router/z_loss_logging_only"] = jnp.sum(router_metrics["router_z_loss_per_layer"]) / n_calls
        if self.config.report_capacity_overflow:
            metrics[gm.MOE_DROPPED_ASSIGNMENTS_METRIC] = router_metrics["capacity_overflow_per_layer"]
            metrics[gm.MOE_SENDER_DROPPED_ASSIGNMENTS_METRIC] = router_metrics["sender_capacity_overflow_per_layer"]
            metrics[gm.MOE_RECEIVER_DROPPED_ASSIGNMENTS_METRIC] = router_metrics["receiver_capacity_overflow_per_layer"]
            metrics[gm.MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC] = router_metrics["skipped_assignments_per_layer"]
            metrics[gm.MOE_VALID_ASSIGNMENTS_METRIC] = jnp.sum(router_metrics["routing_counts_per_layer"], axis=-1, dtype=jnp.int32)
        return loss, metrics


def install(*, future_lambda: float, eod_id: int, draft_topk: int = 128, refiner_layers: int = 3, refiner_ffn: int = 3072,
            refiner_reuse: tuple = (), candidates: int = 1, previous_fusion: bool = False,
            fusion_position: str = "pre_refiner") -> None:
    import experiments.grug.moe_hero_ep.train as grug_train

    if grug_train.Transformer is not gm.Transformer:
        raise RuntimeError("another model patch is already installed")
    if fusion_position not in {"pre_refiner", "post_refiner"}:
        raise ValueError(f"Unsupported fusion position: {fusion_position}")
    _SPEC.update(future_lambda=future_lambda, eod_id=eod_id, draft_topk=draft_topk, refiner_layers=refiner_layers,
                 refiner_ffn=refiner_ffn, refiner_reuse=tuple(refiner_reuse), candidates=candidates,
                 previous_fusion=previous_fusion, fusion_position=fusion_position)
    grug_train.Transformer = ForesightTransformer
    drop_metrics, compute_flops = grug_train._drop_metrics, grug_train._compute_flops

    # MoE calls per step: current + one per candidate's hypothetical traversal over every layer, plus reused layers.
    def calls(num_layers: int) -> int:
        return (1 + candidates) * num_layers + len(refiner_reuse)

    def _drop_metrics(*args, num_layers: int, **kwargs):
        return drop_metrics(*args, num_layers=calls(num_layers), **kwargs)

    def _compute_flops(*, model_config):
        return compute_flops(model_config=dataclasses.replace(model_config, num_layers=calls(model_config.num_layers)))

    grug_train._drop_metrics = _drop_metrics
    grug_train._compute_flops = _compute_flops
