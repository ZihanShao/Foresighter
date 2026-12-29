"""Residual from the previous raw forecast. The paper model applies it after refinement."""
import equinox as eqx
import jax
import jax.numpy as jnp
from jax import random
from jax.sharding import PartitionSpec as P, reshard
import experiments.grug.moe_hero_ep.model as gm


class PreviousPseudoFusion(eqx.Module):
    norm_r: gm.RMSNorm
    norm_u: gm.RMSNorm
    norm_e: gm.RMSNorm
    gate: jax.Array
    value: jax.Array
    output: jax.Array

    @staticmethod
    def init(width, bottleneck, eps, std, *, key):
        kg, kv = random.split(key)
        return PreviousPseudoFusion(
            gm.RMSNorm.init(width, eps), gm.RMSNorm.init(width, eps), gm.RMSNorm.init(width, eps),
            reshard(gm._init_weight(kg, (3 * width, bottleneck), std), P(None, None)),
            reshard(gm._init_weight(kv, (3 * width, bottleneck), std), P(None, None)),
            reshard(jnp.zeros((bottleneck, width), jnp.float32), P(None, None)))

    def __call__(self, real, previous_raw_pseudo, embedding, has_previous):
        s = jnp.concatenate((self.norm_r(real), self.norm_u(previous_raw_pseudo), self.norm_e(embedding)), axis=-1)
        a = jax.nn.silu(jnp.einsum('...d,db->...b', s, self.gate))
        a = a * jnp.einsum('...d,db->...b', s, self.value)
        delta = jnp.einsum('...b,bd->...d', a, self.output)
        return real + jnp.where(has_previous[..., None], delta, jnp.zeros_like(delta))


def previous_raw_states(raw_pseudo, token_ids, valid, eod_id, segment_ids=None):
    """Shift actual neighboring positions; mask the WHOLE residual at boundaries."""
    previous = jnp.concatenate((jnp.zeros_like(raw_pseudo[:, :1]), raw_pseudo[:, :-1]), axis=1)
    adjacent = valid[:, 1:].astype(jnp.bool_) & valid[:, :-1].astype(jnp.bool_)
    adjacent = adjacent & (token_ids[:, :-1] != eod_id)
    if segment_ids is not None:
        adjacent = adjacent & (segment_ids[:, 1:] == segment_ids[:, :-1])
    enabled = jnp.concatenate((jnp.zeros_like(valid[:, :1], dtype=jnp.bool_), adjacent), axis=1)
    return previous, enabled
