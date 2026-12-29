"""Post-refinement readout at the next position with a localized forecast edit."""
import equinox as eqx
import jax.numpy as jnp
import experiments.grug.moe_hero_ep.model as gm
from .native import foresight_model as fm

@eqx.filter_jit
def post_aligned(m,st,previous):
    # Marin expects an already aligned 3-D input. Refinement is the intact
    # original from encode_all, never the result of a neighboring intervention.
    return m.previous_fusion(st[7],previous,gm._embedding_gather(m.token_embed,st[0]),st[4])


@eqx.filter_jit
def reuse(m,st,raw,edit):
    ids,seg,valid,_,enabled,u,prev,_,_,_=st
    localized=jnp.where(edit[...,None],raw,u)
    shifted,allowed=fm.previous_raw_states(localized,ids,valid,m.eod_id,seg)
    return (post_aligned(m,st,shifted),jnp.max(jnp.abs(shifted[:,1:]-localized[:,:-1])),
            jnp.all(allowed==enabled))
