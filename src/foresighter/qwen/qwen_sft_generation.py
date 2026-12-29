"""Independent greedy-evaluation cache for the sealed three SFT conditions.

Real DeltaNet state/conv and attention KV are committed once per real token.
Hypotheses are temporary; Loop/refiner own only a query-convolution history.
This module never changes training code or imports an optimizer/queue runner.
CPU tests and a subsequent real-checkpoint CUDA qualification are separate.
"""
import math
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as native

from .qwen_prefix_state import delta_project, delta_finish, attention_project, attention_finish
from .qwen_training_kernels import norm2


def _tail(raw, width):
    if not width:
        return raw[..., :0].clone()
    return F.pad(raw, (max(0, width - raw.shape[-1]), 0))[..., -width:].clone()


def _conv(module, history, raw, *, query_only=False):
    weight = module.conv1d.weight[:module.key_dim] if query_only else module.conv1d.weight
    joined = torch.cat((history, raw), -1)
    output = F.silu(F.conv1d(joined, weight, groups=raw.shape[1])).transpose(1, 2)
    return output, _tail(joined, module.conv_kernel_size - 1)


def _recurrent(module, x, projection, state):
    """One native-normalized delta update; inputs are never mutated in place."""
    query = norm2(projection['q']) / math.sqrt(module.head_k_dim)
    key = norm2(projection['k'])
    value = projection['v'].float()
    decayed = state * projection['g'][:, 0].float().exp()[..., None, None]
    prediction = torch.einsum('bthk,bhkv->bthv', key, decayed)
    correction = projection['beta'].float()[..., None] * (value - prediction)
    updated = decayed + torch.einsum('bthk,bthv->bhkv', key, correction)
    core = torch.einsum('bthk,bhkv->bthv', query, updated).to(projection['v'].dtype)
    return delta_finish(module, core, x), updated


def _final_state(memory, length):
    """Recover only the final real state, not a per-position recurrent tape.

    This extra scan is prefill cache-initialization work and must be counted in
    timing. It avoids changing the sealed training mixer's return interface.
    """
    q, k, v, g, beta = (memory[n][:, :length].contiguous() for n in ('q', 'k', 'v', 'g', 'beta'))
    if q.device.type == 'cpu':
        _, state = native.torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64,
            output_final_state=True, use_qk_l2norm_in_kernel=True)
    else:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        _, state = chunk_gated_delta_rule(q, k, v, g, beta,
            output_final_state=True, use_qk_l2norm_in_kernel=True)
    return state.float()


class CachedQwenSFT:
    """Equal-length unpadded requests; each worker normally uses batch one.

    ``prefill`` consumes the whole prompt. ``append`` consumes exactly its one
    supplied real token and returns the next-token logits. No speculative
    token is committed. Reset between independent requests; packing is refused.
    """
    def __init__(self, model, *, max_context=32768):
        if model.condition not in ('BASELINE', 'LOOP_KV_REUSE', 'FORESIGHT_POST'):
            raise ValueError('Only the three authorized SFT conditions are supported')
        if model.training:
            raise ValueError('Generation requires an independently loaded eval model')
        if not 1 <= max_context <= 32768:
            raise ValueError('Preserve the qualified 32K context limit')
        self.model, self.max_context = model, max_context
        self.reset()

    def reset(self):
        self.length = 0
        self.batch = None
        self.real = []
        self.query_history = {}
        self.previous_raw_u = None
        self.last_hidden = self.last_raw_u = None
        self.usable = False

    def _remember_real(self, layer, memory, length):
        if layer.layer_type == 'linear_attention':
            return {'state': _final_state(memory, length),
                    'history': _tail(memory['raw'][..., :length], layer.linear_attn.conv_kernel_size - 1)}
        return {'k': memory['k'][..., :length, :].clone(),
                'v': memory['v'][..., :length, :].clone()}

    def _remember_query(self, layer, hidden, site, length):
        if layer.layer_type != 'linear_attention':
            return
        module = layer.linear_attn
        x = layer.input_layernorm(hidden)
        raw = F.linear(x, module.in_proj_qkv.weight[:module.key_dim]).transpose(1, 2)
        self.query_history[site] = _tail(raw[..., :length], module.conv_kernel_size - 1)

    @torch.no_grad()
    def prefill(self, input_ids):
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.max_context:
            raise ValueError('Require nonempty unpadded [batch,prompt] within context')
        self.reset()
        length = input_ids.shape[1]
        # The sealed CUDA hypothetical Flex backend requires aligned slots;
        # right-padding is causal and never becomes committed cache/history.
        slots = (length + 127) // 128 * 128 if input_ids.device.type == 'cuda' else length
        ids = F.pad(input_ids, (0, slots - length), value=0)
        model, base = self.model, self.model.backbone.model
        embedding = base.embed_tokens(ids)
        positions = torch.arange(slots, device=ids.device)[None].expand(ids.shape[0], -1)
        rope = base.rotary_emb(embedding, positions)
        hidden, memories = embedding, []
        for layer in base.layers:
            hidden, memory = model.call_layer(layer, hidden, rope, 'real')
            memories.append(memory)
            self.real.append(self._remember_real(layer, memory, length))
        real = base.norm(hidden)
        raw_u = None
        if model.condition == 'BASELINE':
            final = real
        elif model.condition == 'LOOP_KV_REUSE':
            hidden = real
            for index, (layer, memory) in enumerate(zip(base.layers, memories, strict=True)):
                self._remember_query(layer, hidden, ('loop', index), length)
                hidden, _ = model.call_layer(layer, hidden, rope, 'refine', memory)
            final = base.norm(hidden)
        else:
            soft = model.bounded_draft(real)
            hyp = model.a2_state(real) * torch.sigmoid(model.a2_embed(soft))
            hypothetical_rope = base.rotary_emb(embedding, positions + 1)
            for layer, memory in zip(base.layers, memories, strict=True):
                hyp, _ = model.call_layer(layer, hyp, hypothetical_rope, 'hyp', memory)
            raw_u = base.norm(hyp)
            hn, un = model.fusion_norm_h(real), model.fusion_norm_u(raw_u)
            fused = real + torch.sigmoid(model.fusion_gate(torch.cat((hn, un), -1))) * model.fusion_out(un)
            for site, index in enumerate(model.foresight_config.refiner_reuse):
                layer = base.layers[index]
                self._remember_query(layer, fused, ('refiner', site), length)
                fused, _ = model.call_layer(layer, fused, rope, 'refine', memories[index])
            before_post = base.norm(fused)
            valid = positions < length
            final = model.previous_fusion(before_post, raw_u, embedding, valid, torch.zeros_like(ids))
            self.previous_raw_u = raw_u[:, length-1:length].clone()
        self.length, self.batch, self.usable = length, input_ids.shape[0], True
        self.last_hidden = final[:, length-1:length].clone()
        self.last_raw_u = raw_u[:, length-1:length].clone() if raw_u is not None else None
        return model.backbone.lm_head(self.last_hidden)[:, 0]

    def _delta(self, module, x, memory, mode, site):
        if mode in ('real', 'hyp'):
            raw = module.in_proj_qkv(x).transpose(1, 2)
            mixed, next_history = _conv(module, memory['history'], raw)
            projected = delta_project(module, x, convolved=mixed, raw_projection=raw)
            out, state = _recurrent(module, x, projected, memory['state'])
            if mode == 'real':
                memory.update(state=state, history=next_history)
            return out
        raw = F.linear(x, module.in_proj_qkv.weight[:module.key_dim]).transpose(1, 2)
        mixed, history = _conv(module, self.query_history[site], raw, query_only=True)
        self.query_history[site] = history
        query = mixed.reshape(*x.shape[:2], module.num_k_heads, module.head_k_dim)
        if module.num_v_heads > module.num_k_heads:
            query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, 2)
        query = norm2(query) / math.sqrt(module.head_k_dim)
        core = torch.einsum('bthk,bhkv->bthv', query, memory['state']).to(raw.dtype)
        return delta_finish(module, core, x)

    def _attention(self, module, x, rope, memory, mode):
        if mode == 'refine':
            raw = module.q_proj(x).view(*x.shape[:2], -1, module.head_dim * 2)
            query, gate = raw.chunk(2, -1)
            query = module.q_norm(query.reshape(*x.shape[:2], -1, module.head_dim)).transpose(1, 2)
            query, _ = native.apply_rotary_pos_emb(query, query, *rope)
            gate = gate.reshape(*x.shape[:2], -1)
            key, value = memory['k'], memory['v']
        else:
            query, key, value, gate = attention_project(module, x, rope)
            query, key = query.to(value.dtype), key.to(value.dtype)
            key, value = torch.cat((memory['k'], key), -2), torch.cat((memory['v'], value), -2)
            if mode == 'real':
                memory.update(k=key, v=value)
        # Exactly the committed real prefix, plus this hypothesis's temporary
        # own KV for mode=hyp. All positions are valid for the one query.
        core = F.scaled_dot_product_attention(query.to(value.dtype), key, value,
            is_causal=False, scale=module.scaling, enable_gqa=True)
        return attention_finish(module, core, gate)

    def _layer(self, layer, hidden, rope, mode, memory, site=None):
        x = layer.input_layernorm(hidden)
        if layer.layer_type == 'linear_attention':
            out = self._delta(layer.linear_attn, x, memory, mode, site)
        else:
            out = self._attention(layer.self_attn, x, rope, memory, mode)
        hidden = hidden + out
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    @torch.no_grad()
    def append(self, input_ids):
        if not self.usable or input_ids.shape != (self.batch, 1) or self.length >= self.max_context:
            raise ValueError('Require a usable prompt cache and exactly one real token per request')
        try:
            model, base = self.model, self.model.backbone.model
            embedding = base.embed_tokens(input_ids)
            position = torch.full_like(input_ids, self.length)
            rope = base.rotary_emb(embedding, position)
            hidden = embedding
            for layer, memory in zip(base.layers, self.real, strict=True):
                hidden = self._layer(layer, hidden, rope, 'real', memory)
            real, raw_u = base.norm(hidden), None
            if model.condition == 'BASELINE':
                final = real
            elif model.condition == 'LOOP_KV_REUSE':
                hidden = real
                for index, (layer, memory) in enumerate(zip(base.layers, self.real, strict=True)):
                    hidden = self._layer(layer, hidden, rope, 'refine', memory, ('loop', index))
                final = base.norm(hidden)
            else:
                soft = model.draft(real)[0]
                hyp = model.a2_state(real) * torch.sigmoid(model.a2_embed(soft))
                hypothetical_rope = base.rotary_emb(embedding, position + 1)
                for layer, memory in zip(base.layers, self.real, strict=True):
                    hyp = self._layer(layer, hyp, hypothetical_rope, 'hyp', memory)
                raw_u = base.norm(hyp)
                hn, un = model.fusion_norm_h(real), model.fusion_norm_u(raw_u)
                fused = real + torch.sigmoid(model.fusion_gate(torch.cat((hn, un), -1))) * model.fusion_out(un)
                for site, index in enumerate(model.foresight_config.refiner_reuse):
                    fused = self._layer(base.layers[index], fused, rope, 'refine', self.real[index], ('refiner', site))
                before_post = base.norm(fused)
                # Reuse the exact sealed PreviousPseudoFusion implementation.
                # The dummy preceding real/embedding positions are pointwise;
                # only its preceding raw-u is read by the selected second row.
                pair_h = torch.cat((torch.zeros_like(before_post), before_post), 1)
                pair_u = torch.cat((self.previous_raw_u, raw_u), 1)
                pair_e = torch.cat((torch.zeros_like(embedding), embedding), 1)
                valid = torch.ones(input_ids.shape[0], 2, device=input_ids.device, dtype=torch.bool)
                docs = torch.zeros(input_ids.shape[0], 2, device=input_ids.device, dtype=torch.long)
                final = model.previous_fusion(pair_h, pair_u, pair_e, valid, docs)[:, 1:2]
                self.previous_raw_u = raw_u.clone()
            self.length += 1
            self.last_hidden, self.last_raw_u = final, raw_u
            return model.backbone.lm_head(final)[:, 0]
        except BaseException:
            # Never reuse a partially advanced layer cache after an exception.
            self.usable = False
            raise
