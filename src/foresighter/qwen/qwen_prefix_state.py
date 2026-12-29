"""Functional CPU reference mixers for independently rooted Qwen hypotheses.

No mutable generation cache is used. Native PyTorch delta kernels are retained;
full attention is an explicit small-sequence reference, not a32K GPU backend.
"""
import math
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


def l2(x):
    return x*torch.rsqrt(x.square().sum(-1,keepdim=True)+1e-6)


def delta_scan(query,key,value,g,beta,initial_state=None,*,normalize=False,final=False):
    if query.device.type!='cpu':
        raise NotImplementedError('This integration backend is CPU-qualified only; CUDA requires separate qualification')
    return qwen.torch_chunk_gated_delta_rule(query,key,value,g,beta,chunk_size=64,
        initial_state=initial_state,output_final_state=final,use_qk_l2norm_in_kernel=normalize)


def delta_hyp_read(real,hyp):
    """Read each real S_t with q_eff; hypothetical states never enter the scan."""
    q=l2(hyp['q'])/math.sqrt(hyp['q'].shape[-1]);k=l2(hyp['k'])
    dot=(q*k).sum(-1);beta=hyp['beta']
    qeff=hyp['g'].exp()[...,None]*(q-beta[...,None]*dot[...,None]*k)
    read,_=delta_scan(qeff*math.sqrt(q.shape[-1]),l2(real['k']),real['v'],real['g'],real['beta'],real.get('initial'))
    return read+beta[...,None]*dot[...,None]*hyp['v']


def delta_project(module,x,*,convolved=None,raw_projection=None):
    raw=module.in_proj_qkv(x).transpose(1,2)if raw_projection is None else raw_projection
    mixed=F.silu(module.conv1d(raw)[:,:,:x.shape[1]]).transpose(1,2)if convolved is None else convolved
    q,k,v=torch.split(mixed,[module.key_dim,module.key_dim,module.value_dim],-1)
    q=q.reshape(*x.shape[:2],module.num_k_heads,module.head_k_dim)
    k=k.reshape_as(q);v=v.reshape(*x.shape[:2],module.num_v_heads,module.head_v_dim)
    repeats=module.num_v_heads//module.num_k_heads
    if repeats>1:q=q.repeat_interleave(repeats,2);k=k.repeat_interleave(repeats,2)
    return {'q':q,'k':k,'v':v,'raw':raw,
        'g':-module.A_log.float().exp()*F.softplus(module.in_proj_a(x).float()+module.dt_bias),
        'beta':module.in_proj_b(x).sigmoid()}


def delta_finish(module,core,x):
    z=module.in_proj_z(x).reshape(-1,module.head_v_dim)
    out=module.norm(core.reshape(-1,module.head_v_dim),z).reshape(*x.shape[:2],-1)
    return module.out_proj(out)


def delta_real(module,x):
    memory=delta_project(module,x)
    core,_=delta_scan(memory['q'],memory['k'],memory['v'],memory['g'],memory['beta'],normalize=True)
    return delta_finish(module,core,x),memory


def hypothetical_convolution(module,real_raw,hyp_raw):
    width=module.conv_kernel_size
    if width==1:windows=hyp_raw[...,None]
    else:
        history=F.pad(real_raw,(width-2,0)).unfold(-1,width-1,1)
        windows=torch.cat([history,hyp_raw[...,None]],-1)
    return F.silu((windows*module.conv1d.weight[:,0][None,:,None,:]).sum(-1)).transpose(1,2)


def delta_hyp(module,x,memory):
    raw=module.in_proj_qkv(x).transpose(1,2)
    mixed=hypothetical_convolution(module,memory['raw'],raw)
    hyp=delta_project(module,x,convolved=mixed,raw_projection=raw)
    return delta_finish(module,delta_hyp_read(memory,hyp),x)


def delta_refine(module,x,memory):
    """Candidate definition: query's OWN causal refiner-stream conv, read real S_t.

    Shared Q rows/convolution weights only; no new K/V/decay/beta update and no
    write to real recurrent/conv memory. A fresh query history per reuse site.
    """
    qraw=F.linear(x,module.in_proj_qkv.weight[:module.key_dim]).transpose(1,2)
    qconv=F.silu(F.conv1d(qraw,module.conv1d.weight[:module.key_dim],
        padding=module.conv_kernel_size-1,groups=module.key_dim)[:,:,:x.shape[1]]).transpose(1,2)
    query=qconv.reshape(*x.shape[:2],module.num_k_heads,module.head_k_dim)
    if module.num_v_heads>module.num_k_heads:
        query=query.repeat_interleave(module.num_v_heads//module.num_k_heads,2)
    # Native kernel supplies the one head scale; no re-normalization of keys.
    core,_=delta_scan(l2(query),l2(memory['k']),memory['v'],memory['g'],memory['beta'])
    return delta_finish(module,core,x)


def attention_project(module,x,rope):
    shape=(*x.shape[:2],-1,module.head_dim)
    raw=module.q_proj(x).view(*x.shape[:2],-1,module.head_dim*2)
    query,gate=torch.chunk(raw,2,-1)
    query=module.q_norm(query.reshape(shape)).transpose(1,2)
    key=module.k_norm(module.k_proj(x).view(shape)).transpose(1,2)
    value=module.v_proj(x).view(shape).transpose(1,2)
    query,key=qwen.apply_rotary_pos_emb(query,key,*rope)
    return query,key,value,gate.reshape(*x.shape[:2],-1)


def attention_finish(module,out,gate):
    out=out.transpose(1,2).contiguous().reshape(*gate.shape)
    return module.o_proj(out*torch.sigmoid(gate))


def repeat_kv(module,tensor):
    return qwen.repeat_kv(tensor,module.num_key_value_groups)


def causal_scores(module,query,key):
    scores=query@repeat_kv(module,key).transpose(-1,-2)*module.scaling
    t=query.shape[-2]
    mask=torch.ones(t,t,device=query.device,dtype=torch.bool).triu(1)
    return scores.masked_fill(mask,float('-inf'))


def attention_real(module,x,rope):
    query,key,value,gate=attention_project(module,x,rope)
    weights=F.softmax(causal_scores(module,query,key),dim=-1,dtype=torch.float32).to(query.dtype)
    return attention_finish(module,weights@repeat_kv(module,value),gate),{'k':key,'v':value}


def attention_hyp(module,x,rope,memory):
    query,key,value,gate=attention_project(module,x,rope)
    prefix=causal_scores(module,query,memory['k'])
    own=(query*repeat_kv(module,key)).sum(-1,keepdim=True)*module.scaling
    # Exactly one normalization over real prefix plus THIS root's own KV.
    weights=F.softmax(torch.cat([prefix,own],-1),dim=-1,dtype=torch.float32).to(query.dtype)
    out=weights[...,:-1]@repeat_kv(module,memory['v'])+weights[...,-1:]*repeat_kv(module,value)
    return attention_finish(module,out,gate)


def attention_refine(module,x,rope,memory):
    # Read-only refinement computes only its own query/gate, not new K/V.
    raw=module.q_proj(x).view(*x.shape[:2],-1,module.head_dim*2)
    query,gate=torch.chunk(raw,2,-1)
    query=module.q_norm(query.reshape(*x.shape[:2],-1,module.head_dim)).transpose(1,2)
    query,_=qwen.apply_rotary_pos_emb(query,query,*rope)
    gate=gate.reshape(*x.shape[:2],-1)
    weights=F.softmax(causal_scores(module,query,memory['k']),dim=-1,dtype=torch.float32).to(query.dtype)
    return attention_finish(module,weights@repeat_kv(module,memory['v']),gate)


def layer_step(layer,hidden,rope,*,mode,memory=None):
    x=layer.input_layernorm(hidden);saved=None
    if layer.layer_type=='linear_attention':
        if mode=='real':out,saved=delta_real(layer.linear_attn,x)
        elif mode=='hyp':out=delta_hyp(layer.linear_attn,x,memory)
        else:out=delta_refine(layer.linear_attn,x,memory)
    else:
        if mode=='real':out,saved=attention_real(layer.self_attn,x,rope)
        elif mode=='hyp':out=attention_hyp(layer.self_attn,x,rope,memory)
        else:out=attention_refine(layer.self_attn,x,rope,memory)
    hidden=hidden+out
    hidden=hidden+layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden,saved
