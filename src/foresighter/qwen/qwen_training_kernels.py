"""Functional long-sequence training mixers; CUDA qualification is separate.

Real histories remain differentiable. A hypothesis contributes only its own local
update. No recurrent-state tape or dense T-by-T mask is built on CUDA.
"""
from functools import lru_cache
import math
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as native
from .qwen_prefix_state import delta_project,delta_finish,attention_project,attention_finish


def norm2(x):
    y=x.float();return y*torch.rsqrt(y.square().sum(-1,keepdim=True)+1e-6)


def scan(q,k,v,g,beta,*,normalize=False,scale=None):
    if q.device.type=='cpu':
        # Installed native torch scan always supplies 1/sqrt(K).
        if scale is not None:q=q*(scale*math.sqrt(q.shape[-1]))
        return native.torch_chunk_gated_delta_rule(q,k,v,g,beta,chunk_size=64,
            use_qk_l2norm_in_kernel=normalize,output_final_state=False)[0]
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    return chunk_gated_delta_rule(q.contiguous(),k.contiguous(),v.contiguous(),g.contiguous(),beta.contiguous(),
        scale=scale,initial_state=None,output_final_state=False,use_qk_l2norm_in_kernel=normalize)[0]


def independent_conv(module,real_raw,own_raw):
    w=module.conv_kernel_size
    if w==1:mixed=own_raw*module.conv1d.weight[:,0,-1].to(own_raw.dtype)[None,:,None]
    else:
        # At root t: real[t-w+2:t+1] plus THIS root's hypothetical projection.
        prefix=F.conv1d(real_raw,module.conv1d.weight[:,:,:-1],padding=w-2,
                        groups=real_raw.shape[1])[:,:,:own_raw.shape[-1]]
        mixed=prefix+own_raw*module.conv1d.weight[:,0,-1].to(own_raw.dtype)[None,:,None]
    return F.silu(mixed).transpose(1,2)


def delta(module,x,mode,memory=None):
    if mode=='real':
        m=delta_project(module,x)
        core=scan(m['q'],m['k'],m['v'],m['g'],m['beta'],normalize=True)
        return delta_finish(module,core,x),m
    if mode=='hyp':
        raw=module.in_proj_qkv(x).transpose(1,2)
        hyp=delta_project(module,x,convolved=independent_conv(module,memory['raw'],raw),raw_projection=raw)
        q=norm2(hyp['q'])/math.sqrt(hyp['q'].shape[-1]);k=norm2(hyp['k'])
        dot=(q*k).sum(-1);beta=hyp['beta'].float()
        effective=hyp['g'].float().exp()[...,None]*(q-beta[...,None]*dot[...,None]*k)
        core=scan(effective.to(hyp['v'].dtype),norm2(memory['k']).to(memory['v'].dtype),
                  memory['v'],memory['g'],memory['beta'],scale=1.)
        core=core+beta[...,None]*dot[...,None]*hyp['v'].float()
        return delta_finish(module,core.to(hyp['v'].dtype),x),None
    # Read-only Loop/refiner: own Q convolution, original real K/V/g/beta scan.
    qraw=F.linear(x,module.in_proj_qkv.weight[:module.key_dim]).transpose(1,2)
    qconv=F.silu(F.conv1d(qraw,module.conv1d.weight[:module.key_dim],
        padding=module.conv_kernel_size-1,groups=module.key_dim)[:,:,:x.shape[1]]).transpose(1,2)
    query=qconv.reshape(*x.shape[:2],module.num_k_heads,module.head_k_dim)
    if module.num_v_heads>module.num_k_heads:query=query.repeat_interleave(module.num_v_heads//module.num_k_heads,2)
    core=scan(norm2(query).to(memory['v'].dtype),norm2(memory['k']).to(memory['v'].dtype),
              memory['v'],memory['g'],memory['beta'])
    return delta_finish(module,core,x),None


@lru_cache(maxsize=32)
def hypothesis_mask(length,device):
    """O((T/128)^2) metadata, not O(T^2) boolean scores; own KV is diagonal."""
    from torch.nn.attention.flex_attention import BlockMask
    if length%128:raise ValueError('CUDA training pads sequence slots to128; true IDs/labels stay unchanged')
    n=length//128;row=torch.arange(n,device=device,dtype=torch.int32)
    # Flex uses the index tensor's LAST dimension as total KV-block extent.
    # Keep the two active partial indices first, and pad metadata to 2*n.
    partial=torch.zeros((1,1,n,2*n),device=device,dtype=torch.int32)
    partial[0,0,:,:2]=torch.stack((row,n+row),-1)
    full=torch.zeros_like(partial)
    full[0,0,:,:n]=row[None].expand(n,-1)
    count=torch.full((1,1,n),2,device=device,dtype=torch.int32)
    # Tensor capture, rather than a Python length constant, allows the same
    # compiled mask predicate to serve different aligned sequence lengths.
    boundary=torch.tensor(length,device=device,dtype=torch.int32)
    def allowed(b,h,q,kv):return ((kv<boundary)&(kv<=q))|(kv==boundary+q)
    return BlockMask.from_kv_blocks(count,partial,full_kv_num_blocks=row[None,None],
        full_kv_indices=full,BLOCK_SIZE=128,mask_mod=allowed,seq_lengths=(length,2*length))


@lru_cache(maxsize=1)
def compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention
    return torch.compile(flex_attention,fullgraph=True,dynamic=True)


def attention(module,x,rope,mode,memory=None):
    if mode=='refine':
        raw=module.q_proj(x).view(*x.shape[:2],-1,module.head_dim*2);query,gate=raw.chunk(2,-1)
        query=module.q_norm(query.reshape(*x.shape[:2],-1,module.head_dim)).transpose(1,2)
        query,_=native.apply_rotary_pos_emb(query,query,*rope);gate=gate.reshape(*x.shape[:2],-1)
        query=query.to(memory['v'].dtype)
        core=F.scaled_dot_product_attention(query,memory['k'],memory['v'],is_causal=True,
                                           scale=module.scaling,enable_gqa=True)
        return attention_finish(module,core,gate),None
    query,key,value,gate=attention_project(module,x,rope)
    # FP32 residuals produce FP32 RoPE constants. SDPA autocast would lower
    # these Q/K tensors; Flex validates dtypes before that dispatch, so make
    # the same BF16 compute boundary explicit (without detaching gradients).
    query=query.to(value.dtype);key=key.to(value.dtype)
    if mode=='real':
        core=F.scaled_dot_product_attention(query,key,value,is_causal=True,scale=module.scaling,enable_gqa=True)
        return attention_finish(module,core,gate),{'k':key,'v':value}
    keys=torch.cat((memory['k'],key),-2);values=torch.cat((memory['v'],value),-2);t=x.shape[1]
    if x.device.type=='cuda':
        core=compiled_flex()(query,keys,values,block_mask=hypothesis_mask(t,str(x.device)),
                            scale=module.scaling,enable_gqa=True,kernel_options={'BACKEND':'TRITON'})
    else:
        q=torch.arange(t,device=x.device)[:,None];kv=torch.arange(2*t,device=x.device)[None]
        mask=((kv<t)&(kv<=q))|(kv==t+q)
        core=F.scaled_dot_product_attention(query,keys,values,attn_mask=mask,scale=module.scaling,enable_gqa=True)
    return attention_finish(module,core,gate),None


def layer_step(layer,hidden,rope,*,mode,memory=None):
    x=layer.input_layernorm(hidden)
    if layer.layer_type=='linear_attention':out,saved=delta(layer.linear_attn,x,mode,memory)
    else:out,saved=attention(layer.self_attn,x,rope,mode,memory)
    hidden=hidden+out
    return hidden+layer.mlp(layer.post_attention_layernorm(hidden)),saved


def full_vocabulary_ce_sum(hidden,weight,labels,*,chunk=256):
    """One full-vocabulary CE; CUDA uses pinned Liger, CPU is a bounded reference."""
    x=hidden.reshape(-1,hidden.shape[-1]);target=labels.reshape(-1)
    if hidden.device.type=='cuda'and torch.is_grad_enabled():
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
        return LigerFusedLinearCrossEntropyLoss(ignore_index=-100,reduction='sum',
            lse_square_scale=0.,label_smoothing=0.,accum_dtype=torch.float32)(weight,x,target)
    loss=hidden.sum()*0
    for start in range(0,len(x),chunk):
        logits=F.linear(x[start:start+chunk],weight)
        loss=loss+F.cross_entropy(logits.float(),target[start:start+chunk],ignore_index=-100,reduction='sum')
    return loss
