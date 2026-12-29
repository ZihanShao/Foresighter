"""Single-position intervention kernels used for the draft and residual studies.

Use matched donors from other contexts. A previous-state swap is applied after
shifting and before normalization. The previous position is never recomputed.
"""
import numpy as np
import torch
from torch.nn import functional as F

KLIST=[1,2,4,8,16,32,64]
MIX=['lead_weight','mass5','mass10','mass32','mix_entropy','effective','coverage','gold_weight',
     'embedding_norm','lead_norm','rest_norm','lead_projection','lead_cosine','projected_norm','projected_lead_norm',
     'projected_rest_norm','projected_lead_projection','projected_lead_cosine','gate_lead_delta','gate_tail_delta',
     'seed_lead_delta','seed_tail_delta','tail_norm','tail_entropy','tail_effective','first_matches_head',
     'exact_coverage','random_coverage','exact_overlap','random_overlap','second_weight','tie_top']
ALL = ["original","k1","k2","k4","k8","k16","k32","k64","exact128","random128","tail_only","remove_lead","lead_contribution","fixed_alpha","swap_alpha","swap_tail","swap_both","flat_tail","donor_ranks","donor_ids"]



def post(module, args, positions, replacements):
    """The native forward shifts once. Intervene on old[:, t] just before its RMSNorm."""
    _, raw, _, _, _ = args
    assert replacements.shape==(len(positions),raw.shape[-1]) and replacements.dtype==raw.dtype
    calls = []
    def replace_old(layer, inputs):
        (old,) = inputs
        calls.append(torch.equal(old[:,1:],raw[:,:-1]) and not bool(old[:,0].count_nonzero()))
        edited = old.clone()
        edited[0].index_copy_(0,positions,replacements)
        assert torch.equal(edited[0].index_select(0,positions),replacements)
        return (edited,)
    handle = module.norm_u.register_forward_pre_hook(replace_old)
    try:
        result = module(*args)
    finally:
        handle.remove()
    assert calls==[True]
    return result


def refine(model,h,u,blocks,rope):
    # Identical to QwenPostTrainingModel.features from current_fuse up to before_post.
    hn,un = model.fusion_norm_h(h),model.fusion_norm_u(u)
    gate = torch.sigmoid(model.fusion_gate(torch.cat((hn,un),-1)))
    x = h + gate*model.fusion_out(un)
    for layer,memory in blocks:
        x,_ = model.call_layer(layer,x,rope,'refine',memory)
    return model.backbone.model.norm(x)


def candidate(m,x,z,ids,actual,y,perm):
    assert z.dtype==torch.bfloat16 and x.dtype==torch.float32
    assert ids.shape==(len(x),128) and z.shape[-1]%32==0
    def grouped(a):
        values,indices=a.reshape(len(a),-1,32).max(-1)
        groups=values.topk(128,-1).indices
        return groups*32+indices.gather(1,groups)
    rebuilt=grouped(z)
    random=perm[grouped(z.index_select(1,perm))]
    exact=z.topk(128,-1).indices
    scores=z.gather(-1,ids)
    p=scores.softmax(-1)
    t=scores[:,1:].softmax(-1)
    assert p.dtype==t.dtype==torch.float32
    table=m.backbone.model.embed_tokens.weight
    rows=F.embedding(ids,table)
    def average(v,w):
        return (v[...,None]*w).sum(-2)
    def alt(i):
        return average(z.gather(-1,i).softmax(-1),F.embedding(i,table))
    def entropy(w):
        return -torch.special.xlogy(w,w).sum(-1)
    def norm(v):
        return torch.linalg.vector_norm(v.float(),dim=-1)
    def change(a,b):
        return norm(a.float()-b.float())/norm(a).clamp_min(1.e-20)
    def compare(part,full):
        part,full=part.float(),full.float()
        dot=(part*full).sum(-1)
        return [norm(full),norm(part),norm(full-part),dot/norm(full).square().clamp_min(1.e-20),
                dot/(norm(full)*norm(part)).clamp_min(1.e-20)]
    top=p[:,:1]
    lead=top*rows[:,0]
    tail=average(t,rows[:,1:])
    rest=(1-top)*tail
    orig=average(p,rows)
    variants=[orig]+[average(scores[:,:k].softmax(-1),rows[:,:k]) for k in KLIST]
    variants.extend([alt(exact),alt(random),tail,rest,lead,lead+(1-top)*rows[:,1:].mean(1)])
    assert len(variants)==14
    whole=m.a2_embed(actual)
    first=m.a2_embed(lead)
    others=m.a2_embed(rest)
    g,g1,g2=[torch.sigmoid(a) for a in (whole,others,first)]
    ctx=m.a2_state(x)
    hit=ids==y[:,None]
    overlap=lambda v:(ids[:,:,None]==v[:,None,:]).any(-1).float().mean(-1)
    hn,ht=entropy(p),entropy(t)
    full_winner=z.argmax(-1)
    features=[p[:,0],*[p[:,:j].sum(-1) for j in (5,10,32)],hn,hn.exp(),hit.any(-1),(hit*p).sum(-1),
              *compare(lead,actual),*compare(first,whole),change(g,g1),change(g,g2),
              change(ctx*g,ctx*g1),change(ctx*g,ctx*g2),norm(tail),ht,ht.exp(),ids[:,0]==full_winner,
              (exact==y[:,None]).any(-1),(random==y[:,None]).any(-1),overlap(exact),overlap(random),
              p[:,1],scores[:,0]==scores[:,1]]
    assert len(features)==len(MIX)
    checks=torch.stack([(orig-actual).abs().max(),(lead+rest-actual).abs().max(),
                        (p.sum(-1)-1).abs().max(),(t.sum(-1)-1).abs().max(),
                        (rebuilt!=ids).float().max(),(scores[:,0]!=z.max(-1).values).float().max(),
                        (scores[:,1:]>scores[:,:-1]).float().max()])
    return (torch.stack(features,-1),ids,t,torch.stack(variants,dim=1),full_winner,checks)


def alternatives(m,ic,p,vec,a,other_ids,q,t2,b,fixed):
    base=[vec[:,i] for i in range(13)]
    e=base[1]
    tail=base[10]
    a,b=a[:,None],b[:,None]
    def mixture(w,other):
        return w*e+(1-w)*other
    def mix(indices,weights):
        return (F.embedding(indices,m.backbone.model.embed_tokens.weight)*weights[...,None]).sum(1)
    overlap=[]
    with_p,with_i=[],[]
    for j in range(0,len(ic),256):
        s=slice(j,j+256)
        x,y=ic[s,1:],other_ids[s,1:]
        with_p.append(mix(x,q[s]))
        with_i.append(mix(y,p[s]))
        overlap.append((x[:,:,None]==y[:,None,:]).any(-1).float().mean(-1))
    base.extend([mixture(fixed,tail),mixture(b,tail),mixture(a,t2),mixture(b,t2),vec[:,13],
                 mixture(a,torch.cat(with_p)),mixture(a,torch.cat(with_i))])
    assert len(base)==len(ALL)
    delta=torch.stack([(a-b).abs()[:,0],(tail-t2).norm(dim=-1),F.cosine_similarity(tail,t2),
                       (p-q).abs().sum(-1)*.5,torch.cat(overlap)],dim=1)
    return base,delta


def perturb(m,h,e,weight,source,idx):
    # Apply the public formula at FP32 parameter precision. Evaluate the actual
    # hypothesis input with the same output representation as the native path.
    table=m.backbone.model.embed_tokens.weight
    rep=F.embedding(idx,table)
    diff=weight[:,None]*(rep-F.embedding(source,table))
    patched=e+diff
    norm=lambda x:torch.linalg.vector_norm(x.float(),dim=-1)
    with torch.autocast('cuda',enabled=False):
        proj=F.linear(diff,m.a2_embed.weight)
    gate=lambda x:h*torch.sigmoid(m.a2_embed(x))
    change=gate(patched)-gate(e)
    return patched,torch.stack([norm(rep),norm(diff),norm(proj),norm(change)],1)


def gap(a,b):return 2*(a-b).abs()/(a+b).clamp_min(1e-30)
