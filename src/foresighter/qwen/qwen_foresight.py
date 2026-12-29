"""Shared draft and fusion components. Use QwenPostTrainingModel for the paper arm."""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
from .qwen_prefix_state import layer_step


class PrivateRMSNorm(nn.Module):
    def __init__(self,width,eps):
        super().__init__();self.weight=nn.Parameter(torch.ones(width));self.eps=eps
    def forward(self,x):
        return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)*self.weight).to(x.dtype)


class PreviousPseudoFusion(nn.Module):
    def __init__(self,width,bottleneck,eps,std):
        super().__init__();self.norm_r=PrivateRMSNorm(width,eps);self.norm_u=PrivateRMSNorm(width,eps);self.norm_e=PrivateRMSNorm(width,eps)
        self.gate=nn.Linear(3*width,bottleneck,bias=False);self.value=nn.Linear(3*width,bottleneck,bias=False);self.output=nn.Linear(bottleneck,width,bias=False)
        nn.init.normal_(self.gate.weight,std=std);nn.init.normal_(self.value.weight,std=std);nn.init.zeros_(self.output.weight)
    def forward(self,real,raw_u,embedding,valid,document_ids):
        old=torch.cat([torch.zeros_like(raw_u[:,:1]),raw_u[:,:-1]],1)
        enabled=torch.zeros_like(valid)
        enabled[:,1:]=valid[:,1:]&valid[:,:-1]&(document_ids[:,1:]==document_ids[:,:-1])
        s=torch.cat([self.norm_r(real),self.norm_u(old),self.norm_e(embedding)],-1)
        delta=self.output(F.silu(self.gate(s))*self.value(s))
        return real+torch.where(enabled[...,None],delta,torch.zeros_like(delta))


@dataclass(frozen=True)
class QwenForesightConfig:
    fusion_position:str='pre_refiner'
    draft_topk:int=128
    draft_group:int=32
    refiner_reuse:tuple=(1,5,3)
    pre_bottleneck:int=192
    future_lambda:float=.2
    cpu_reference_max_tokens:int=512
    delta_refiner_definition:str='read_real_state_with_causal_refiner_query_convolution'


class QwenSFTModel(nn.Module):
    def __init__(self,backbone,*,add_foresight=False,foresight_config=None):
        super().__init__();self.backbone=backbone;self.add_foresight=add_foresight
        # Transformers exposes this field as block_type in newer releases.
        for layer in backbone.model.layers:
            if not hasattr(layer, "layer_type"):
                layer.layer_type = layer.block_type
        self.foresight_config=foresight_config or QwenForesightConfig()
        if not add_foresight:return
        c=backbone.config;d=c.hidden_size;f=self.foresight_config
        if c.attention_dropout!=0:raise ValueError('The CPU reference requires the candidate zero-dropout configuration')
        if f.fusion_position!='pre_refiner':raise ValueError('The shared constructor initializes the residual in the PRE layout')
        if any(i<0 or i>=c.num_hidden_layers for i in f.refiner_reuse):raise ValueError('Refiner index outside backbone')
        self.a2_state=nn.Linear(d,d,bias=False);self.a2_embed=nn.Linear(d,d,bias=False)
        self.fusion_norm_h=Qwen3_5RMSNorm(d,c.rms_norm_eps);self.fusion_norm_u=Qwen3_5RMSNorm(d,c.rms_norm_eps)
        self.fusion_gate=nn.Linear(2*d,d,bias=True);self.fusion_out=nn.Linear(d,d,bias=False)
        self.previous_fusion=PreviousPseudoFusion(d,f.pre_bottleneck,c.rms_norm_eps,c.initializer_range)
        for layer in [self.a2_state,self.a2_embed,self.fusion_gate,self.fusion_out]:nn.init.normal_(layer.weight,std=c.initializer_range)
        nn.init.constant_(self.fusion_gate.bias,-1.)

    def draft(self,real):
        logits=self.backbone.lm_head(real);size=logits.shape[-1];group=self.foresight_config.draft_group
        padded=F.pad(logits,(0,(-size)%group),value=float('-inf'))
        grouped=padded.reshape(*logits.shape[:-1],-1,group)
        values,within=grouped.max(-1)
        count=min(self.foresight_config.draft_topk,values.shape[-1])
        _,groups=values.topk(count,-1)
        ids=groups*group+within.gather(-1,groups)
        scores=logits.gather(-1,ids)
        embeddings=F.embedding(ids,self.backbone.model.embed_tokens.weight)
        soft=(scores.softmax(-1)[...,None]*embeddings).sum(-2)
        return soft,ids

    def _document(self,ids):
        f=self.foresight_config
        if ids.shape[1]>f.cpu_reference_max_tokens:raise ValueError('CPU reference token guard;32K/CUDA qualification is deferred')
        base=self.backbone.model;embedding=base.embed_tokens(ids);hidden=embedding
        pos=torch.arange(ids.shape[1],device=ids.device)[None].expand(ids.shape[0],-1)
        rope=base.rotary_emb(embedding,pos);hyp_rope=base.rotary_emb(embedding,pos+1)
        memories=[]
        for layer in base.layers:
            hidden,memory=layer_step(layer,hidden,rope,mode='real');memories.append(memory)
        real=base.norm(hidden)
        soft,draft_ids=self.draft(real)
        hyp=self.a2_state(real)*torch.sigmoid(self.a2_embed(soft))
        for layer,memory in zip(base.layers,memories,strict=True):hyp,_=layer_step(layer,hyp,hyp_rope,mode='hyp',memory=memory)
        raw_u=base.norm(hyp)
        valid=torch.ones_like(ids,dtype=torch.bool);docs=torch.zeros_like(ids)
        pre=self.previous_fusion(real,raw_u,embedding,valid,docs)
        hn,un=self.fusion_norm_h(pre),self.fusion_norm_u(raw_u)
        fused=pre+torch.sigmoid(self.fusion_gate(torch.cat([hn,un],-1)))*self.fusion_out(un)
        for index in f.refiner_reuse:
            fused,_=layer_step(base.layers[index],fused,rope,mode='refine',memory=memories[index])
        final=base.norm(fused)
        return final,raw_u,{'raw_real':real,'raw_u':raw_u,'pre_real':pre,'draft_ids':draft_ids,'memories':memories}

    def forward(self,input_ids,attention_mask=None,labels=None,aux_labels=None,document_ids=None,
                *,enable_foresight=None,return_trace=False,**metadata):
        enabled=self.add_foresight if enable_foresight is None else enable_foresight
        if attention_mask is None:attention_mask=torch.ones_like(input_ids,dtype=torch.bool)
        valid=attention_mask.bool()
        if labels is not None:
            if labels.shape!=input_ids.shape or bool(((labels!=-100)&~valid).any()):raise ValueError('Main labels must match input shape and exclude padding')
        if aux_labels is not None:
            if aux_labels.shape!=input_ids.shape or bool(((aux_labels!=-100)&~valid).any()):raise ValueError('Auxiliary labels must match input shape and exclude padding')
        if not enabled:
            result=self.backbone(input_ids=input_ids,attention_mask=valid,labels=labels,use_cache=False)
            return {'logits':result.logits,'loss':result.loss,'main_loss':result.loss,
                'main_label_count':int((labels[:,1:]!=-100).sum())if labels is not None else 0,'aux_label_count':0}
        if not self.add_foresight:raise ValueError('This baseline has no Foresight modules')
        if input_ids.device.type!='cpu':raise NotImplementedError('CPU reference backend only; CUDA remains unqualified')
        logits=[];future=[];traces=[];length=input_ids.shape[1]
        for row in range(input_ids.shape[0]):
            count=int(valid[row].sum())
            if count<1 or not bool(valid[row,:count].all())or bool(valid[row,count:].any()):raise ValueError('Only right-padded, nonempty unpacked records are supported')
            if document_ids is not None and not bool((document_ids[row,:count]==document_ids[row,0]).all()):raise ValueError('Packing/multiple documents within one row is unsupported')
            h,u,trace=self._document(input_ids[row:row+1,:count])
            logits.append(F.pad(self.backbone.lm_head(h),(0,0,0,length-count)))
            future.append(F.pad(self.backbone.lm_head(u),(0,0,0,length-count)));traces.append(trace)
        main_logits=torch.cat(logits);future_logits=torch.cat(future)
        main_count=int((labels[:,1:]!=-100).sum())if labels is not None else 0
        aux_count=int((aux_labels!=-100).sum())if aux_labels is not None else 0
        main_loss=ForCausalLMLoss(main_logits,labels,self.backbone.config.vocab_size)if main_count else main_logits.sum()*0
        aux_loss=F.cross_entropy(future_logits.reshape(-1,future_logits.shape[-1]),aux_labels.reshape(-1),ignore_index=-100)if aux_count else future_logits.sum()*0
        result={'logits':main_logits,'future_logits':future_logits,'main_loss':main_loss,'aux_loss':aux_loss,
            'loss':main_loss+self.foresight_config.future_lambda*aux_loss,'main_label_count':main_count,'aux_label_count':aux_count,
            'main_loss_sum':main_loss*main_count,'aux_loss_sum':aux_loss*aux_count}
        if return_trace:result['trace']=traces
        return result
