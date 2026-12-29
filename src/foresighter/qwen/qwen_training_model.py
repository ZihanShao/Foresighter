"""Full-gradient three-arm SFT model; separate from the preserved CPU reference."""
from functools import partial
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .qwen_foresight import QwenSFTModel,QwenForesightConfig
from .qwen_training_kernels import layer_step,full_vocabulary_ce_sum


class QwenTrainingModel(QwenSFTModel):
    def __init__(self,backbone,condition,*,activation_checkpointing=True,draft_chunk=256,foresight_config=None):
        if condition not in ['BASELINE','LOOP_KV_REUSE','FORESIGHT_PRE']:raise ValueError(condition)
        super().__init__(backbone,add_foresight=condition=='FORESIGHT_PRE',foresight_config=foresight_config or QwenForesightConfig())
        self.condition=condition;self.activation_checkpointing=activation_checkpointing;self.draft_chunk=draft_chunk

    def call_layer(self,layer,hidden,rope,mode,memory=None):
        fn=partial(layer_step,layer,rope=rope,mode=mode,memory=memory)
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn,hidden,use_reentrant=False,preserve_rng_state=False)
        return fn(hidden)

    def bounded_draft(self,real):
        # Checkpoint each full-vocabulary draft projection: retain hidden/IDs, not
        # T-by-vocabulary logits or T-by-top128-by-width embedding tensors.
        b,t,d=real.shape;flat=real.reshape(-1,d);outputs=[]
        for start in range(0,len(flat),self.draft_chunk):
            part=flat[start:start+self.draft_chunk]
            if self.training and torch.is_grad_enabled():
                value=checkpoint(self.draft,part,use_reentrant=False,preserve_rng_state=False)[0]
            else:value=self.draft(part)[0]
            outputs.append(value)
        return torch.cat(outputs).reshape(b,t,d)

    def features(self,input_ids,valid,docs,enable_extension=True):
        if input_ids.device.type=='cpu'and input_ids.shape[1]>512:
            raise ValueError('CPU neural-model guard512; long records are read/collated only before GPU preflight')
        if input_ids.shape[1]>32768:raise ValueError('This round preserves the fixed32Klimit')
        condition=self.condition if enable_extension else 'BASELINE'
        base=self.backbone.model;embedding=base.embed_tokens(input_ids);hidden=embedding
        positions=torch.arange(input_ids.shape[1],device=input_ids.device)[None].expand(input_ids.shape[0],-1)
        rope=base.rotary_emb(embedding,positions);memories=[]
        for layer in base.layers:
            hidden,memory=self.call_layer(layer,hidden,rope,'real')
            if condition!='BASELINE':
                if condition=='LOOP_KV_REUSE'and layer.layer_type=='linear_attention':
                    memory={k:v for k,v in memory.items()if k in ['k','v','g','beta']}
                memories.append(memory)
        real=base.norm(hidden)
        if condition=='BASELINE':return real,None,{'raw_real':real}
        if condition=='LOOP_KV_REUSE':
            hidden=real
            for layer,memory in zip(base.layers,memories,strict=True):
                hidden,_=self.call_layer(layer,hidden,rope,'refine',memory)
            return base.norm(hidden),None,{'raw_real':real,'memories':memories}
        soft=self.bounded_draft(real)
        def seed_fn(r,e):return self.a2_state(r)*torch.sigmoid(self.a2_embed(e))
        hyp=checkpoint(seed_fn,real,soft,use_reentrant=False,preserve_rng_state=False)if self.activation_checkpointing and self.training else seed_fn(real,soft)
        hypothesis_rope=base.rotary_emb(embedding,positions+1)
        for layer,memory in zip(base.layers,memories,strict=True):
            hyp,_=self.call_layer(layer,hyp,hypothesis_rope,'hyp',memory)
        raw_u=base.norm(hyp)
        def fuse_fn(r,u,e):
            pre=self.previous_fusion(r,u,e,valid,docs)
            hn,un=self.fusion_norm_h(pre),self.fusion_norm_u(u)
            return pre+torch.sigmoid(self.fusion_gate(torch.cat((hn,un),-1)))*self.fusion_out(un)
        fused=checkpoint(fuse_fn,real,raw_u,embedding,use_reentrant=False,preserve_rng_state=False)if self.activation_checkpointing and self.training else fuse_fn(real,raw_u,embedding)
        for index in self.foresight_config.refiner_reuse:
            fused,_=self.call_layer(base.layers[index],fused,rope,'refine',memories[index])
        return base.norm(fused),raw_u,{'raw_real':real,'raw_u':raw_u,'memories':memories}

    def forward(self,input_ids,labels,attention_mask,document_ids,aux_labels=None,
                main_label_count=None,aux_label_count=None,return_trace=False,enable_extension=True,**metadata):
        # Unpacked rows, right padding only. This avoids cross-document histories.
        valid=attention_mask.bool()
        if input_ids.device.type=='cpu':
            assert not bool((valid[:,1:]&~valid[:,:-1]).any())
            assert not bool(((labels!=-100)&~valid).any())
        hidden,raw_u,trace=self.features(input_ids,valid,document_ids,enable_extension=enable_extension)
        count=int(main_label_count)if main_label_count is not None else int((labels[:,1:]!=-100).sum())
        loss=full_vocabulary_ce_sum(hidden[:,:-1].contiguous(),self.backbone.lm_head.weight,labels[:,1:].contiguous())
        aux_count=int(aux_label_count or 0)if raw_u is not None else 0
        aux=hidden.sum()*0
        if aux_count:aux=full_vocabulary_ce_sum(raw_u,self.backbone.lm_head.weight,aux_labels)
        result={'main_loss_sum':loss,'main_label_count':count,'aux_loss_sum':aux,'aux_label_count':aux_count}
        if return_trace:result.update(hidden=hidden,raw_u=raw_u,trace=trace)
        return result
