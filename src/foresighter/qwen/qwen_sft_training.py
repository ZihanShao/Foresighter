"""Eight-rank full-parameter SFT, shared main labels and bounded experiment scope.

The release reads the expected parameter count and weight hash from the arm configuration.
"""
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from .qwen_checkpoint import load_text_from_state
from .qwen_training_model import QwenTrainingModel
from .qwen_foresight import QwenForesightConfig
from .qwen_sft_execution import (OrderedDataset,assign_update,micro_groups,batch_for,semantic_fingerprints,
    atomic_json,sha256,seed_all,rng_state,restore_rng,lr_factor)


def append_json(path,row):
    with Path(path).open('a')as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()


def initialize(config,condition,device):
    from safetensors.torch import load_file
    root=Path(config['weights_root'])
    path=root/config['model']['weight_file']
    if sha256(path)!=config['model']['weight_sha256']:raise ValueError('Published weight hash changed')
    original=json.loads((root/'config.json').read_text())
    c=Qwen3_5TextConfig.from_dict(original.get('text_config',original));c._attn_implementation='sdpa'
    seed_all(config['seed']);backbone,mapping=load_text_from_state(c,load_file(str(path),device='cpu'))
    # Identical seed for private initialization; no data selection uses this RNG.
    f=config.get('foresight');private_config=QwenForesightConfig() if not f else QwenForesightConfig(fusion_position=f['fusion_position'],
        draft_topk=f['draft_topk'],draft_group=f['draft_group'],refiner_reuse=tuple(f['refiner_reuse']),
        pre_bottleneck=f['previous_pseudo_bottleneck'],future_lambda=f['future_lambda'])
    seed_all(config['seed']);model=QwenTrainingModel(backbone,condition,activation_checkpointing=True,
        foresight_config=private_config).float().to(device)
    model.backbone.tie_weights()
    model.train();assert model.backbone.lm_head.weight is model.backbone.model.embed_tokens.weight
    if any(p.dtype!=torch.float32 or not p.requires_grad for p in model.parameters()):
        raise ValueError('All original and private parameters must train in FP32')
    groups=[]
    for name,lr in [('backbone',config['optimizer']['backbone_peak_lr']),('private',config['optimizer']['new_modules_peak_lr'])]:
        params=[p for n,p in model.named_parameters()if n.startswith('backbone.')==(name=='backbone')]
        if params:groups.append({'params':params,'lr':lr,'peak_lr':lr,'group_name':name})
    o=config['optimizer'];optimizer=torch.optim.AdamW(groups,betas=tuple(o['betas']),eps=o['eps'],weight_decay=o['weight_decay'],fused=True)
    count=sum(p.numel()for p in model.parameters())
    expected=int(config['parameters'])
    if count!=expected:raise ValueError('Actual constructed parameter count differs from the CPU meta identity')
    return model,optimizer,{'parameter_count':count,'private_parameters':sum(p.numel()for n,p in model.named_parameters()if not n.startswith('backbone.')),
        'mapping':mapping,'native_MTP':'excluded','weight_sha256':config['model']['weight_sha256'],'text_config':c.to_dict(),
        'embedding_head_same_Parameter':True}


def group_cpu_batches(dataset,orders,policy,alignment):
    groups=list(micro_groups(orders,dataset.entries,max_microbatch=policy['max_microbatch'],slot_limit=policy['slot_limit'],alignment=alignment))
    # One worker prefetches the next CPU microbatch while the GPU is computing.
    # Tensor pinning is performed in the main thread before async H2D.
    with ThreadPoolExecutor(max_workers=1)as pool:
        pending=pool.submit(batch_for,dataset,groups[0],alignment=alignment)
        for i in range(len(groups)):
            batch=pending.result()
            if i+1<len(groups):pending=pool.submit(batch_for,dataset,groups[i+1],alignment=alignment)
            yield i==len(groups)-1,batch


def move_batch(batch,device):
    keys=['input_ids','labels','attention_mask','document_ids','aux_labels']
    result={k:batch[k].pin_memory().to(device,non_blocking=True)for k in keys}
    result.update(main_label_count=batch['main_label_count'],aux_label_count=batch['aux_label_count'])
    return result


def selected_gradient_probe(model):
    """Small deterministic runtime probes, not copies of complete matrices."""
    prefixes=['backbone.model.embed_tokens.weight','backbone.model.layers.0.',
              'previous_fusion.output.weight','a2_state.weight','fusion_out.weight']
    result={}
    for prefix in prefixes:
        for name,p in model.named_parameters():
            if name==prefix or name.startswith(prefix):
                if p.grad is not None:result[name]=float(p.grad.detach().float().norm())
                break
    return result


def parameter_probe(model):
    prefixes=['backbone.model.embed_tokens.weight','backbone.model.layers.0.linear_attn.in_proj_qkv.weight',
              'previous_fusion.output.weight','a2_state.weight','fusion_out.weight']
    return {n:p.detach().reshape(-1)[::max(1,p.numel()//1024)][:1024].clone()for n,p in model.named_parameters()if n in prefixes}


def train_update(ddp,optimizer,dataset,indices,policy,config,device,*,factor,record_fingerprint=False):
    torch.cuda.synchronize();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    rank=dist.get_rank();world=dist.get_world_size();model=ddp.module
    orders=assign_update(indices,dataset.entries,world)[rank]
    if not orders:raise ValueError('Global update too small for all8ranks')
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:group['lr']=group['peak_lr']*factor
    # Counts are computed before forward, independently for the two objectives.
    main=sum(dataset.entries[i]['verified_num_loss_tokens']for i in indices)
    # Aux count depends on individual supervised intervals, not simply main_count-1.
    local_aux=0
    for i in orders:local_aux+=batch_for(dataset,[i],alignment=config['padding_alignment'])['aux_label_count']
    aux_tensor=torch.tensor(local_aux,dtype=torch.int64,device=device);dist.all_reduce(aux_tensor);aux=int(aux_tensor)
    if main<=0 or(config.get('required_aux',False)and aux<=0):raise ValueError('No valid global supervision')
    sums=torch.zeros(4,device=device,dtype=torch.float64);data_wait=0.;fingerprint=hashlib.sha256();cpu_ready=time.perf_counter()
    iterator=group_cpu_batches(dataset,orders,policy,config['padding_alignment'])
    for last,batch in iterator:
        data_wait+=time.perf_counter()-cpu_ready
        if record_fingerprint:
            for digest in semantic_fingerprints(batch):fingerprint.update(digest.encode())
        gpu=move_batch(batch,device);sync=nullcontext()if last else ddp.no_sync()
        # no_sync covers the full forward/loss/backward; DDP averages on last.
        with sync:
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                out=ddp(**gpu)
                loss=out['main_loss_sum']*(world/main)
                if model.condition=='FORESIGHT_PRE'and aux:
                    loss=loss+config['foresight']['future_lambda']*out['aux_loss_sum']*(world/aux)
            loss.backward()
        sums[0]+=out['main_loss_sum'].detach().double();sums[1]+=out['aux_loss_sum'].detach().double()
        sums[2]+=sum(batch['lengths']);sums[3]+=batch['input_ids'].numel()
        del out,loss,gpu,batch;cpu_ready=time.perf_counter()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['optimizer']['gradient_clip'],error_if_nonfinite=True)
    probe=selected_gradient_probe(model)if record_fingerprint else None
    optimizer.step();torch.cuda.synchronize();seconds=time.perf_counter()-started
    peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
    # Communication outside timed compute is reported separately by job accounting.
    statistics_started=time.perf_counter()
    dist.all_reduce(sums);numbers=torch.tensor([seconds,data_wait,peak,reserved],device=device,dtype=torch.float64)
    allnumbers=[torch.empty_like(numbers)for _ in range(world)];dist.all_gather(allnumbers,numbers)
    perrank=[v.cpu().tolist()for v in allnumbers];wall=max(r[0]for r in perrank)
    if not math.isfinite(float(sums[0]))or not math.isfinite(float(sums[1])):raise FloatingPointError('Nonfinite loss')
    row={'main_NLL':float(sums[0])/main,'auxiliary_NLL':float(sums[1])/aux if model.condition=='FORESIGHT_PRE'and aux else None,
        'main_targets':main,'auxiliary_targets':aux,'input_tokens':int(sums[2]),'token_slots':int(sums[3]),
        'seconds':wall,'input_tokens_per_second':float(sums[2])/wall,'main_targets_per_second':main/wall,
        'grad_norm':float(norm),'LR':{g['group_name']:g['lr']for g in optimizer.param_groups},
        'per_rank':dict(enumerate([{'seconds':r[0],'CPU_data_wait_seconds':r[1],'peak_allocated_bytes':int(r[2]),'peak_reserved_bytes':int(r[3])}for r in perrank])),
        'policy':policy,'statistics_communication_seconds':time.perf_counter()-statistics_started,'gradient_probes':probe}
    if record_fingerprint:
        values=[None]*world;dist.all_gather_object(values,fingerprint.hexdigest());row['rank_batch_fingerprints']=values
    return row


@torch.no_grad()
def validate(model,dataset,device,config):
    model.eval();rank=dist.get_rank();world=dist.get_world_size();values=torch.zeros(3,dtype=torch.float64,device=device)
    started=time.perf_counter()
    for i in range(rank,len(dataset),world):
        b=batch_for(dataset,[i],alignment=config['padding_alignment']);gpu=move_batch(b,device);gpu['aux_label_count']=0
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):out=model(**gpu)
        values[0]+=out['main_loss_sum'].double();values[1]+=b['main_label_count'];values[2]+=sum(b['lengths'])
        del b,gpu,out
    dist.all_reduce(values);model.train();return {'main_NLL':float(values[0]/values[1]),'main_targets':int(values[1]),
        'input_tokens':int(values[2]),'records':len(dataset),'seconds':time.perf_counter()-started}


def save_checkpoint(model,optimizer,root,state,identities):
    rank=dist.get_rank();world=dist.get_world_size();states=[None]*world
    dist.all_gather_object(states,rng_state())
    if rank==0:
        root=Path(root);root.mkdir(parents=True,exist_ok=True)
        destination=root/(state.get('checkpoint_name','latest')+'.pt');tmp=destination.with_suffix('.tmp.pt')
        # Check enough room for the new atomic image; never delete old assets.
        required=sum(p.numel()*12 for p in model.parameters())+8*1024**3
        import shutil
        if shutil.disk_usage(root).free<required:raise OSError('Insufficient space for atomic full optimizer checkpoint')
        payload={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rank_RNG':states,'parallel_world':world,
            'state':state,'identities':identities,'condition':model.condition,'scheduler':'input-token cosine in frozen round config'}
        torch.save(payload,tmp)
        with tmp.open('rb')as f:os.fsync(f.fileno())
        os.replace(tmp,destination)
        receipt={'path':str(destination),'bytes':destination.stat().st_size,'sha256':sha256(destination),**state}
        atomic_json(destination.with_suffix('.json'),receipt)
        atomic_json(root/'resume.json',receipt)
    dist.barrier()


def load_checkpoint(model,optimizer,path,identities):
    receipt=json.loads(Path(path).with_suffix('.json').read_text())
    if sha256(path)!=receipt['sha256']:raise ValueError('Resume checkpoint hash mismatch')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved['identities']!=identities or saved['parallel_world']!=dist.get_world_size():raise ValueError('Resume identity/topology mismatch')
    model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rank_RNG'][dist.get_rank()]);return saved['state']


def setup_distributed():
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    dist.init_process_group('nccl',timeout=timedelta(minutes=60))
    if dist.get_world_size()!=8:raise ValueError('This task requires exactly8ranks')
    return torch.device('cuda',local)
