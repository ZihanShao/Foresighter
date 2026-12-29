"""Training updates for the post-refinement residual.

The generic update below is identical to the prior update except that POST is
also an auxiliary-loss condition. Initialization binds only the constructor in
an isolated function-global dictionary; it does not mutate the legacy module.
"""
from contextlib import nullcontext
from types import FunctionType
import hashlib
import math
import time
import torch
import torch.distributed as dist
from . import qwen_sft_training as legacy
from .qwen_sft_training import (assign_update, batch_for, group_cpu_batches,
    semantic_fingerprints, move_batch, selected_gradient_probe)
from .qwen_post_training_model import QwenPostTrainingModel


def initialize(config, condition, device):
    if condition != 'FORESIGHT_POST':
        raise ValueError('Expected FORESIGHT_POST')
    namespace = dict(legacy.initialize.__globals__, QwenTrainingModel=QwenPostTrainingModel)
    bound = FunctionType(legacy.initialize.__code__, namespace, 'initialize_post',
                         legacy.initialize.__defaults__, legacy.initialize.__closure__)
    return bound(config, condition, device)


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
                if model.condition in ('FORESIGHT_PRE','FORESIGHT_POST')and aux:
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
    row={'main_NLL':float(sums[0])/main,'auxiliary_NLL':float(sums[1])/aux if model.condition in ('FORESIGHT_PRE','FORESIGHT_POST')and aux else None,
        'main_targets':main,'auxiliary_targets':aux,'input_tokens':int(sums[2]),'token_slots':int(sums[3]),
        'seconds':wall,'input_tokens_per_second':float(sums[2])/wall,'main_targets_per_second':main/wall,
        'grad_norm':float(norm),'LR':{g['group_name']:g['lr']for g in optimizer.param_groups},
        'per_rank':dict(enumerate([{'seconds':r[0],'CPU_data_wait_seconds':r[1],'peak_allocated_bytes':int(r[2]),'peak_reserved_bytes':int(r[3])}for r in perrank])),
        'policy':policy,'statistics_communication_seconds':time.perf_counter()-statistics_started,'gradient_probes':probe}
    if record_fingerprint:
        values=[None]*world;dist.all_gather_object(values,fingerprint.hexdigest());row['rank_batch_fingerprints']=values
    return row
