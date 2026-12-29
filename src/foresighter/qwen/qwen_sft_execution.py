"""Deterministic data/update accounting for the three Qwen SFT arms."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import numpy as np
import torch
from .sft_batches import collate_records


def sha256(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,path)


class OrderedDataset:
    """Wrap an indexable provider supplied by the caller without changing its order."""

    def __init__(self, path, split, module):
        from importlib import import_module
        self.provider = import_module(module).open_dataset(path, split)
        self.entries = self.provider.entries
        if len(self.entries) != len(self.provider):
            raise ValueError("Provider length and index length must agree")
        self.prefix_tokens = np.concatenate(([0], np.cumsum(
            [entry["verified_num_tokens"] for entry in self.entries], dtype=np.int64
        )))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        row = self.provider[index]
        if len(row["input_ids"]) != self.entries[index]["verified_num_tokens"]:
            raise ValueError("Sequence length differs from the provider index")
        return {**row, "sample_id": str(index), "sample_order": index}

    def tokens_through(self, cursor):
        return int(self.prefix_tokens[cursor])


def assign_update(indices,entries,world_size):
    """Same membership/update order; deterministic LPT scheduling within update.

    At most ceil(N/world_size) documents per rank. This scheduling is independent
    of model condition, microbatch and optimizer initialization RNG.
    """
    out=[[]for _ in range(world_size)];load=[0]*world_size
    cap=math.ceil(len(indices)/world_size)
    for i in sorted(indices,key=lambda j:(-entries[j]['verified_num_tokens'],j)):
        rank=min((r for r in range(world_size)if len(out[r])<cap),key=lambda r:(load[r],r))
        out[rank].append(i);load[rank]+=entries[i]['verified_num_tokens']
    for values in out:values.sort(key=lambda j:(entries[j]['verified_num_tokens'],j))
    assert sorted(sum(out,[]))==sorted(indices)
    return out


def next_update_end(cursor,rows,global_documents,world_size):
    """Keep the final shared update nonempty on every rank, without repetition.

    A final tail smaller than world_size joins the preceding update. No sample
    is dropped; this common boundary is independent of condition/microbatch.
    """
    end=min(cursor+global_documents,rows)
    if 0<rows-end<world_size:end=rows
    if end-cursor<world_size:raise ValueError('Too few documents for a nonempty all-rank update')
    return end


def micro_groups(indices,entries,*,max_microbatch,slot_limit,alignment=128):
    pending=[]
    for i in indices:
        maximum=max([entries[j]['verified_num_tokens']for j in pending+[i]])
        padded=math.ceil(maximum/alignment)*alignment
        if pending and(len(pending)+1>max_microbatch or padded*(len(pending)+1)>slot_limit):
            yield pending;pending=[]
        pending.append(i)
    if pending:yield pending


def batch_for(dataset,indices,*,alignment=128,pad_token_id=248044):
    batch=collate_records([dataset[i]for i in indices],pad_token_id=pad_token_id)
    n=batch['input_ids'].shape[1];end=math.ceil(n/alignment)*alignment
    if end>32768:raise ValueError('32K data may not be shortened or over-padded')
    if end!=n:
        import torch.nn.functional as F
        for key,value in list(batch.items()):
            if isinstance(value,torch.Tensor)and value.ndim==2:
                fill=pad_token_id if key=='input_ids'else False if key=='attention_mask'else -1 if key in ['document_ids','span_ids']else -100
                batch[key]=F.pad(value,(0,end-n),value=fill)
    if batch['main_label_count']!=sum(dataset.entries[i]['verified_num_loss_tokens']for i in indices):
        raise ValueError('Provider main-label count differs after single causal shift')
    return batch


def batch_fingerprint(batch):
    h=hashlib.sha256()
    h.update(json.dumps(batch['sample_ids'],ensure_ascii=False).encode())
    for key in ['input_ids','labels','attention_mask','aux_labels']:
        h.update(key.encode());h.update(batch[key].contiguous().numpy().tobytes())
    return h.hexdigest()


def semantic_fingerprints(batch):
    """Per-document identity independent of padding and microbatch grouping."""
    result=[]
    for i,n in enumerate(batch['lengths']):
        h=hashlib.sha256();h.update(batch['sample_ids'][i].encode())
        for key in ['input_ids','labels','aux_labels']:
            h.update(key.encode());h.update(batch[key][i,:n].contiguous().numpy().tobytes())
        result.append(h.hexdigest())
    return result


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state(),
            'torch_cuda':torch.cuda.get_rng_state()if torch.cuda.is_available()else None}


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']is not None:torch.cuda.set_rng_state(state['torch_cuda'])


def lr_factor(input_tokens,total,warmup_fraction=.05):
    progress=input_tokens/total
    if progress<warmup_fraction:return max(progress/warmup_fraction,1e-8)
    t=min(1.,(progress-warmup_fraction)/(1-warmup_fraction))
    return .1+.9*.5*(1+math.cos(math.pi*t))
