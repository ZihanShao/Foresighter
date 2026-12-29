"""Strict text-only state mapping; never downloads or fetches model weights."""
import copy
import hashlib
from pathlib import Path
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from .qwen_foresight import QwenSFTModel


def map_text_state(state):
    """Accept published text prefix or official text-model names, exclude MTP/vision."""
    mapped={};excluded=[]
    for name,value in state.items():
        if name.startswith(('mtp.','model.visual.')):excluded.append(name);continue
        if name.startswith('model.language_model.'):target='model.'+name[len('model.language_model.'):]
        elif name.startswith('model.')or name=='lm_head.weight':target=name
        else:raise ValueError('Unknown checkpoint key: '+name)
        if target in mapped:raise ValueError('Duplicate mapped key: '+target)
        mapped[target]=value
    if 'model.embed_tokens.weight'not in mapped:raise ValueError('Text embedding is missing')
    embedding=mapped['model.embed_tokens.weight']
    if 'lm_head.weight'in mapped and not torch.equal(mapped['lm_head.weight'],embedding):raise ValueError('Tied output head differs from embedding')
    mapped['lm_head.weight']=embedding
    return mapped,{'excluded_keys':sorted(excluded),'native_MTP_policy':'disabled_identically_both_conditions','text_only':True}


def load_text_from_state(config,state):
    if not config.tie_word_embeddings:raise ValueError('This candidate expects its published tied embedding/head')
    model=Qwen3_5ForCausalLM(copy.deepcopy(config))
    mapped,receipt=map_text_state(state)
    result=model.load_state_dict(mapped,strict=True)
    model.tie_weights()
    assert not result.missing_keys and not result.unexpected_keys
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert not any(p.is_meta for p in model.parameters())
    return model,receipt


def initialize_pair(config,state,*,foresight_config=None):
    baseline,receipt=load_text_from_state(config,state)
    experimental,other=load_text_from_state(config,state)
    assert receipt==other
    for (a,x),(b,y)in zip(baseline.named_parameters(),experimental.named_parameters(),strict=True):
        assert a==b and torch.equal(x,y)and x is not y
    return QwenSFTModel(baseline),QwenSFTModel(experimental,add_foresight=True,foresight_config=foresight_config),receipt


def initialize_pair_from_local_files(config,files,*,expected_sha256,foresight_config=None):
    """Local safetensors only; missing files or hashes fail, never fetch remotely."""
    from safetensors.torch import load_file
    state={};verified=[]
    for filename in files:
        path=Path(filename)
        if not path.is_file():raise FileNotFoundError(path)
        expected=expected_sha256.get(str(path))
        if expected is None:raise ValueError('Missing expected file hash: '+str(path))
        with path.open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=expected:raise ValueError('Local checkpoint hash mismatch: '+str(path))
        shard=load_file(str(path),device='cpu')
        if set(state).intersection(shard):raise ValueError('Duplicate checkpoint key across files')
        state.update(shard);verified.append({'path':str(path),'sha256':digest,'bytes':path.stat().st_size})
    baseline,experimental,receipt=initialize_pair(config,state,foresight_config=foresight_config)
    return baseline,experimental,{**receipt,'verified_local_files':verified,'network_download':False}
