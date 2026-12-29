"""Strict native model/EMA loading from our FSDP2 epochs or native exports."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from . import UPSTREAM_REVISION
from ..hrm_feedback import HRMFeedbackLM
from ..config import HRMFeedback


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_classes(source):
    source = Path(source)
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError("Unqualified HRM upstream source revision")
    subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD"], check=True,
                   stdout=subprocess.DEVNULL)
    if "models.layers" not in sys.modules:
        from .attention import install
        install()
        sys.path.insert(0, str(source))
    else:
        loaded = Path(sys.modules['models.layers'].__file__).resolve()
        if not loaded.is_relative_to(source.resolve()):
            raise ValueError("Conflicting native models package already imported")
        from .attention import cached_attention, full_attention
        layers = sys.modules['models.layers']
        if (layers.flash_attn_varlen_prefixlm is not full_attention
                or layers.flash_attn_with_kvcache is not cached_attention):
            raise ValueError('Native model already uses a different attention backend; use a fresh process')
    from models.baselines.hrm_nocarry_bp_warmup import HierarchicalReasoningModel
    from models.lm_head import LMHead
    return HierarchicalReasoningModel, LMHead


def rebuild_rotary(native_model, config):
    from models.layers import RotaryEmbedding
    for level in (native_model.H_level, native_model.L_level):
        level.core.rotary_emb = RotaryEmbedding(
            config['hidden_size'] // config['num_heads'], config['max_seq_len'], config['rope_theta'])


def build_model(state, config, source):
    if config.get('attn_type') != 'causal':
        raise ValueError('Only the trained causal HRM architecture is supported')
    core, head = native_classes(source)
    if "kv_reuse_cycle_sources" in config:
        from ..kv_reuse import reuse_model_class
        core = reuse_model_class(core)
    with torch.device('meta'):
        model = head(core(config), config)
    model.load_state_dict(state, strict=True, assign=True)
    rebuild_rotary(model.model, config)
    if any(t.is_meta for t in model.buffers()):
        raise ValueError('Unmaterialized native buffer')
    return model.eval()


def build_fbw_model(state, config, source, num_passes, feedback_sources=("H2",)):
    """Strictly load the native HRM, outer gate and optional cycle projection."""
    if config.get('attn_type') != 'causal':
        raise ValueError('Only the trained causal HRM architecture is supported')
    core, head = native_classes(source)
    with torch.device('meta'):
        base = head(core(config), config)
        model = HRMFeedbackLM(base, HRMFeedback(num_passes, feedback_sources))
    model.load_state_dict(state, strict=True, assign=True)
    rebuild_rotary(model.base.model, config)
    if any(t.is_meta for t in model.buffers()):
        raise ValueError('Unmaterialized native buffer')
    return model.eval()


def build_lookahead_model(state, model_config, lookahead_config):
    from hrm_text_tf.hf.config import ModelConfig
    from lookahead_tf.policy import LookaheadConfig
    from loop_transformer_backbones.hrm_text import HRMBlock
    from ..lookahead import LookaheadLM, ModelSettings

    settings = ModelSettings(ModelConfig(**model_config), LookaheadConfig(**lookahead_config))
    paired = settings.lookahead.feedback_source == 'refined_pseudo'
    if paired and settings.lookahead.num_passes < 2:
        raise ValueError('Paired feedback evaluation requires training with at least K2')
    if not paired and settings.lookahead.num_passes != 1:
        raise ValueError('Official Lookahead evaluation without outer feedback requires K1')
    with torch.device('meta'):
        model = LookaheadLM(settings)
    model.load_state_dict(state, strict=True, assign=True)
    # Non-persistent RoPE frequencies are absent from the state dict. Rebuild
    # them before moving the meta-constructed model, preserving FP32 trig.
    for block in model.modules():
        if isinstance(block, HRMBlock):
            block.inv_freq = block.config.rope_theta ** (
                -torch.arange(0, block.config.head_dim, 2, dtype=torch.float32)
                / block.config.head_dim)
    if any(t.is_meta for t in model.buffers()):
        raise ValueError('Unmaterialized Lookahead buffer')
    model.eval()
    # Qualify the inference policy before allocating device memory.
    model.core.inference_pipeline(full_bandwidth=paired)
    return model


def dcp_state(checkpoint, weights):
    import torch.distributed.checkpoint as dcp
    if weights not in {'ema', 'model'}:
        raise ValueError('weights must be ema or model')
    reader = dcp.FileSystemReader(checkpoint)
    metadata = reader.read_metadata()
    model_meta = {k: v for k, v in metadata.state_dict_metadata.items() if k.startswith('model.')}
    if not model_meta:
        raise ValueError('No model entries in DCP checkpoint')
    state = {k.removeprefix('model.'): torch.empty(v.size, dtype=v.properties.dtype)
             for k, v in model_meta.items()}
    payload = {'model': state}
    ema = {}
    if weights == 'ema':
        for key, tensor in state.items():
            fqn = f'optim.state.{key}.param_ema'
            if fqn in metadata.state_dict_metadata:
                desc = metadata.state_dict_metadata[fqn]
                if tuple(desc.size) != tuple(tensor.shape) or desc.properties.dtype != tensor.dtype:
                    raise ValueError(f'EMA shape/dtype differs from model parameter {key}')
                ema[key] = {'param_ema': torch.empty(desc.size, dtype=desc.properties.dtype)}
            elif key.split('.')[-1] != 'zL_init':
                # Native HRM keeps this latent initialization buffer un-EMAed;
                # HRM+FBW nests it under base.*, so match on the leaf name.
                raise ValueError(f'EMA requested but absent for parameter {key}')
        payload['optim'] = {'state': ema}
    dcp.load(payload, storage_reader=reader, no_dist=True)
    for key, values in ema.items():
        state[key] = values['param_ema']
    if not all(torch.isfinite(t).all().item() for t in state.values()):
        raise ValueError('Nonfinite checkpoint tensor')
    return state


def load_checkpoint(path, source, *, epoch=None, weights='ema', device='cpu', dtype=torch.bfloat16):
    from safetensors.torch import load_file
    if weights not in {'ema', 'model'}:
        raise ValueError('weights must be ema or model')
    if epoch is not None and (type(epoch) is not int or epoch < 1):
        raise ValueError('epoch must be a positive integer')
    path = Path(path)
    if path.is_file():
        pointer = json.loads(path.read_text())
        if pointer.get('checkpoint_format') != 'hrm_evaluation_pointer_v1':
            raise ValueError('Unknown HRM evaluation pointer')
        if pointer.get('weights') != weights:
            raise ValueError('Requested weight kind differs from verified checkpoint pointer')
        path = Path(pointer['directory'])
    arm = 'hrm'
    fbw_passes = None
    fbw_shape = None
    lookahead_cfg = None
    expected_count = None
    if (path / 'recipe.json').is_file():
        epoch = 4 if epoch is None else epoch
        recipe = json.loads((path / 'recipe.json').read_text())
        if recipe.get('upstream_revision') != UPSTREAM_REVISION:
            raise ValueError('Checkpoint upstream revision mismatch')
        arm = recipe.get('architecture', {}).get('arm', 'hrm')
        expected_count = recipe['parameters']
        if arm == 'hrm_fbw':
            fbw_shape = HRMFeedback(**recipe['architecture']['fbw'])
            fbw_passes = fbw_shape.num_passes
            expected_count = fbw_shape.parameter_count
            if recipe.get('parameters') != expected_count:
                raise ValueError('HRM+FBW parameter count differs from recorded feedback sources')
        elif arm == 'lookahead':
            from dataclasses import asdict
            from ..config import LookaheadArchitecture
            from ..lookahead import model_settings

            shape = LookaheadArchitecture(**recipe['architecture']['lookahead_shape'])
            if shape.feedback_source == 'refined' and shape.num_passes != 1:
                raise ValueError('Official Lookahead evaluation without outer feedback requires K1')
            settings = model_settings(shape)
            model_cfg = asdict(settings.model)
            lookahead_cfg = recipe['architecture']['lookahead']
            expected_count = recipe['parameters']
        elif arm != 'hrm':
            raise ValueError(f'Unsupported checkpoint arm: {arm}')
        checkpoint = path / f'checkpoints/fsdp2_epoch_{epoch}'
        receipt = json.loads((checkpoint / 'receipt.json').read_text())
        if receipt['epoch'] != epoch or receipt.get('debug_partial_epoch'):
            raise ValueError('Not a complete requested epoch checkpoint')
        if arm == 'hrm_fbw':
            saved_fbw = receipt.get('architecture', {}).get('fbw')
            if saved_fbw is None or HRMFeedback(**saved_fbw) != fbw_shape:
                raise ValueError('HRM+FBW checkpoint feedback sources differ from recipe')
        if arm != 'lookahead':
            model_cfg = recipe['recipe']['arch'] | {'max_seq_len': 4096, 'vocab_size': 65536}
        if arm == 'hrm':
            from ..kv_reuse import CycleKVReuse
            policy = (CycleKVReuse(model_cfg['kv_reuse_cycle_sources']).receipt()
                      if 'kv_reuse_cycle_sources' in model_cfg else None)
            for saved in (recipe, receipt):
                if saved.get('architecture', {}).get('kv_reuse') != policy:
                    raise ValueError('HRM checkpoint KV reuse differs from recipe/model config')
        data_meta = json.loads((Path(recipe['recipe']['data']['path']) / 'metadata.json').read_text())
        tokenizer_info = data_meta['tokenizer_info']
        tokenizer = Path(tokenizer_info['tokenizer_path'])
        state = dcp_state(checkpoint, weights)
        identity = {'checkpoint': str(checkpoint), 'checkpoint_metadata_sha256': sha256(checkpoint / '.metadata'),
                    'step': receipt['step'], 'epoch': epoch, 'weights': weights,
                    'upstream_revision': recipe['upstream_revision']}
    else:
        cfg = json.loads((path / 'config.json').read_text())
        formats = {'safetensors_native_hrm_text_state_dict': 'hrm',
                   'safetensors_native_hrm_lookahead_state_dict': 'lookahead'}
        if cfg.get('checkpoint_format') not in formats:
            raise ValueError('Expected native HRM safetensors checkpoint')
        arm = formats[cfg['checkpoint_format']]
        if cfg.get('upstream_revision') != UPSTREAM_REVISION:
            raise ValueError('Checkpoint upstream revision mismatch')
        if epoch is not None and cfg.get('epoch') != epoch:
            raise ValueError('Requested epoch differs from native checkpoint metadata')
        kinds = {'ema': 'ema', 'model': 'model', 'original_model_not_ema': 'model'}
        if cfg.get('weights') not in kinds:
            raise ValueError('Native checkpoint must explicitly identify its weight kind')
        actual = kinds[cfg['weights']]
        if actual != weights:
            raise ValueError(f'Requested {weights} weights, but export contains {actual}')
        if arm == 'lookahead':
            if cfg.get('architecture') != 'hrm_text_lookahead':
                raise ValueError('Lookahead checkpoint architecture mismatch')
            if cfg['lookahead_config'].get('num_passes') != 1:
                raise ValueError('Official Lookahead evaluation without outer feedback requires K1')
            if cfg.get('trained_active_passes', 1) != 1:
                raise ValueError('Lookahead checkpoint was not trained with active K1')
            model_cfg = cfg['model_config']
            lookahead_cfg = cfg['lookahead_config']
            expected_count = cfg['parameter_count']
        else:
            model_cfg = cfg['native_model_config']
            expected_count = cfg.get('parameter_count')
        state = load_file(str(path / 'model.safetensors'), device='cpu')
        tokenizer = path / 'tokenizer/tokenizer.json'
        tokenizer_info = cfg.get('tokenizer_info') or {
            'boq': '<|im_start|>', 'eoq': '<|im_end|>', 'eoa': '<|box_end|>',
            'condition_mapping': {'cot': '<|object_ref_end|>', 'synth': '<|quad_end|>',
                                  'direct': '<|object_ref_start|>', 'noisy': '<|quad_start|>'}}
        identity = {'checkpoint': str(path), 'source_model_sha256': sha256(path / 'model.safetensors'),
                    'step': cfg['iteration'], 'epoch': cfg['epoch'], 'weights': actual,
                    'upstream_revision': cfg['upstream_revision']}
    if arm == 'lookahead':
        model = build_lookahead_model(state, model_cfg, lookahead_cfg)
    else:
        model = (build_fbw_model(state, model_cfg, source, fbw_passes, fbw_shape.feedback_sources) if arm == 'hrm_fbw'
                 else build_model(state, model_cfg, source))
    count = sum(p.numel() for p in model.parameters())
    if expected_count is None:
        expected_count = 1218186240 if arm == 'hrm_fbw' else 1213464576
    if count != expected_count:
        raise ValueError(f'Unexpected production HRM parameter count: {count}')
    if not all(torch.isfinite(t).all().item() for t in model.state_dict().values()):
        raise ValueError('Nonfinite model weights')
    model.to(device=device, dtype=dtype)
    architectures = {'hrm': 'hrm_text', 'hrm_fbw': 'hrm_fbw', 'lookahead': 'hrm_text_lookahead'}
    identity.update(architecture=architectures[arm],
                    parameter_count=count, native_model_config=model_cfg,
                    tokenizer_sha256=sha256(tokenizer), dtype=str(dtype))
    if arm == 'hrm_fbw':
        identity.update(fbw_num_passes=fbw_passes, native_parameter_count=1213464576,
                        fbw_feedback_sources=list(fbw_shape.feedback_sources),
                        feedback_parameter_count=count - 1213464576)
    if arm == 'lookahead':
        paired = lookahead_cfg.get('feedback_source', 'refined') == 'refined_pseudo'
        identity.update(model_config=model_cfg, lookahead_config=lookahead_cfg,
                        outer_feedback=paired, num_passes=lookahead_cfg.get('num_passes', 1))
        if lookahead_cfg.get('refiner_variant') == 'R2':
            identity.update(strategy='R2', shared_backbone=True,
                            latent_horizon=lookahead_cfg['latent_horizon'],
                            thinking_positions=lookahead_cfg['thinking_positions'],
                            thinking_selection=lookahead_cfg['thinking_selection'],
                            inference_cache='full_prefix_recomputation')
    return model, tokenizer, tokenizer_info, identity
