"""Validate paper operators independently of execution/feedback policy."""

from .profile import PADDED_VOCAB_SIZE, backbone_metadata, validate_rope_theta


def validate_backbone_args(args):
    rope_theta = validate_rope_theta(args.rotary_base)
    # Preserve paper operators while allowing explicit depth controls.
    # Existing configurations still select the original 20-layer backbone.
    if type(args.num_layers) is not int or args.num_layers < 1:
        raise ValueError("paper2604_vanilla requires num_layers to be a positive integer")
    required = {
        "seq_length": 2048,
        "max_position_embeddings": 2048,
        "normalization": "RMSNorm",
        "layernorm_epsilon": 1e-6,
        "hidden_dropout": 0.0,
        "attention_dropout": 0.0,
        "position_embedding_type": "rope",
        "rotary_percent": 1.0,
        "vocab_size": 32001,
        "make_vocab_size_divisible_by": 64,
        "tokenizer_type": "HuggingFaceTokenizer",
        "untie_embeddings_and_output_weights": True,
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
    }
    for name, expected in required.items():
        if getattr(args, name, None) != expected:
            raise ValueError(f"paper2604_vanilla requires {name}={expected!r}")
    if (
        args.hidden_size % 128
        or args.num_attention_heads * 128 != args.hidden_size
        or args.ffn_hidden_size != 4 * args.hidden_size
        or args.kv_channels not in (None, 128)
    ):
        raise ValueError("paper2604_vanilla requires width=128*heads and FFN=4*width")
    for name in (
        "attention_output_gate",
        "group_query_attention",
        "qk_layernorm",
        "qk_l2_norm",
        "swiglu",
        "add_bias_linear",
        "add_qkv_bias",
        "window_size",
        "spec",
        "rope_scaling",
        "rotary_interleaved",
        "seq_len_interpolation_factor",
        "apply_residual_connection_post_layernorm",
        "apply_layernorm_1p",
        "use_mup",
        "multi_latent_attention",
        "num_experts",
        "use_flash_attn",
        "use_fused_rotary_pos_emb",
        "reset_position_ids",
        "reset_attention_mask",
        "eod_mask_loss",
        "fp8",
        "fp4",
        "sequence_parallel",
        "use_legacy_models",
        "enable_mhc_connections",
        "apply_query_key_layer_scaling",
        "squared_relu",
        "fp32_residual_connection",
        "recompute_granularity",
        "use_te_activation_func",
        "quick_geglu",
        "openai_gelu",
        "onnx_safe",
        "squared_relu_with_offset",
        "softmax_scale",
        "attn_logit_softcapping",
        "use_checkpoint_args",
        "use_rope_scaling",
        "rotary_seq_len_interpolation_factor",
        "logit_dtype",
    ):
        if getattr(args, name, None):
            raise ValueError(f"paper2604_vanilla does not support {name}")
    if getattr(args, "num_query_groups", None) not in (None, args.num_attention_heads):
        raise ValueError("paper2604_vanilla requires one KV head per query head")
    if getattr(args, "softmax_type", "vanilla") != "vanilla":
        raise ValueError("paper2604_vanilla requires ordinary attention softmax")
    if getattr(args, "padded_vocab_size", None) not in (None, PADDED_VOCAB_SIZE):
        raise ValueError("paper2604_vanilla requires padded_vocab_size=32064")
    # A full training checkpoint can resume this profile. Weight-only warm starts
    # remain unsupported; the launcher separately enforces fresh-run isolation.
    if getattr(args, "pretrained_checkpoint", None) or getattr(args, "finetune", False):
        raise ValueError("paper2604_vanilla requires full checkpoint resume, not pretrained/finetune")
    return backbone_metadata(args.hidden_size, args.num_layers, args.vocab_size, rope_theta=rope_theta)
