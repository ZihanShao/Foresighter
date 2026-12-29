"""Source-pinned arXiv:2604.21106 backbone facts, independent of execution policy.

Source: kschwethelm/looped-lm-scaling, preprint 122366472a31e57982a2877eeee10bb115477713.
The model/tokenizer are identical at the recipe's ad7d8f3 source pin.
"""

from ..shared.rope import DEFAULT_ROPE_THETA, validate_rope_theta

ARXIV_ID = "2604.21106"

# Persisted experiment/checkpoint identifier; independent of the Python package name.
PAPER_PROFILE = "paper2604_vanilla"
SOURCE_COMMIT = "122366472a31e57982a2877eeee10bb115477713"

__all__ = [
    "ARXIV_ID", "PAPER_PROFILE", "SOURCE_COMMIT", "DEFAULT_ROPE_THETA", "validate_rope_theta",
    "VOCAB_SIZE", "PADDED_VOCAB_SIZE", "parameter_counts", "backbone_metadata",
]


VOCAB_SIZE = 32001
PADDED_VOCAB_SIZE = 32064


def parameter_counts(width: int, layers: int = 20, padded_vocab: int = PADDED_VOCAB_SIZE):
    matrices = layers * 12 * width**2
    norms = (2 * layers + 3) * width
    return {
        "non_embedding_matrix_formula": matrices,
        "non_embedding_paper_N": matrices + norms,
        "total_trainable": matrices + norms + 2 * padded_vocab * width,
        "feedback_parameters": 0,
    }


def backbone_metadata(width: int, layers: int, vocab_size: int = VOCAB_SIZE, *, rope_theta: float = DEFAULT_ROPE_THETA):
    return {
        "backbone_profile": PAPER_PROFILE,
        "source_commit": SOURCE_COMMIT,
        "width_scale": width // 64,
        "hidden_size": width,
        "num_layers": layers,
        "head_dim": 128,
        "num_attention_heads": width // 128,
        "num_kv_heads": width // 128,
        "ffn_hidden_size": 4 * width,
        "activation": "squared_relu",
        "attention": "full_causal",
        "attention_output_gate": False,
        "qk_norm": "functional_rmsnorm_after_rope",
        "norm_epsilon": 1e-6,
        "model_level_norms": ["embedding", "recur", "final"],
        "rope_base": validate_rope_theta(rope_theta),
        "rope_convention": "split_half_negative_angle_bf16_cos_sin",
        "bias": False,
        "dropout": 0.0,
        "residual_multiplier": 1.0,
        "residual_and_norm_scale_dtype": "float32",
        "projection_dtype": "bfloat16 (production)",
        "tied_embeddings": False,
        "vocab_size": vocab_size,
        "padded_vocab_size": PADDED_VOCAB_SIZE,
        "logit_softcap": 15.0,
        "crop_padding_before_loss": True,
        "initialization": {
            "embedding_normal_std": 1.0,
            "head_normal_std": 0.001,
            "matrix_uniform_bound": "sqrt(3/fan_in)",
            "norm_scale": 1.0,
        },
        "parameter_counts": parameter_counts(width, layers),
        "tokenizer_fidelity_note": (
            "Released preprint/current code uses 32001 active tokens, padded to 32064; "
            "paper table reports 32008. Follow executable release; do not invent seven tokens."
        ),
    }
