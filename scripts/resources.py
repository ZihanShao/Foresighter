"""Analytic cached-decoding matrix-multiply costs for the four HRM configurations.

One multiply-add is two FLOPs. T includes the current observed input; a foresight-pass
query sees T prefix keys plus its own key. No model, checkpoint, training data,
or tensor runtime is loaded. The accounting is reproduced in Appendix C.

Operator audit in the dense implementation:
  src/loop_transformer_backbones/hrm_text/block.py: five attention projections,
    three SwiGLU projections, full-width multi-head attention.
  src/hrm_text_tf/hf/lookahead_backbone.py: HRMSelfRefiner uses the same block.
  src/lookahead_tf/hf/refiner.py: two input-gate and three fusion matrices.
  src/lookahead_tf/hf/model.py: top-m weighted draft-embedding mixture.
  src/lookahead_tf/hf/k1_inference.py: cached decoding and final readout; the
    draft readout is in model.py. No future-auxiliary readout runs at decoding.
  src/hrm_text_tf/official/kv_reuse.py: reader cycles still project full G/Q/K/V.

Elementwise operations, normalization, softmax, selection, prefill, and training
losses are outside this analytic matrix-multiply convention.
"""

import json



CONTEXT_TOKENS = 4096
FFN_WIDTH = 4096
VOCAB_SIZE = 65536
DRAFT_TOP_M = 128
UNIQUE_BACKBONE_LAYERS = 33
UNIQUE_REFINER_LAYERS = 3
MODEL_KEYS = ('hrm', 'shared_kv', 'foresighter', 'hrm2')


def block_flops(width, context_tokens):
    return 10 * width**2 + 6 * width * FFN_WIDTH + 4 * context_tokens * width


def decode_resources(models):
    """Validate parameter counts and estimate cached decoding work."""
    result = {}
    for key in MODEL_KEYS:
        model = models[key]
        d = model['width']
        block_parameters = 5 * d**2 + 3 * d * FFN_WIDTH
        head_parameters = 2 * VOCAB_SIZE * d  # Separate input and output tables.
        if key == 'foresighter':
            prefix = model['blocks'] - model['banks']
            refiner = 2 * model['banks'] - model['blocks']
            if (prefix, refiner) != (126, 6):
                raise ValueError('Foresighter must use two cycles and a tied 3-layer refiner twice')
            parameters = (head_parameters
                          + (UNIQUE_BACKBONE_LAYERS + UNIQUE_REFINER_LAYERS) * block_parameters
                          + 5 * d**2 + d)
            parts = {
                'prefix_blocks': prefix * block_flops(d, CONTEXT_TOKENS),
                'foresight_blocks': prefix * block_flops(d, CONTEXT_TOKENS + 1),
                'refiner_blocks': refiner * block_flops(d, CONTEXT_TOKENS),
                'foresight_input_projections': 4 * d**2,
                'fusion_projections': 6 * d**2,
                'draft_and_final_readouts': 4 * VOCAB_SIZE * d,
                'draft_embedding_mixture': 2 * DRAFT_TOP_M * d,
            }
        else:
            parameters = head_parameters + UNIQUE_BACKBONE_LAYERS * block_parameters
            parts = {
                'backbone_blocks': model['blocks'] * block_flops(d, CONTEXT_TOKENS),
                'final_readout': 2 * VOCAB_SIZE * d,
            }
        if parameters != model['parameters']:
            raise ValueError(f'Unique-parameter reconstruction disagrees with architecture: {key}')
        result[key] = {'parameters': parameters, 'forward_flops': sum(parts.values()),
                       'breakdown': parts}
    if result['shared_kv']['forward_flops'] != result['hrm2']['forward_flops']:
        raise ValueError('The evaluated KV-reuse arm retains full projection work')
    return result



def architectures():
    cycles = 2 * (3 * 15 + 18)
    refiner = 3 * 2
    baseline = dict(width=1536, parameters=1213464576, banks=cycles, blocks=cycles)
    return {
        "hrm": baseline,
        "shared_kv": dict(baseline, blocks=2 * cycles),
        "foresighter": dict(width=1440, parameters=1209371040, banks=cycles + refiner,
                            blocks=2 * cycles + refiner),
        "hrm2": dict(baseline, banks=2 * cycles, blocks=2 * cycles),
    }


if __name__ == "__main__":
    models = architectures()
    cost = decode_resources(models)
    for name, spec in models.items():
        cost[name]["kv_elements_per_token"] = 2 * spec["banks"] * spec["width"]
    print(json.dumps(cost, indent=2))
