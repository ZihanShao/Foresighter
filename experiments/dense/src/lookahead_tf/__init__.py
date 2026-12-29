"""Look-ahead Transformer; backend imports are lazy."""

from importlib import import_module

_EXPORTS = {
    "LookaheadConfig": ("lookahead_tf.policy", "LookaheadConfig"),
    "ModelConfig": ("lookahead_tf.hf.config", "ModelConfig"),
    "ExperimentConfig": ("lookahead_tf.hf.config", "ExperimentConfig"),
    "load_experiment_config": ("lookahead_tf.hf.config", "load_experiment_config"),
    "LookaheadCache": ("lookahead_tf.hf.model", "LookaheadCache"),
    "LookaheadOutput": ("lookahead_tf.hf.model", "LookaheadOutput"),
    "LookaheadTransformer": ("lookahead_tf.hf.model", "LookaheadTransformer"),
    "LookaheadTask": ("lookahead_tf.hf.task", "LookaheadTask"),
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value
