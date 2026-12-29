"""Exercise all three Qwen paths on synthetic IDs with random weights, entirely offline."""
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from foresighter.qwen.qwen_post_training_model import QwenPostTrainingModel
from foresighter.qwen.qwen_training_model import QwenTrainingModel
from foresighter.qwen.qwen_sft_generation import CachedQwenSFT


def tiny(arm="foresighter"):
    torch.manual_seed(42)
    cfg = Qwen3_5TextConfig(
        vocab_size=4096, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2,
        layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
        max_position_embeddings=128, pad_token_id=0, eos_token_id=2, bos_token_id=1,
        rope_parameters={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":1.0,
                         "mrope_section":[2,3,3]}, attention_dropout=0.0)
    model = Qwen3_5ForCausalLM(cfg)
    if arm == "foresighter":
        return QwenPostTrainingModel(model, activation_checkpointing=False)
    return QwenTrainingModel(model, {"base":"BASELINE","shared_kv":"LOOP_KV_REUSE"}[arm],
                             activation_checkpointing=False)


def features(model, ids):
    return model.features(ids, torch.ones_like(ids, dtype=torch.bool), torch.zeros_like(ids))


if __name__ == "__main__":
    torch.set_num_threads(1)
    ids = torch.tensor([[1, 39, 55, 93, 22, 41, 110]])
    with torch.no_grad():
        for arm in ("base", "shared_kv", "foresighter"):
            model = tiny(arm).eval()
            hidden, forecast, trace = features(model, ids)
            cache = CachedQwenSFT(model, max_context=128)
            cache.prefill(ids[:, :-1])
            logits = cache.append(ids[:, -1:])
            direct = model.backbone.lm_head(hidden[:, -1])
            torch.testing.assert_close(logits, direct, atol=2e-5, rtol=2e-4)
            print(arm, "hidden", tuple(hidden.shape), "forecast",
                  None if forecast is None else tuple(forecast.shape),
                  "max logit error", (logits - direct).abs().max().item())
