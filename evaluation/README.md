# Evaluation

The [cached decoder](../src/foresighter/qwen/qwen_sft_generation.py), [batched generation](../src/foresighter/qwen/qwen_sft_batched_generation.py), [reference scoring](../src/foresighter/qwen/qwen_sft_batched_reference.py) and [dense evaluation utilities](../experiments/dense/src/hrm_text_tf/official/evaluation/) are separate from aggregation.

```bash
python evaluation/score.py qwen outputs/scores.jsonl
python evaluation/score.py dense outputs/scores.jsonl
python evaluation/score.py moe outputs/losses.jsonl
```

The scorer accepts local JSON Lines with a caller-defined `task` key. Use `--tasks` to set the expected number of distinct tasks. Qwen and dense runs take a fractional `score` per scoring unit. Compute any required subject or subtask means first. The script gives each task equal weight.

For MoE, supply `loss_sum` in nats and `num_tokens`. Sum losses and counts within each task, divide to obtain task NLLs and exponentiate their arithmetic mean. This keeps task weights equal across different target lengths.
