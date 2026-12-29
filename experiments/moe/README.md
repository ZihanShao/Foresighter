# Marin MoE pretraining

Use the [Marin checkout](https://github.com/marin-community/marin/tree/8577d258214dd0dcb992c04458ee4eb10496d4e5) with JAX 0.11.1, Equinox, Levanter, Haliax, JMP and Fray. Include the checkout root in `PYTHONPATH` so `experiments.grug.moe_hero_ep` is importable. Set `MARIN_TOKENIZER_DIR` to your local tokenizer.

## Select a model

| Variant | Native execution |
| --- | --- |
| [base](configs/base.json) | [One traversal](controls/train_d1024.py) |
| [shared_kv](configs/shared_kv.json) | [Two traversals](src/moe_fusion/native/loop_model.py) with the first traversal's KV |
| [foresighter](configs/foresighter.json) | [One soft draft](src/moe_fusion/native/foresight_model.py) and a [previous-forecast residual](src/moe_fusion/previous_pseudo.py) after refinement |

The main model uses `--arm f-p --fp-layout C --prev-pseudo-fusion --fusion-position post_refiner`. Selecting `f-p` alone omits the previous forecast. The wrapper selects width 768 explicitly. Layout C reuses layers 2, 6 and 4 in one-based indexing.

## Preview the launch plan

```bash
python experiments/moe/train.py foresighter --data inputs/local --output runs/moe
```

The [input adapter](src/moe_fusion/native/recipe.py) accepts a local cache. Use `--eval-root` to add an optional validation cache. Append `--phase 1 --execute` to start the first phase, then advance the phase number after each checkpoint. Keep the same run directory across phases of one model. Each model needs its own run directory.

The learning-rate schedule spans 11,420 steps throughout. Foresighter uses phase boundaries at 156, 1,500 and 11,420. [Gradient accumulation](src/moe_fusion/logical_microbatch.py) separates physical memory limits from logical loss normalization and routing statistics.
