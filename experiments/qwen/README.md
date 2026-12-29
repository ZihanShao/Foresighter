# Qwen fine-tuning

Use `base` for standard fine-tuning, `shared_kv` for two traversals with read-only prefix memory, or `foresighter` for the complete model. The three variants use the same text backbone. The native multi-token prediction module is excluded throughout.

## Model

[Draft selection](../../src/foresighter/qwen/qwen_foresight.py) keeps one winner per group of 32 logits and normalizes the highest 128 winners. The [refiner](../../src/foresighter/qwen/qwen_post_training_model.py) revisits layers 2, 6 and 4 in that order, counted from one. It reads the original attention KV and recurrent states. The previous forecast enters through a width-192 bottleneck after the refiner's final normalization.

[Target construction](../../src/foresighter/qwen/sft_batches.py) masks invalid two-step targets. The main and forecast losses use independent global denominators. The forecast coefficient is 0.2.

## Run

```bash
PYTHONPATH=src python experiments/qwen/smoke.py
```

The full trainer uses eight CUDA processes with PyTorch, Transformers, Safetensors, Flash Linear Attention and Liger Kernel. Supply the checkpoint matching the revision and digest in the [configuration](configs/foresighter.json). Use a separate output directory per variant.

```bash
PYTHONPATH=src:. torchrun --standalone --nproc-per-node=8 experiments/qwen/train.py foresighter \
  --weights weights/qwen --provider my_adapter --data inputs/local --output runs/qwen
```

Replace `my_adapter` with a local Python module implementing `open_dataset(path, split)`. The [wrapper](../../src/foresighter/qwen/qwen_sft_execution.py) uses indexed access and an `entries` attribute containing the length and supervised count per item. See the [synthetic provider test](../../tests/test_release.py) for the exact interface. The adapter controls the order. Training performs a single pass and writes the latest checkpoint and metrics.
