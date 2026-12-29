<div align="center">

# Foresighter

### Thinking Beyond the Next Token

Zihan Shao<sup>1*</sup>, Siyu Chen<sup>1*</sup>, Xuyuan Xiong<sup>2</sup>,<br>
Jianliang He<sup>1</sup>, Fengzhuo Zhang<sup>1</sup>, Zhuoran Yang<sup>1†</sup>

<sup>1</sup>Yale University · <sup>2</sup>MMLab@HKU<br>
<sub>* Equal contribution. † Corresponding author.</sub>

**[Qwen SFT](experiments/qwen/) · [Dense pretraining](experiments/dense/) · [MoE pretraining](experiments/moe/) · [Analysis](analysis/)**

**Training and evaluation code for Foresighter in PyTorch and JAX.**

</div>

## Overview

**Can a language model choose the next token more accurately by anticipating what follows it?**

Foresighter makes two passes through the same backbone. The first pass forms a soft draft of $x_{t+1}$. The second pass uses this draft to forecast $x_{t+2}$ from a hypothetical next position. A short refiner brings the forecast back to position $t$ to help choose $x_{t+1}$. The model emits one token per decoding step.

<p align="center">
  <img src="assets/method.svg" alt="The draft pass writes prefix memory. The foresight pass reads it. The refiner combines the draft state and the forecast to choose the next token." width="900">
</p>

- **A soft draft guides the extra pass.** The model [mixes candidate embeddings](src/foresighter/qwen/qwen_foresight.py) and uses the mixture to gate a projection of the draft state. An auxiliary loss trains the forecast to predict two tokens ahead.
- **Both passes share prefix memory.** The [decoder](src/foresighter/qwen/qwen_sft_generation.py) keeps the observed prefix and discards temporary keys and values from the foresight pass. The [dense refiner](experiments/dense/src/hrm_text_tf/official/lookahead.py) adds a small history of its own.
- **A forecast can help twice.** In [Qwen](src/foresighter/qwen/qwen_post_training_model.py) and [MoE](experiments/moe/src/moe_fusion/native/foresight_model.py), the current forecast guides refinement. On the next step, the model revisits that forecast after observing the chosen token.
- **Swapping forecasts tests their role.** Exchanging current forecasts across contexts lowers next-token accuracy more than exchanging previous forecasts. The [intervention functions](analysis/) isolate the two paths.

## Install

Use Python 3.12 for the CPU example. Run the following commands from the repository root.

```bash
git clone https://github.com/ZihanShao/Foresighter.git
cd Foresighter
python -m pip install -r requirements-cpu.txt
PYTHONPATH=src python experiments/qwen/smoke.py
```

The example builds three small models with random weights and compares incremental decoding with a full forward pass. The experiment guides below list the additional requirements for accelerator training.

## Train

Each family has a training entry point and a directory of model configurations.

| Experiment | Entry point | Configurations |
| --- | --- | --- |
| [Qwen3.5-2B](experiments/qwen/) | [PyTorch](experiments/qwen/train.py) | [Standard SFT](experiments/qwen/configs/base.json) · [Shared KV](experiments/qwen/configs/shared_kv.json) · [Foresighter](experiments/qwen/configs/foresighter.json) |
| [Dense HRM](experiments/dense/) | [PyTorch](experiments/dense/train.py) | [HRM](experiments/dense/configs/hrm.yaml) · [Shared KV](experiments/dense/configs/shared_kv.yaml) · [HRM²](experiments/dense/configs/hrm2.yaml) · [Foresighter](experiments/dense/configs/foresighter.yaml) |
| [Marin MoE](experiments/moe/) | [JAX](experiments/moe/train.py) | [Single pass](experiments/moe/configs/base.json) · [Shared KV](experiments/moe/configs/shared_kv.json) · [Foresighter](experiments/moe/configs/foresighter.json) |

Inspect the launch commands before starting a run.

```bash
python experiments/qwen/train.py --help
python experiments/dense/train.py foresighter --source /path/to/HRM-Text --output runs/dense --nproc 8
python experiments/moe/train.py foresighter --data inputs/local --output runs/moe
```

The dense and MoE commands print the launch plan by default. See the [ablation guide](experiments/ablations/) for the differences between residual placement, draft selection and auxiliary supervision.

## Evaluate

```bash
python -m unittest discover -s tests -v
python scripts/resources.py
python evaluation/score.py --help
```

The tests check causality, cache reuse, target alignment, gradient flow and model selection. The [resource calculator](scripts/resources.py) estimates persistent attention KV and matrix multiplication FLOPs per decoded token. The [evaluation utilities](evaluation/) support generation, reference scoring and task aggregation. Full runs require locally supplied inputs and weights.

## License and acknowledgments

We build on Qwen, Transformers, HRM-Text, Marin and looped-lm-scaling. See the [upstream notices](NOTICE.md) for attribution and applicable terms.

## Citation

```bibtex
@misc{shao2026foresighter,
  title  = {{Foresighter: Thinking Beyond the Next Token}},
  author = {Zihan Shao and Siyu Chen and Xuyuan Xiong and Jianliang He and Fengzhuo Zhang and Zhuoran Yang},
  year   = {2026},
  url    = {https://github.com/ZihanShao/Foresighter}
}
```
