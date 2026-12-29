# Dense HRM pretraining

Use the pinned [HRM-Text implementation](https://github.com/sapientinc/HRM-Text/tree/aaa948ea674fd84b7bc455c9cfb455ecfefdf914) and its accelerator environment. Set `data.path` in your selected [configuration](configs/) to a local directory. Use an absolute path when launching from a different working directory.

```bash
python experiments/dense/train.py foresighter \
  --source /path/to/HRM-Text --output runs/dense/foresighter --nproc 8
```

The launcher previews the command. Append `--execute` to start a distributed run. Choose a new output directory for each model.

| Variant | Cycle and KV behavior | Width | KV banks |
| --- | --- | ---: | ---: |
| `hrm` | Two cycles, truncated backpropagation | 1,536 | 126 |
| `shared_kv` | Cycles 3 and 4 read the histories of 1 and 2 | 1,536 | 126 |
| `hrm2` | Four cycles with independent histories | 1,536 | 252 |
| `foresighter` | Two shared-backbone passes and a three-layer refiner applied twice | 1,440 | 132 |

The last three models use full backpropagation. [Dense Foresighter](src/hrm_text_tf/official/lookahead.py) selects a vocabulary-wide top 128. Its refiner shares weights between repeats and adds six KV banks. The output head reads the refined state directly. [Shared KV](src/hrm_text_tf/official/kv_reuse.py) implements the four-cycle memory control.

Run `python scripts/resources.py` from the repository root. At fixed context length, batch size and precision, the persistent attention KV ratio to HRM² is $(1440 \times 132)/(1536 \times 252)$. The analytic FLOP model counts matrix multiplications at a 4,096-token prefix. It excludes prefill, selection, normalization and other elementwise operations. Peak memory and latency require separate measurements.
