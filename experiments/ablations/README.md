# Ablations

The [Qwen draft](../../src/foresighter/qwen/qwen_foresight.py) and [MoE model](../moe/src/moe_fusion/native/foresight_model.py) separate the number of candidates within a mixture from the number of forecast streams. The main model uses 128 candidates in one soft mixture.

[Dense loss settings](../dense/configs/foresighter.yaml) give the draft loss zero weight and the forecast loss weight 0.2. The final next-token objective also supplies a gradient to the soft mixture.

The native MoE trainer supports `pre_refiner` and `post_refiner` for the previous forecast. The main launcher selects the latter. The smaller ablation training runs have no dedicated launchers in this release.
