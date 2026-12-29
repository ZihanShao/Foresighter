# Forecast interventions

The [PyTorch functions](../src/foresighter/interventions.py) implement draft truncation, alternative-token swaps and edits of the forecast state. The [JAX helpers](../experiments/moe/src/moe_fusion/interventions.py) support localized changes to the MoE readout.

- To test the current forecast, replace $u_t$ and recompute refinement.
- To test the previous forecast, preserve the refined state and observed embedding. Swap the aligned residual input before normalization, after the one-position shift.
- For joint swaps, apply both replacements at the same recipient position. Measure the interaction by subtracting both individual accuracy drops from the joint drop.

Use the same recipient positions in every condition. A replacement with the original value must leave the output unchanged. [CPU tests](../tests/test_models.py) check this property and document boundaries. The helpers expect a model and caller-supplied activations.
