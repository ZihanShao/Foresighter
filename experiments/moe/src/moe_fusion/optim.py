"""Keep native optimization for every base leaf; allow the new zero Wo to learn.

MuonH preserves its initialization's Frobenius norm. A zero-initialized matrix
therefore cannot move under MuonH, despite a nonzero gradient. Route ONLY the
new previous_fusion.output leaf to the already-existing native Adam branch.
"""
import equinox as eqx


def install():
    from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
    original = GrugMoeMuonHConfig.create_mask
    if getattr(original, '_previous_pseudo_zero_output', False):
        raise RuntimeError('Previous-pseudo optimizer rule already installed')

    def create_mask(self, params):
        mask = original(self, params)
        if getattr(params, 'previous_fusion', None) is not None:
            mask = eqx.tree_at(lambda m: m.previous_fusion.output, mask, 'adam')
        return mask

    create_mask._previous_pseudo_zero_output = True
    create_mask._original = original
    GrugMoeMuonHConfig.create_mask = create_mask
