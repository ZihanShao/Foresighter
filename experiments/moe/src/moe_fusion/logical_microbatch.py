"""Memory-bounded gradients with the published logical loss/QB grouping intact.

QB thresholds use a nonlinear histogram quantile. Averaging smaller physical
batches would change the router's next-step state. Recompute native statistics
on the ORIGINAL logical groups without AD, then stream gradients in smaller
physical groups with exact logical-label denominators. No update/data/RNG step
is added. Sonic's dropless token computation has no current-batch dependence;
QB beta is only consumed by the NEXT optimizer update.
"""
import jax
import jax.numpy as jnp
from jax.sharding import reshard
from jax.sharding import PartitionSpec as P
from moe_fusion.native.microbatch import _split, _SUMMED


def _piece(x, units, start, stop):
    """Select equal fractions of every shard's logical group, without row loss."""
    spec=jax.typeof(x).sharding.spec
    expanded=P(spec[0],spec[1],None,*spec[2:])
    y=jnp.reshape(x,(x.shape[0],x.shape[1]//units,units,*x.shape[2:]),
                  out_sharding=expanded)
    y=y[:,:,start:stop]
    return jnp.reshape(y,(x.shape[0],x.shape[1]//units*(stop-start),*x.shape[2:]),
                       out_sharding=spec)


def make(physical, logical, *, capacity_units=None):
    if physical < logical or physical % logical:
        raise ValueError('Physical groups must divide each original logical group')

    def loss_and_grads(params, batch, mp, z_loss):
        logical_batches = jax.tree.map(lambda x: _split(x, logical), batch)
        physical_batches = jax.tree.map(lambda x: _split(x, physical), batch) if capacity_units is None else None
        logical_weights = logical_batches.loss_weight.astype(jnp.float32)
        logical_tokens = logical_batches.tokens
        labels = jnp.pad(logical_tokens[:, :, 1:], ((0,0),(0,0),(0,1)))
        next_weight = jnp.pad(logical_weights[:, :, 1:], ((0,0),(0,0),(0,1)))
        future_weights = logical_weights * next_weight * (logical_tokens != params.eod_id) * (labels != params.eod_id)
        main_den = jnp.sum(logical_weights, axis=(1,2))
        future_den = jnp.sum(future_weights, axis=(1,2))
        statistic_params = mp.cast_to_compute(jax.tree.map(jax.lax.stop_gradient, params))

        def statistics(_, mb):
            _, _, routing = statistic_params.foresight(mb.tokens, mask=mb.attn_mask)
            return None, routing['qb_beta_per_layer']

        _, logical_betas = jax.lax.scan(statistics, None, logical_batches)
        beta = jnp.mean(logical_betas, axis=0)
        # Keep the large no-AD pass and the gradient passes sequential on H100.
        params, beta = jax.lax.optimization_barrier((params, beta))
        zeros = jax.tree.map(lambda p: reshard(jnp.zeros(p.shape, jnp.float32),
                            jax.typeof(p).sharding.spec), params)

        def body(parameters, accumulator, inputs):
            loss_sum, grad_sum = accumulator
            index, mb = inputs
            group = index % logical
            scale1 = 1. / jnp.maximum(main_den[group], 1.) / logical
            scale2 = 1. / jnp.maximum(future_den[group], 1.) / logical

            def objective(model):
                _, metrics = mp.cast_to_compute(model).next_token_loss(
                    mb.tokens, mb.loss_weight, mask=mb.attn_mask, reduction='sum',
                    logsumexp_weight=z_loss, return_router_metrics=True)
                metrics = dict(metrics)
                main = metrics['train/cross_entropy_loss'] * scale1
                future = metrics['train/future_cross_entropy_loss'] * scale2
                metrics['train/cross_entropy_loss'] = main
                metrics['train/future_cross_entropy_loss'] = future
                return main + model.future_lambda * future, metrics

            (loss, metrics), gradients = jax.value_and_grad(objective, has_aux=True)(parameters)
            grad_sum = jax.tree.map(lambda a,g: a + g.astype(jnp.float32), grad_sum, gradients)
            return (loss_sum + loss.astype(jnp.float32), grad_sum), metrics

        initial=(jnp.zeros((),jnp.float32),zeros)
        if capacity_units is None:
            (loss, gradients), stacked = jax.lax.scan(lambda a,i:body(params,a,i), initial,
                                                    (jnp.arange(physical),physical_batches))
            diagnostic_weights=jnp.full((physical,),1./physical)
        else:
            # Equal fractions of the global batch with a bounded differentiated
            # call (e.g.3/8=384global/48perGPU or5/16=320global/40perGPU). Each ORIGINAL
            # logical group remains intact for its denominators and QB beta.
            units,max_units=capacity_units
            if units % logical:raise ValueError('Logical grouping must divide capacity units')
            units_per_logical=units//logical
            chunks=[]
            diagnostic_weights=[]
            for begin in range(0,units_per_logical,max_units):
                end=min(begin+max_units,units_per_logical)
                chunks.append(jax.tree.map(lambda x:_piece(x,units_per_logical,begin,end),logical_batches))
                diagnostic_weights.extend([(end-begin)/units]*logical)
            def bounded(accumulator,index):
                group=index%logical
                sequenced_params,accumulator=jax.lax.optimization_barrier((params,accumulator))
                branches=[]
                for chunk in chunks:
                    def branch(acc,c=chunk):
                        mb=jax.tree.map(lambda x:x[group],c)
                        return body(sequenced_params,acc,(group,mb))
                    branches.append(branch)
                # A single loop with mutually exclusive shape branches bounds
                # scratch liveness. Separate scans can reserve both scratch
                # regions even when their gradient sums are sequenced.
                return jax.lax.switch(index//logical,branches,accumulator)
            (loss,gradients),stacked=jax.lax.scan(bounded,initial,
                jnp.arange(len(chunks)*logical))
            diagnostic_weights=jnp.asarray(diagnostic_weights,jnp.float32)
        metrics = {}
        for key,value in stacked.items():
            if key in _SUMMED or key in ('train/cross_entropy_loss','train/future_cross_entropy_loss'):
                metrics[key] = jnp.sum(value,axis=0)
            elif isinstance(value,jax.Array) and jnp.issubdtype(value.dtype,jnp.floating):
                weights=diagnostic_weights.reshape((-1,)+(1,)*(value.ndim-1))
                metrics[key] = jnp.sum(value*weights,axis=0)
            else:
                metrics[key] = jax.tree.map(lambda x:x[-1],value)
        metrics['qb_beta_per_layer'] = beta
        metrics['train/logical_microbatches'] = jnp.asarray(logical,jnp.float32)
        metrics['train/physical_microbatches'] = jnp.asarray(stacked['train/cross_entropy_loss'].shape[0],jnp.float32)
        gradients = jax.tree.map(lambda g,p:g.astype(p.dtype),gradients,params)
        return (loss,metrics),gradients

    return loss_and_grads


def install(physical, logical, *, capacity_units=None):
    import experiments.grug.moe_hero_ep.train as train
    train._loss_and_grads = make(physical,logical,capacity_units=capacity_units)
