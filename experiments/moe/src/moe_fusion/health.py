"""Small metrics on actual formal gradients; no separate disposable training."""
import jax.numpy as jnp
import json
import time
import os


def install():
    import experiments.grug.moe_hero_ep.train as train
    import levanter.tracker
    original = train._loss_and_grads
    original_factory = train._make_train_step
    if getattr(original, '_moe_fusion_health', False):
        raise RuntimeError('Health instrumentation already installed')

    def observed(params, batch, mp, z_loss):
        (loss, metrics), gradients = original(params, batch, mp, z_loss)
        metrics = dict(metrics)
        metrics['train/prev_fusion/output_grad_norm'] = jnp.linalg.norm(gradients.previous_fusion.output.astype(jnp.float32))
        metrics['train/prev_fusion/gate_grad_norm'] = jnp.linalg.norm(gradients.previous_fusion.gate.astype(jnp.float32))
        metrics['train/prev_fusion/output_weight_norm'] = jnp.linalg.norm(params.previous_fusion.output.astype(jnp.float32))
        return (loss, metrics), gradients

    observed._moe_fusion_health = True
    train._loss_and_grads = observed

    # The native host loop logs an explicit router/main-CE allowlist, so new
    # scalar metrics otherwise disappear. Log them outside JIT without changing
    # the compiled result, gradients, optimizer or update count.
    def make_train_step(*args, **kwargs):
        compiled = original_factory(*args, **kwargs)
        executable = None

        def logged(state, batch):
            nonlocal executable
            if executable is None:
                start=time.time()
                executable=compiled.lower(state,batch).compile()
                memory=executable.memory_analysis()
                fields=('argument_size_in_bytes','output_size_in_bytes','alias_size_in_bytes',
                        'temp_size_in_bytes','generated_code_size_in_bytes')
                record={name:getattr(memory,name,None) for name in fields}
                record['compile_seconds']=time.time()-start
                record['estimated_program_bytes']=(record['argument_size_in_bytes']+
                    record['output_size_in_bytes']+record['temp_size_in_bytes']-
                    record['alias_size_in_bytes'])
                print('[moe-fusion] native executable memory analysis '+json.dumps(record),flush=True)
                # Reject an impossible candidate before submitting an optimizer
                # update. The controller restores the same durable state under
                # the qualified smaller execution, with no discarded update.
                if record['estimated_program_bytes']>74*(1<<30):
                    print('[moe-fusion] PROGRAM_MEMORY_REJECTED_BEFORE_UPDATE',flush=True)
                    import sys
                    sys.stdout.flush();sys.stderr.flush();os._exit(78)
            next_state, metrics, watch = executable(state, batch)
            extra = {key: value for key, value in metrics.items()
                     if key.startswith('train/prev_fusion/') or
                     key == 'train/future_cross_entropy_loss'}
            if extra:
                levanter.tracker.log(extra, step=int(next_state.step)-1)
            return next_state, metrics, watch

        return logged

    train._make_train_step = make_train_step
