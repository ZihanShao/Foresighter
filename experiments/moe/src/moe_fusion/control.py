"""Checkpoint-boundary control for this project's native training process."""
import json
import logging
import os
import sys
import time
from pathlib import Path


def install(run_directory):
    from levanter.checkpoint import Checkpointer
    directory=Path(run_directory)/'control'
    directory.mkdir(parents=True,exist_ok=True)
    request=directory/'SAVE_AND_STOP.request'
    original=Checkpointer.on_step

    def on_step(self,*,tree,step,force=False):
        if not request.exists():
            return original(self,tree=tree,step=step,force=force)
        original(self,tree=tree,step=step,force=True)
        self.wait_until_finished()
        receipt={'status':'checkpointed_for_requested_stop','step':int(step),
                 'unix':time.time(),'pid':os.getpid(),
                 'checkpoint':str(Path(self.base_path)/f'step-{int(step)}'),
                 'next_optimizer_update':int(step)+1}
        destination=directory/f'stopped_step_{int(step)}.json'
        destination.write_text(json.dumps(receipt,indent=2)+'\n')
        request.unlink()
        logging.info('Project control completed safe checkpoint/stop at update%s',step)
        logging.shutdown();sys.stdout.flush();sys.stderr.flush()
        os._exit(75)

    Checkpointer.on_step=on_step
