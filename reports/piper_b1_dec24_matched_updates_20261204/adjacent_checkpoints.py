"""Evaluate two neighboring EMAs so local stability can be measured near epochs 50 and 126."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch


def capture(root, work, geometry, trial):
    reference=torch.load(root/'ema_00800.pt',map_location='cpu',weights_only=True)
    stats,config=reference['stats'],reference['config']
    del reference
    ids=json.loads((root/'training_selection.json').read_bytes())['ids']
    for step in (9600,24800):
        checkpoint=root/f'ema_{step:05d}.pt'
        while not checkpoint.exists():
            progress=json.loads((root/'progress.json').read_bytes())['step']
            if progress<step:
                time.sleep(30)
                continue
            saved=torch.load(root/'resume.pt',map_location='cpu',weights_only=True)
            epoch=saved['epoch']
            if saved['step']>step:
                raise RuntimeError(f'Missed requested checkpoint {step}')
            if saved['step']<step:
                del saved
                time.sleep(5)
                continue
            assert saved['ids']==ids and saved['config']==config and epoch*200==step
            torch.save(dict(ema=saved['ema'],stats=stats,config=config,epoch=epoch,step=step),
                       checkpoint.with_suffix('.partial'))
            os.replace(checkpoint.with_suffix('.partial'),checkpoint)
            del saved
        for name,script in [('field','counterfactual.py'),('natural','natural_windows.py')]:
            dest=root/f'{name}_{step:05d}.json'
            if dest.is_file():
                continue
            partial=dest.with_suffix('.partial')
            subprocess.run([sys.executable,str(root/'replay'/script),str(work),str(geometry),
                            str(trial),str(partial),str(checkpoint)],check=True)
            os.replace(partial,dest)
        print(f'{step} evaluated',flush=True)


if __name__=='__main__':
    capture(*(Path(x) for x in sys.argv[1:]))
