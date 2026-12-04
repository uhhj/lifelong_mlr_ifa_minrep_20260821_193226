"""Run the frozen archive replays once for each committed EMA checkpoint."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def evaluate(root, work, geometry, trial):
    for step in (800, 3000, 6000, 10000, 25200):
        checkpoint = root / f'ema_{step:05d}.pt'
        while not checkpoint.is_file():
            time.sleep(30)
        for name, script in [('field', 'counterfactual.py'), ('natural', 'natural_windows.py')]:
            dest = root / f'{name}_{step:05d}.json'
            if dest.is_file():
                continue
            partial = dest.with_suffix('.partial')
            subprocess.run([sys.executable, str(root/'replay'/script), str(work),
                            str(geometry), str(trial), str(partial), str(checkpoint)], check=True)
            with partial.open() as stream:
                result = json.load(stream)
            assert len(result['sha256']) == 64
            os.replace(partial, dest)
        print(f'{step} evaluated', flush=True)


if __name__ == '__main__':
    evaluate(*(Path(x) for x in sys.argv[1:]))
