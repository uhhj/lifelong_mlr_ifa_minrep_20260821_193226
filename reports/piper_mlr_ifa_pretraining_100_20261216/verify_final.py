"""Read-only audit of the completed PiPER run. Never exports tensors or sample payloads."""
from pathlib import Path
import hashlib
import json
import math
import sys

import torch


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(4 << 20), b''):
            h.update(part)
    return h.hexdigest()


def verify(root):
    def read(name):
        return json.loads((root / name).read_bytes())

    def load(name):
        return torch.load(root / name, map_location='cpu', weights_only=True, mmap=True)

    cfg, idx = read('run_config.json'), read('index.json')
    done, history = read('finished.json'), read('history.json')
    assert done == read('progress.json') and done['phase'] == 'complete'
    assert len(history) == done['epochs'] == cfg['train']['n_epochs'] == 100
    assert done['updates'] == cfg['total_steps'] == 269600
    assert done['final_epoch_index'] == 99 and cfg['steps_per_epoch'] == 2696
    assert cfg['train']['batch_size'] == 10 and idx['unique_episodes'] == 198
    assert digest(root / 'windows.npz') == idx['index_sha'] == cfg['index_sha']
    assert digest(root / 'inputs.json') == cfg['source_pins']
    assert digest(root / 'clip_base_sha256.json') == cfg['clip_sha']
    assert all(digest(root / k) == v for k, v in cfg['implementation'].items())
    runtime = read('active_runtime.json')
    assert digest(root / runtime['runtime']) == runtime['sha']
    counts = [idx['splits'][k]['train']['windows'] for k in cfg['input']['names']]
    assert counts == [9237, 8499, 9222]
    seen = {}
    starts = []
    for path in sorted(root.glob('mlr100*.log')):
        batches = []
        with path.open() as stream:
            for line in stream:
                if not line.startswith('{"time":'):
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get('phase') != 'train':
                    continue
                assert math.isfinite(r['nll']) and math.isfinite(r['grad'])
                assert r['updates'] == (r['epoch'] - 1) * 2696 + r['step']
                if r['step'] == 2696:
                    assert r['examples'] == counts
                    seen[r['epoch']] = r['nll']
                batches.append(r)
        if batches:
            starts.append((batches[0]['time'], batches[0]['updates'] - 1))
    assert len(seen) == 100
    for i, row in enumerate(history):
        assert row['epoch'] == i + 1 and row['index'] == i
        assert row['updates'] == (i + 1) * 2696 and row['nll'] == seen[i+1]
    assert digest(root / 'ep099.pt') == done['final_sha']
    saved = sorted(int(p.stem[2:]) for p in root.glob('ep[0-9][0-9][0-9].pt') if p.stat().st_size)
    assert saved == list(range(0, 100, 3))
    final, resume = load('ep099.pt'), load('resume.pt')
    assert resume['cfg'] == final['cfg'] == cfg
    assert final['updates'] == done['updates'] and final['epoch_index'] == 99
    assert resume['epoch_index'] == 100 and resume['offset'] == 0 and resume['history'] == history
    assert resume['seen'] == [0, 0, 0] and resume['sumloss'] == 0
    assert resume['scheduler']['last_epoch'] == 269600
    assert all(x == 0 for x in resume['scheduler']['_last_lr'])
    assert 'rng' in resume and 'device_rng' in resume
    assert all(t.numel() > 0 for t in (resume['rng'], resume['device_rng']))
    params = final['params']
    assert params and set(params) == set(resume['params'])
    assert all(torch.isfinite(v).all() and torch.equal(v, resume['params'][k]) for k,v in params.items())
    state = resume['optimizer']['state']
    assert state and all(torch.isfinite(v).all() for data in state.values()
                         for v in data.values() if torch.is_tensor(v))
    assert max(int(x['step']) for x in state.values()) == done['updates']
    records, max_mem, sm, board, last_hour = 0, 0, 0, 0, []
    for path in sorted(root.glob('gpu_*.jsonl')):
        with path.open() as stream:
            for line in stream:
                if not line.endswith('}\n'):
                    continue
                v = json.loads(line)
                if v.get('phase') != 'train':
                    continue
                records += 1
                max_mem = max(max_mem, v['used_mib'])
                sm += v['sm']
                board += v['gpu']
                if v['pid'] == runtime['pid']:
                    last_hour.append(v['sm'])
    # The sampler normally logs one entry about every 1.06 s.
    assert records and max_mem < 24576 * 0.9
    return dict(finished=done, first_log=min(starts)[0],
                initial_or_resumed_steps=[s for _,s in sorted(starts)],
                saved_epochs_1_based=[i+1 for i in saved], trainable_elements=sum(v.numel() for v in params.values()),
                verified_optimizer_entries=len(state), parameter_tensors=len(params), parameters_finite_equal=True,
                optimizer_finite=True, scheduler_step=resume['scheduler']['last_epoch'],
                next_lr=resume['scheduler']['_last_lr'], resume_sha256=digest(root/'resume.pt'),
                runtime_sha256=runtime['sha'], history_sha256=digest(root/'history.json'),
                per_epoch_samples=counts, checked_epoch_end_records=len(seen),
                gpu_samples=records, sampled_peak_process_mib=max_mem,
                sampled_process_sm_pct=round(sm/records,2), sampled_board_pct=round(board/records,2),
                last_3000_process_sm_pct=round(sum(last_hour[-3000:])/len(last_hour[-3000:]),2),
                epochs=[[e['epoch'],e['updates'],e['nll'],e['lr']] for e in history])


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])), allow_nan=False))
