"""Run the frozen placement replay and compare the 50- and 74-demo spatial ODEs."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def write(name, obj):
    final = ROOT / name
    tmp = final.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(final)


def replay_args(work):
    diag = work / 'offline_diagnostics'
    return [work, work / '.b1-gate-replay.crRTKyEw', diag / 'b1-relative.fVn6b0Td',
            diag / 'b1-edge.Gpc4Li5x', diag / 'b1-fused.A2UiSgaj', diag / 'b1-layers.ym4wCvqi',
            diag / 'b1-parity.V7GV2joz', diag / 'b1_direction_sampling_20261129']


def check(work):
    args = replay_args(work)
    prior = work / 'offline_diagnostics/b1_spatial_ode_20261201/matched_seed'
    for folder, name in zip(args[1:], ['profiles.json', 'old_manifest.json', 'diag.json',
                                         'candidate.json', 'windows_regression.json', 'inputs.py', 'coverage.json']):
        assert (folder/name).is_file(), (folder, name)
    m = read(prior/'metrics.json')
    assert m['identity']['candidate_sha256'] == '7b66bb3696a5e4983260f3e1d7ccf0c85a0336f1d60878620c6c68ccc15e5825'
    assert m['swaps']['overhead']['spatial']['over_1_mm'] == 3
    old_argv = sys.argv
    try:
        sys.argv = ['compare74.py', *map(str,args)]
        sys.path.insert(0,str(args[-2]))
        import inputs as archive
        for group, n in [('regression',32),('archive',20)]:
            fixed = read(args[5]/f'windows_{group}.json')
            evaluated = read(args[6]/f'paired_{group}.json')
            records = {ep for ep, _ in archive.subjects(group)}
            assert len(records)==n and records==set(fixed)==set(evaluated)
            assert records.isdisjoint(read(ROOT/'coverage.json')['episodes'])
        key = 'B1-ode50-wrist-20261127'
        assert read(archive.live/'profiles.json')[key]['sha256']==read(args[5]/'identity_check.json')['field']
    finally:
        sys.argv = old_argv
    return prior


def feature(metrics):
    def natural(v):
        return {phase: v[phase]['versions']['spatial'] for phase in ['correction','descent']} | {
            'by_direction': {d: s['versions']['spatial'] for d, s in v['by_direction'].items()}}
    return dict(natural={g:natural(v) for g,v in metrics['natural'].items()},
                swap={v:m['spatial'] for v,m in metrics['swaps'].items()},
                wrist=metrics['wrist_height_check'], acceptance=metrics['acceptance'])


def paired_summary(prior):
    outcomes = read(ROOT/'episode_outcomes.json')
    reference = read(prior/'episode_outcomes.json')
    for section, fields in [('windows',('episode','group','frame','phase','direction','expert')),
                            ('swaps',('pair','recipient','donor','view','direction'))]:
        a, b = outcomes[section], reference[section]
        assert [[r[f] for f in fields] for r in a] == [[r[f] for f in fields] for r in b]
    before, after = read(prior/'metrics.json'), read(ROOT/'metrics.json')
    assert before['episode_counts'] == after['episode_counts']
    assert before['identity']['original_sha256'] == after['identity']['original_sha256']
    write('paired_comparison.json',dict(prior_50=feature(before),new_74=feature(after),
          training_updates=[before['identity']['optimizer_updates'],after['identity']['optimizer_updates']],
          evaluation_episodes=after['episode_counts']))


def main(work, mode):
    if mode=='check':
        check(work)
        print('REPLAY_INPUTS_OK', flush=True)
        return
    now = lambda: datetime.now(timezone.utc).isoformat()
    with (ROOT/'.eval.lock').open('a') as eval_lock:
        fcntl.flock(eval_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            prior = check(work)
            write('eval_state.json',dict(state='waiting_for_training',time=now()))
            with (ROOT/'.fit.lock').open('a') as fit_lock:
                fcntl.flock(fit_lock,fcntl.LOCK_EX)
                assert (ROOT/'run/epoch_50.pt').is_file(), 'Training exited before producing the final checkpoint'
                assert read(ROOT/'run/epochs.json')[-1]['global_step']==25200
            write('eval_state.json',dict(state='replaying',time=now()))
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
            for args in [replay_args(work), ['recompute']]:
                subprocess.run([sys.executable,'-Bu',str(ROOT/'compare74.py'),*map(str,args)],check=True,env=env)
            paired_summary(prior)
            write('eval_state.json',dict(state='complete',time=now()))
        except Exception as exc:
            write('eval_state.json',dict(state='error',error=str(exc),time=now()))
            raise


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
