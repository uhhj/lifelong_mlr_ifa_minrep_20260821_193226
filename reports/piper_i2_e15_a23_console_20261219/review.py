"""Independent read-only audit. Only Python standard library and the previous evidence are used."""
import json
import hashlib
import math
from pathlib import Path

D = Path(__file__).resolve().parent
EARLIER = D.parent / 'piper_i2_e15_ready_20261218'
if not EARLIER.exists():
    EARLIER = D.parent / 'e15_ready'


def data(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def review():
    assert __debug__
    report = data(D / 'deployment.json')
    original = data(EARLIER / 'endtoend_A23.json')
    package = EARLIER / 'packaging'
    old = data(package / 'handoff.json')
    menu = data(package / 'menu.json')
    preview = data(package / 'validation_preview.json')
    assert sha(package / 'handoff.json') == report['delivery'] == menu['manifest']
    assert sha(package / 'validation_preview.json') == menu['preview']
    assert report['identity'] == menu['candidate_profile']
    assert report['version'] == menu['final_version']
    assert report['profile'] == old['profile'] == menu['profile']
    assert report['state'] == 'installed' and report['window_visible']
    assert not report['real_time_preview'] and report['hardware_commands'] == 0
    assert report['transport'] == 'Pika USB 0x17'
    assert report['mm'] == [5,30,55] and report['duration'] == 30
    assert report['arm_sha'] == old['model'] and report['head_sha'] == old['readout']
    assert report['loader_patch'] == old['files']['runner.patch']
    registry = report['registry']
    assert registry['count'] == 43 and registry['preserved'] == 42
    assert registry['old_records_equal'] and registry['backup_checked']
    for f,h in registry['previous'].items():
        assert h == old['station'][f]
    proof = 'verified-' + report['profile'] + '.json'
    assert registry['changed_files'] == ['ready_predictor.py',proof,'runner.py','profiles.json']
    assert registry['hashes']['ready_predictor.py'] == sha(EARLIER / 'ready_predictor.py')
    assert registry['hashes'][proof] == old['files'][proof]
    assert registry['desktop'] == menu['console_sources']['desktop.py']
    panel = report['selection']
    assert panel['count'] == registry['count'] and panel['mode'] == 'idle'
    assert panel['selected'] == report['profile'] and not panel['linked']
    assert panel['preview_available'] and panel['verified'] and not panel['hardware_commands']
    assert len({x['version'] for x in panel['choices']}) == 4
    assert panel['choices'][-1]['version'] == report['version']
    assert all(x['verified'] for x in panel['choices'])
    for name,h in report['files'].items():
        assert sha(D / name) == h
        compile((D / name).read_text(encoding='utf-8'), name, 'exec')
    for label,count in [('staged',3408),('installed',3913)]:
        r = report[label]
        assert r['profile'] == report['profile']
        assert r['hardware_commands'] == 0 and r['hashes'] == registry['hashes']
        assert (r['epoch'],r['model'],r['arm_epoch'],r['duration']) == (13,'A23',15,30)
        assert r['n'] == count == sum(t['n'] for t in r['windows']) and len(r['windows']) == 8
        assert r['pipeline']['cameras'] == 2 and r['pipeline']['frames'] == 8
        assert r['mock_targets'] == [55,5,55,30,55] and r['decoded_mm'] == original['packet']
        assert all(abs(x-y) < .021 for x,y in zip(r['mock_targets'],r['decoded_mm']))
        assert r['source'] == sha(D / 'preview_a23.py')
        times = r['ms_p50_p95_p99_max']
        assert all(math.isfinite(x) and x > 0 for x in times) and times == sorted(times)
        print(label, r['n'], 'latency ms p50, p95, p99, max', times)
    q = report['staged']
    assert q['targets'] == preview['compare']['intent_hash'] and q['windows'] == preview['windows']
    final = report['installed']
    assert len(original['measurements']) == 8
    for new,ref in zip(final['windows'],original['measurements']):
        assert new['i'] == ref['index'] and new['n'] == ref['n']
        assert new['axes'] == ref['arm_hash'] and new['targets'] == ref['intents']
        assert sum(new['counts']) == new['n']
        if new['i'] >= 3:
            assert new['changes'] == [55,5,55,30,55,5]
    assert final['totals'] == [sum(x['counts'][i] for x in final['windows']) for i in range(3)]
    print('PASS. Read-only replay totals at 5/30/55 mm', final['totals'])
    print('No live preview or hardware action by installer. Distinct selection',panel['selected'])

    later = data(D / 'site_timeline.json')
    repeat = data(D / 'site_offline.json')
    assert later['profile'] == report['profile'] == repeat['profile']
    assert later['source'] == sha(D / 'preview_timeline.py')
    assert repeat['source'] == sha(D / 'preview_recheck.py')
    assert later['log'] == repeat['raw_sha'] and later['inputs'] == repeat['input_sha']
    assert later['preview_only'] and later['outcome'] == 'preview' and repeat['mode'] == 'offline'
    assert later['events'] == dict(preview=1, prediction=193, start_clicked=3, start_confirmed=3,
                                   start_rejected=3, end=1)
    assert later['targets'] == [0,0,193] and later['partial'] == [5,6,7]
    assert later['window_count'] == 196 and later['full_predictions'] == repeat['windows'] == 193
    assert later['packet_writes'] == repeat['hardware_commands'] == 0
    assert all(repeat[x] == 0 for x in ('arm_max_rad','arm_unequal','component_changes','jaw_changes'))
    assert sum(repeat['new_pairs'].values()) == 193
    assert later['frame_to_prediction'][1] == repeat['recorded_observation_to_prediction_ms'][1]
    events = later['attempts']
    assert [x['arrived_before_deadline'] for x in events] == [False,False,True]
    for trial in events:
        parts = sum(trial[x] for x in ('first_image_ms','image_to_prediction_ms','prediction_to_receiver_ms'))
        assert abs(parts-trial['arrival_ms']) < .00021 and trial['reject_ms'] >= 150
        assert (trial['arrival_ms'] < 150) == trial['arrived_before_deadline']
    print('PASS. Subsequent site preview, 193 full windows, 3 timeouts, 0 executions.')
    update = D / 'latency' / 'review_latency.py'
    if update.is_file():
        import runpy
        runpy.run_path(str(update),run_name='__main__')


if __name__ == '__main__':
    review()
