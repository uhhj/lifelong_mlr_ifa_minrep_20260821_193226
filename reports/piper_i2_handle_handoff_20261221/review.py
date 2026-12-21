"""Verify the published episode outcomes with the Python standard library only."""
from pathlib import Path
import hashlib, json, math, statistics, ast
root = Path(__file__).resolve().parent

def read(name):
    return json.loads((root / (name + '.json')).read_bytes())

def sha(file):
    return hashlib.sha256((root / file).read_bytes()).hexdigest()

def main():
    res = read('result')
    active = read('candidate')
    zero = read('single_sensor')
    obs = read('incident')
    sim = read('offline_trace')
    ix = read('index')
    spec = read('motion_lock')
    time_lock = read('pair_lock')
    board = read('motion_board')['scores']
    rank = read('leaderboard')
    assert res['mode'] == 'offline' and not (res['installed'] or active['installed'] or zero['installed'])
    assert res['hardware_commands'] == zero['writes'] == sim['real_writes'] == 0
    assert active['status'] == 'offline_only' and active['natural'] is True
    assert sha('result.json') == active['source'] == zero['parent']
    assert len(res['code']) == 27
    listing = {**res['code'], 'supplement/single_sensor.py': zero['source']}
    for name, digest in listing.items():
        p = root / name
        assert p.is_file() and p.resolve().is_relative_to(root) and sha(name) == digest
        ast.parse(p.read_text(encoding='utf-8'))
    assert res['unchanged_files'] == 205
    assert res['verified'] == active['frozen'] == spec['settings'] == time_lock['settings']
    assert all(ix[k] == v for k,v in res['verified'].items())
    assert ix['config'] == [5,30,55,30,'pika_usb17'] and len(ix['parents']) == 9
    assert ix['station'] == obs['station'] == sim['station'] == zero['station']
    assert ix['field_used_in_fit'] is False
    splits = [ix['train'], ix['val'], read('index_test')]
    assert [x['episodes'] for x in splits] == [50,8,8]
    assert all(s['valid'] + s['masked'] == s['windows'] for s in splits)
    assert [s['release_index_exact'] for s in splits] == [49,8,8]
    smoke = read('fit_smoke')
    assert smoke['training_episodes'] == 50 and smoke['points'][0]['step'] == 12
    assert all(math.isfinite(w) for w in smoke['points'][0]['loss'])
    assert obs['model_windows'] == 43 and obs['host_position_writes'] == 1
    assert obs['requested_mm'] == 55 and abs(obs['reconstructed_mm'] - 55) < 0.02
    assert obs['interval_gt75'] == 141 and obs['observed_range_mm'][1] > 100 and obs['stop_reply']
    assert obs['falling_steps'] == 0 and sum(obs['historical_counts'].values()) == obs['records'] == 56
    assert sim['scenarios'] == 96 and sim['unique_outputs'] == 1
    assert sim['decoded_mm'] == obs['reconstructed_mm'] and sim['historical_wire_capture'] is False
    for name in ('selection','path_scores','pair_board','stable_board'):
        row = rank[name]
        assert min(row['values'], key=lambda k:(row['values'][k],k)) == row['name']
    assert rank['stable_board']['name'] == 'pair'
    assert rank['pair_board']['name'] == time_lock['model'] == res['intent'] == 'cal1'
    assert rank['pair_board']['source'] == time_lock['validation']
    assert rank['calibration']['sha'] == time_lock['sha'] == spec['parent'] == res['intent_sha']
    k = min(board,key=lambda n:board[n]['val']['cost'])
    assert k == spec['model'] == res['chosen'] == 'move3' and active['file'] == k+'.pt'
    assert board[k]['step'] == 1000 and board[k]['n'] == 640
    assert sha('motion_board.json') == spec['validation'] == res['validation_sha']
    assert board[k]['sha'] == spec['sha'] == res['weights'] == active['weights']
    assert rank['opening']['usable'] == 39 and rank['opening']['match'] == 983
    times = read('pair_checks')
    keep = read('motion_retention')
    late = 0
    for split, expected in [('val',(4.375,2.25)), ('test',(4.625,1.25))]:
        a = times[split]
        k = keep[split]['episodes']
        w = res['check'][split]
        assert len(k) == len(a['rows']) == 8
        errors = tuple(statistics.mean(abs(z[f]) for z in a['rows']) for f in ('baseline','f'))
        assert errors == expected == (w['old_frames'], w['new_frames'])
        assert w['before_ms'] > w['after_ms'] > 0
        assert statistics.mean(abs(z['proxy_error']) for z in a['rows']) == w['exit_frames']
        assert a['counts']['exit_before_response'] == a['counts']['empty_early'] == a['empty4'] == 0
        assert a['counts']['fixed10_can_release'] == a['counts']['fixed14_can_release'] == 8
        assert a['counts']['fixed10_wrong_partial'] == a['counts']['fixed14_wrong_partial'] == 0
        assert sum(z['after_grip_disagreements'] for z in k) == w['grip_diff'] == 0
        assert max(z['after_peak_joint_rad'] for z in k) == w['max_rad'] < 0.00016
        assert sum(z['after_frames'] for z in k) == w['windows']
        for z,t in zip(k, a['rows']):
            assert z['intent_frame'] == t['f']
            assert all(z['original'][field] == z['candidate'][field] for field in ('pick','place','events'))
        late += w['windows']
    assert late == 3370
    assert times['test']['sensitivity']['miss'] == 4 and times['test']['sensitivity']['n'] == 48
    assert res['test_motion']['candidate']['n'] == 104
    assert res['test_motion']['candidate']['motion'] < res['test_motion']['parent']['motion']
    rows = res['field']
    one,two,three,ref = rows
    assert [x['n'] for x in rows] == [43,880,899,704]
    assert sum(x['n'] for x in rows) == res['windows'] == 2526
    assert sum(x['prefix'] for x in rows) == 961
    assert sum(x['baseline_log_n'] for x in rows) == res['baseline_reproduced'] == 1822
    for x in rows[:3]:
        assert x['baseline_log_n'] == x['n'] and x['max_rad'] == x['max_logit'] == 0
        assert x['base'] == x['raw']
    for x in rows:
        assert x['byte_equal_head_count'] == x['prefix']
        assert all(a[-1] in (5,30,55) for a in x['new'])
        if x['base_motion']:
            assert x['predicted_motion']['mean'] < x['base_motion']['mean']
    assert one['base'] == one['new'] == [[0,0.0448,55]]
    assert round(two['base'][2][1] - two['new'][2][1],4) == 9.5349
    assert two['new'][2][1] == two['release'][0]['sec'] == 9.1716
    assert two['old_pick_at_mm'] < 10 and two['transfer'][0]['observed'] > 34
    assert three['base'] == three['new'][:-1] and three['new'][-1] == [431,14.4073,55]
    assert not three['transfer'] and three['after_pick'] is None
    assert ref['raw'][2][1] == 7.1345 and ref['base'] == ref['new'] and ref['base'][2][1] == 7.2015
    assert ref['transfer'][0]['idx'] - ref['prefix'] == 17 and ref['overlap_rad'] == 0
    response = read('motion_response')
    assert response['model'] == res['weights'] and len(response['experiments']) == 6
    assert {(s['episode'],s['feedback']) for s in response['experiments']} == {
        (i,k) for i in [2,3] for k in ('M7','field2','unchanged')}
    for e in response['experiments']:
        assert e['early_pick'] == e['prior_grasp_count'] == e['prefix'] == 0
        if e['feedback'] == 'unchanged':
            assert e['to_pick'] is None
        else:
            assert e['first_change'] < e['to_pick'] < e['over_50']
    sens = read('pair_sensitivity')
    assert sens['locked'] == time_lock['sha']
    assert sens['field'][1]['cases']['travel_-2']['first'] is None
    assert zero['mm'][0] == zero['mm'][2] == zero['measured_at_send'] and zero['mm'][1] == 0
    assert zero['n']['affected'] == 4 and len(zero['reports']) == 2
    for rep, label in zip(zero['reports'], ('base','new')):
        assert rep['prefix_error'] == 0 and rep['replaced'] == 7 and rep['differences'] == [735,736]
        assert rep['events'] == [e for e in two[label] if e[0] not in (735,737)]
    print('PASS 50/8/8 | 2526 paired windows | 1822 reproduced | 3370 later jaw comparisons | 6 response tests | 2 sensor replays | offline only')

if __name__ == '__main__':
    main()
