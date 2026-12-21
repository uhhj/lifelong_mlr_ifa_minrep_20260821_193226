"""Recompute published outcomes and metrics from reviewed aggregates without device or network access."""
from pathlib import Path
import hashlib
import json
import math
from statistics import mean

D = Path(__file__).resolve().parent

def load(name):
    return json.loads((D / (name + '.json')).read_bytes())

def keyed(name):
    return {int(k): v for k, v in load(name).items()}

def same(a, b, tol=0.00001):
    assert abs(a-b) < tol, (a, b)

manifest = load('sources')
assert set(manifest) == {p.name for p in D.iterdir() if p.is_file() and p.name != 'sources.json'}
for name, digest in manifest.items():
    assert hashlib.sha256((D / name).read_bytes()).hexdigest() == digest
e, v, j, r, x, o = map(keyed, ['episodes', 'visual', 'jitter', 'release', 'cross', 'outcomes'])
a, z = load('incremental'), load('diagnosis')
runs = list(range(1, 13))
old = [13, 14]
full = [i for i in runs if e[i]['t'] >= 30]
assert full == [1, 3, 4, 10]
assert len(a['log_counts']) == 13 and sum(n for _, n, _ in a['log_counts']) == 12
assert [n for _, k, n in a['log_counts'] if k] == [e[i]['n'] for i in runs]
assert sum(e[i]['n'] for i in runs) == 5018
assert [e[i]['sig'][0] for i in range(1,16)] == a['main_logs']
assert all(e[i]['frames_valid'] and e[i]['stop'] and e[i]['p5']['errors'] == 0 for i in runs)
assert all(e[i]['role'] == e[1]['role'] and e[i]['n'] == sum(e[i]['phases'].values()) for i in runs)
assert max(z['start_span']) < .17
for i in runs:
    assert set(v[i]['cameras']) == {'external','wrist'}
    assert all(not any(q[k] for k in ['jumps','gaps','missing']) for q in v[i]['cameras'].values())
    assert all(not m and not err and dt < .46 for m,err,dt in x[i]['matches_by_pair'])
    assert max(map(abs,v[i]['overhead'][:2])) <= 1
    assert x[i]['cmd_count'] == 0
    assert a['windows'][i-1][1] == e[i]['n']
    assert e[i]['before5'] == (i not in full)
    assert (i in full) == o[i]['placed'] == any(c[2] == 30 for c in e[i]['changes'])
    assert o[i]['last_index'] == e[i]['n']-1
assert [i for i in runs if o[i]['end_panel'] == 'near_start'] == [3,4,10]
assert sorted(i for i in runs if e[i]['end'] == '现场结束执行') == [2,5,7,8,11,12]
assert [i for i in runs if not e[i]['changes']] == [6,9,11,12]
for i,count in [(2,4),(5,3),(7,3)]:
    assert sum(a[2] == 5 for a in e[i]['changes']) == count
    assert v[i]['handle'][0] <= -60 and v[i]['tray'][0] <= -64
    assert e[i]['first_final_width'] < 6
assert e[8]['enter'] == 234 and x[8]['predictor_enter_s'] > 8.81
for i,dy in [(1,22),(3,1),(4,0),(10,-1),(15,3)]:
    assert all(q[1] == dy for q in v[i]['end_panel'])
    assert r[i]['free'] == o[i]['detached_key']
    same((r[i]['actual_rise'] - r[i]['free_s'])*1000, r[i]['rise_margin_ms'], .002)
    assert 0 < r[i]['delay_1_5'] < r[i]['to50'] < r[i]['actual_rise']
    if i in full:
        assert r[i]['rise_margin_ms'] > 150 and x[i]['local_margin_ms'] > 128
        # At index 625 of trial 1 the pre-send reading already exceeds 50 mm.
        assert r[i]['width50'] <= r[i]['request'] + r[i]['close_interval']
        assert r[i]['to50'] < r[i]['first_close_after']
        assert (r[i]['width50'] == r[i]['request'] + r[i]['close_interval']) == (i==1)
        assert 10 < e[i]['first_final_width'] < 15
        same(r[i]['remaining_push'], 30-r[i]['write']-x[i]['final_release_requests_s'][-1])
assert r[1]['remaining_push'] < 2.65 and min(r[i]['remaining_push'] for i in full[1:]) > 4.3
assert r[10]['peak_xy'] > 8.97 and r[10]['delay_1_5'] > 2.26
assert all(r[i]['to50'] is None and r[i]['delay_1_5'] is None for i in old)
for i in full + old:
    for tag,stage in [('handle','approach'), ('grasp','grasp'), ('carry','lift'), ('place','drop')]:
        spec = j[i][stage]['feedback']
        same(spec['total'], math.hypot(*spec['joints']))
        same(spec['total'], x[i]['spectrum'][tag][1])
for stage in ['grasp','carry','place']:
    for k in range(3):
        assert mean(x[i]['spectrum'][stage][k] for i in full) < mean(x[i]['spectrum'][stage][k] for i in old)
def stats(indices):
    return [mean(j[i][stage]['feedback']['total'] for i in indices) for stage in ['pull','reach','grasp','lift','drop']]
u, w = stats(old), stats(full)
diff = [round(100*(1-b/c)) for b,c in zip(w,u)]
assert diff[1:] == [70,86,64,67] and diff[0] < 0
same(mean(x[i]['pregrasp_jitter'] for i in runs), .11451)
assert [round(mean(r[i]['prior_dist'] for i in t),1)for t in (old,full)] == [65.0,9.9]
assert [round(mean(v[i]['rim']['rms_band_px'] for i in t),2)for t in (old,full)] == [12.4,.87]
assert [i for i in runs if e[i]['p5']['before_fault']] == [6,9]
for i,n in [(6,211),(9,400)]:
    p,d,f = e[i]['p5'],z['drives'][str(i)],z['statusA'][str(i)]
    same(abs(p['pre_command']-p['measured']), p['tracking'])
    assert p['max_step'] >= 5.5 and p['interval_ms'] < 5.2
    assert abs(p['pre_command']-p['unsent']) < .5
    assert d['goal5'] == 55 and d['status'] == [64,164]
    assert d['cmd_down'] >= 24 and d['window_n'] == 27 and x[i]['sustained_high_s'] > 2
    assert f['a4'] == n and f['others'] == {'0x265':n}
    assert f['first_ms'] >= 0 and f['transitions'][1][1] == '0xa4'
q=z['observation']
assert q['raw_mm'] < -17 and q['reproduced'] == e[1]['n'] and q['max_error'] == 0
assert q['prefix'] == 625 and q['cmd625'] == [5,55] and q['real_min_width'] > 50
assert q['old'][1:] == [[k,g]for k,t,g in e[1]['changes']] and q['held'][-1] == [645,5]
assert sum(c[2] for c in a['windows']) == 1 and a['windows'][0][2] == 1
assert a['unchanged'] and a['matched_files'] == 209 and a['live_match']
assert a['registry']['arm'] != a['base15'] and a['registry']['place'] == 'quiet2100_eight.pt'
assert [a[k] for k in ('old','demos','epochs','ifa_nonzero','kept')] == [0,10,100,0,2284]
assert a['counts'] == [0,0,0,4567] and not a['prior']
assert [a['quiet_split'][t]['episodes']for t in ['train','val','test']] == [50,8,8]
old_mae = [round(mean(a['metrics'][str(k)][task]['mae'] for task in ('B1','I1','B3')),3) for k in (0,1,15,100)]
assert old_mae == [.520,.719,.900,.948]
print('12 executions, 5018 matched sends, placed 4, visually closed 3, J5 stops 2. Grasp/lift/drop RMS reductions (%)',diff[2:], 'old-task MAE',old_mae)
