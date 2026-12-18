"""Standard library only. Recompute key totals from reviewed lightweight records.
Run with python -B review.py. No model, robot, remote access or file writes.
"""
from pathlib import Path
import ast, hashlib, json, math, statistics as stats
ROOT = Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT / (name + '.json')).read_bytes())
def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
def count(items, key):
    return sum(x[key] for x in items)
def check():
    manifest = read('verification')
    assert manifest['station_unchanged'] and len(manifest['epochs']) == 13
    assert manifest['epochs']['15'] == manifest['base']
    assert manifest['epoch_head'] == 18 and manifest['tested']['segments'] == 3
    assert manifest['tested']['episodes'] == 0
    for key, h in manifest['sources'].items():
        assert digest(key) == h, key
        ast.parse((ROOT/key).read_text(encoding='utf8'))
    for key, h in manifest['published_evidence'].items():
        assert digest(key) == h, key
    d = read('durations')
    field = d['field']
    r = read('response')
    z = read('interventions')
    s = read('stage_audit')
    assert len(z) == len(field) == len(r['field']) == len(s['rows']) == 8
    assert count(z,'n') == 3913 and count(field,'before') == 990
    for i, (a, b, t, y, m) in enumerate(zip(field,z,r['field'],s['rows'],manifest['logs'])):
        assert i == a['i'] == b['i'] == t['index'] == y['i']
        assert a['n'] == b['n'] == t['n'] == y['n'] == m['n']
        assert b['prob_error'] == b['arm_head_width_error'] == 0
        assert sum(a['early_runs']) == b['approach']['natural']['frames']
        assert a['early_runs'] and min(a['early_runs']) >= 1
    runs = [v for a in field for v in a['early_runs']]
    assert (len(runs),sum(runs),runs.count(1)) == (17,93,7)
    assert all(v == [1,1,0] for a in field for v in a['early_if_changed'])
    assert [sum(a['early_outside'][j] for a in field) for j in range(4)] == [93,74,56,37]
    assert sum(a['early_outside'][2] > 0 for a in field) == 7
    assert sum(a['approach']['natural']['distance'] > 20 for a in z) == 6
    assert [sum(a['approach']['natural'][k] for a in z) for k in ('not_near_20','last30')] == [26,84]
    assert [sum(a['approach'][k]['frames'] for a in z) for k in ('natural','55','58','62','66')] == [93,93,92,92,92]
    assert [count(s['rows'],k) for k in ('raw_history_disagreements','stage_changes','changed_targets','changed_binary')] == [342,188,24,3]
    assert sum(v['orig']['stage0_starts'] for v in s['rows']) == 13
    assert sum(v['orig']['stage_at_ref'] == 0 for v in s['rows']) == 1
    h = read('history')
    for part in h.values():
        for model in part.values():
            for item in model.values():
                table = item['binary_table']
                assert item['n'] == sum(table) and item['invariant'] == table[0]+table[7]
    assert h['field']['chain']['all']['invariant'] == 3750
    assert h['field']['chain']['all']['hold_all'] == 91
    assert h['train']['chain']['all']['invariant'] == 20656
    assert h['val']['chain']['all']['invariant'] == 3245
    entries=read('ordering')
    reversed_log=[u for u in entries if 'reverse' in u]
    assert len(entries)==7 and len(reversed_log)==5
    for e in entries:
        y=r['field'][e['i']][e['tag']]
        assert y['chain']['qualifies'] and e['rise']==y['one']
        if 'reverse' in e:
            assert e['first']['image'] < e['reverse']['image'] == y['chain']['ms_from_usb']
            assert e['first']['decision_proxy']<e['reverse']['decision_proxy']<e['rise']
            assert abs(e['rise']-e['reverse']['decision_proxy']-e['reverse']['before_rise'])<0.001
    assert sorted(round(e['reverse']['before_rise']) for e in reversed_log)==[143,149,174,274,440]
    qual = []
    reverse = []
    shifts = []
    for tag, key in [('handle','handle'), ('block','cube')]:
        a = [x[tag] for x in r['field'][3:]]
        assert all(t['refresh'] == t['extra_writes'] == 0 for t in a)
        assert all(17 < t['start_to_write'] < 21 for t in a)
        n = int(tag == 'block')
        assert round(stats.median(t['one'] for t in a)) == (509,613)[n]
        assert round(stats.median(t['fifty'] for t in a)) == (981,913)[n]
        assert round(r['demos']['train'][tag]['metrics']['one'][3]) == (133,167)[n]
        assert d['train'][tag]['past8'] == (2,8)[n]
        assert round(stats.median(t[tag]['release_motion'] for t in s['rows'][3:]),2) == (17.98,8.09)[n]
        for i in range(3,8):
            abs_t = r['field'][i][tag]
            u = abs_t['chain']
            x = field[i][tag]
            assert x['qualified'] == u['qualifies'] == bool(z[i][key])
            assert x['one_rows'] >= 8 and x['correct_late']
            if not x['qualified']:
                shifts.append(x['hold_open_advance_ms'])
                continue
            probe = z[i][key]['probes']
            qual.append(probe)
            assert probe['as_recorded']['first_ms'] == x['active_reversal_ms']
            if x['first_reversal'] is None:
                assert x['max_all'] == 0
                continue
            assert x['first_reversal'] == [1,1,0]
            assert 0 < u['ms_from_usb'] < abs_t['one']
            assert x['active_reversal_ms'] < z[i][key]['ref_lag']
            assert 0 < x['max_early_reclose'] == x['max_all']
            v = s['rows'][i][tag]['reclose']
            assert v[2] != 55 and v[3] != 55 and v[4] > 1200
            reverse.append(v)
    assert len(qual) == 7 and len(reverse) == 5 and sum(v[2]!=v[3] for v in reverse) == 4
    assert sorted(round(t) for t in shifts) == [33,66,367]
    counts = {key:sum(row[key]['first_ms'] is not None for row in qual) for key in qual[0]}
    assert [counts[k] for k in ('as_recorded','fixed','delay_demo','delay33','step55','freeze_joints',
        'freeze_view1','freeze_view2','freeze_both_views')] == [5,5,5,4,4,5,3,6,0]
    assert all(o['as_recorded']['first_ms']==o['delay_demo']['first_ms'] for o in qual)
    print('Eight logs, 3913 windows. Early 93/990. Eligible release 7/10. Reversal 5/7.')
    print('Reversals by input condition',counts)
    features = read('features_review')
    assert max(t['max_probability_error'] for t in features) == 0
    for event, target in [('approach',[17,14,14,0]),('reclose',[5,5,3,0]),('next',[7,2,0,0])]:
        items = [a for a in features if a['event'].startswith(event)]
        assert [len(items)] + [sum(r['after_swap'][k]<0 for r in items) for k in ['wrist','change','states']] == target
    def metrics(rows):
        events = [x[k] for x in rows[3:] for k in ('handle','cube')]
        return [count(rows,'early'),count(rows,'switch')]+[count(events,k) for k in
            ('missed','lost','active','reclose','stable','retry_open','retry_close')]
    ablate = read('ablation')
    totals = {k:metrics(x) for k,x in ablate.items()}
    assert totals['original'] == [93,27,0,3,7,5,2,10,10]
    assert totals['both_l3'] == [84,11,0,6,4,3,1,10,10]
    assert totals['overhead_l3'] == [87,15,0,5,5,2,3,10,10]
    assert [sum(y[k]['held'] for y in ablate['original'][3:]) for k in ('handle','cube')] == [328,477]
    for tag, key in [('handle','handle'), ('block','cube')]:
        a = [x[key] for x in ablate['original'][3:]]
        assert count(a,'active')== (4 if tag=='handle' else 3)
        assert count(a,'reclose')== (2 if tag=='handle' else 3)
    rec = read('recovery_review')['test']
    assert rec['chain']['overall']==[82,78,75,75] and rec['chain']['complete']==[69,68,66,66]
    assert rec['parent']['overall'][:3]==[82,79,73]
    assert rec['chain']['roll_errors']==173 and rec['chain']['teacher_errors']==141
    mat=rec['chain']['intent_confusion']
    assert sum(mat[1][::2])==124 and sum(map(sum,mat))==3317
    assert sum(x['motion']['pull']['dominant'] for x in z[3:])==299
    assert sum(x['motion']['carry']['dot'] for x in z[3:])==471
    print('Full replay feature sensitivity',totals)
    push = read('push_review')
    def total(group,phase,key):
        return sum(row['motion'][phase][key] for row in push[group])
    for k, target in {'seen':(10,469,468),'other':(40,1541,613),'val':(8,263,116),
                     'test':(8,321,175),'field':(5,236,110)}.items():
        assert (len(push[k]),total(k,'stroke','n'),total(k,'stroke','modal')) == target
        assert max(v['error'] for v in push[k])<1e-5
        for episode in push[k]:
            assert episode['stats']['4']['top']==episode['motion']['stroke']['modal']
            assert episode['stats']['4']['n']==episode['motion']['stroke']['n']
        print('E15',k, target, 'macro',round(stats.mean(e['stats']['4']['top']/e['stats']['4']['n'] for e in push[k]),4))
    assert [total('field','stroke',k) for k in ['labels','oracle','prior']] == [236,236,227]
    assert [total('field','start',k) for k in ['n','modal','prior']] == [25,24,5]
    assert [sum(y['stats']['4'][k] for y in push['field'])for k in ['weighted','top2','closed']]==[93,148,236]
    assert [sum(y['stats']['4'][k] for y in push['other'][:34])for k in ['top','n']]==[584,1343]
    screen = read('screen')
    assert len(screen['val'])==13 and set(screen['val'])==set(manifest['epochs'])
    assert int(max(screen['val'],key=lambda e:screen['val'][e]['score']))==screen['selected']==40
    for group in ('val','test','field'):
        for e, tab in screen[group].items():
            a = tab['episodes']
            assert len(a)==len(push[group])
            for tag, stats4 in tab['totals'].items():
                assert [sum(z[tag][j]for z in a if tag in z)for j in range(3)]==stats4[:3]
                if e=='15':
                    key='stroke' if tag=='push' else tag
                    assert [total(group,key,u)for u in ('n','modal')]==stats4[:2]
            metric = .65*stats.mean(x['push'][2]/x['push'][0] for x in a if 'push' in x)
            metric += .35*stats.mean(x['retract'][1]/x['retract'][0] for x in a if 'retract' in x)
            assert math.isclose(metric,tab['score'],abs_tol=1e-10)
    assert screen['test']['40']['score'] < screen['test']['15']['score']
    assert screen['field']['40']['score'] > screen['field']['15']['score']
    views=read('cross_views')
    assert views['field']['thirds']==[[110,54],[72,8],[54,48]]
    assert all(manifest['done'].values())
    state=read('cross_state')
    for group, data in views.items():
        key = 'seen' if group=='train' else group
        assert data['error']<1e-4
        n,y = total(key,'stroke','n'),total(key,'stroke','modal')
        assert [n,y] == data['reference'][:2]
        assert [sum(t[i] for t in data['thirds']) for i in [0,1]]==[n,y]
        def verify_swap(counts,reps):
            for N,Y,gain,loss in counts.values():
                assert N==n*reps and Y==y*reps+gain-loss
        verify_swap(data['static'],1)
        for donor,sub in data['donors'].items():
            verify_swap(sub['counts'],sub['n_donors'])
        if key!='seen':
            z0=state[group]
            assert z0['error']<1e-4 and z0['reference']==data['reference']
            verify_swap(z0['counts'],10)
            assert z0['counts']['full']==data['donors']['seen']['counts']['state']
            print('Input swaps',group,{a:round(100*v[1]/v[0],1) for a,v in z0['counts'].items()})
    import render
    chart=render.chart()
    from html.parser import HTMLParser
    class Inspector(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack=[]
        def handle_starttag(self, tag, attrs):
            assert tag not in {'script','iframe','object','link','img','embed'}
            assert all(k not in {'src','href'} and not k.startswith('on') for k,v in attrs)
            if tag not in {'br','meta'}:
                self.stack.append(tag)
        def handle_endtag(self,tag):
            assert self.stack.pop()==tag
    inspector=Inspector()
    inspector.feed(chart)
    inspector.close()
    assert not inspector.stack
    assert chart.count('<details>')==4 and chart.count('<table>')==5
    assert chart.count('class="point bad"')==5 and chart.count('class="point open"')==7
    assert '82.9%' in chart and '94.4%' in chart
    print('OK. Offline evidence only. No live success estimate.')
if __name__=='__main__':
    check()
