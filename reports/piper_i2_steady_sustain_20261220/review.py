"""Recompute paired counts and decisions from public episode records. Standard library only."""
import hashlib,json,math,ast,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/(name+'.json')).read_bytes())
def sequence(events,n):
    assert events[0]==[0,55] and len({a for a,g in events})==len(events)
    assert all(0<=a<n and g in [5,30,55] for a,g in events)
    assert sorted(events)==events
    return [g for (a,g),(b,_)in zip(events,events[1:]+[[n,0]])for _ in range(a,b)]
def first(w):return w.index(5)if 5 in w else None
def check():
    e=read('evidence');tr=read('training');m=read('motion');s=read('sensitivity')
    for p in ROOT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    if (ROOT/'manifest.json').is_file():
        meta=read('manifest')
        for key,h in meta['files'].items():
            assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==h,key
    assert e['station_changes']==e['hardware_commands']==0
    assert (e['meta']['station'],e['meta']['shared_non_head'])==(199,76)
    assert e['goals']==[5,30,55] and e['transport']=='pika_usb17' and e['duration']==30
    assert len(tr['runs'])==9
    assert all(j['updates']==2430 and j['batch']==256 and j['steps']==j['epoch']*81 for j in tr['runs'])
    assert sum(j['updates'] for j in tr['runs'])==tr['step_count']==21870
    for k,n in zip(['train','val','test'],[50,8,8]):
        a=tr['splits'][k];assert a['episodes']==n and a['valid']+a['masked']==a['windows']
    paired=[j for j in tr['runs'] if j['group']!='initial']
    choice=min(paired,key=lambda v:(v['cost'],v['steps']))
    assert choice['hash']==e['candidate']['sha'] and (choice['name'],choice['epoch'])==('retain',15)
    assert tr['synth_count']==[16800,16800]
    for split in ['val','test']:
        row=tr['demos'][split]
        for k in ['A23','focus','retain']:
            v=row[k]
            assert v['early']==sum(x is not None and x<0 for x in v['first'])
            assert v['first12']==sum(x is not None and 0<=x<12 for x in v['first'])
            assert v['valid']==tr['splits'][split]['valid']
            assert v['kept']<=v['opportunity'] and v['full']<=8
            assert len(row['stress'][k])==len(row['stress']['groups'])==13
    assert [tr['demos'][k]['retain']['full']for k in ['val','test']]==[8,6]
    test=tr['demos']['test']
    assert (test['A23']['kept'],test['retain']['kept'],test['retain']['opportunity'])==(68,71,82)
    assert sum(test['stress']['retain'][7:11])==3 and sum(test['stress']['A23'][7:11])==1385
    assert len(e['cases'])==len(m['cases'])==len(e['export'])==8
    assert len(set(r['log']for r in e['cases']))==len(set(r['inputs']for r in e['cases']))==8
    assert sum(a['n']for a in e['cases'])==e['windows']==2161
    mismatch=0
    for i,(r,h,z) in enumerate(zip(e['cases'],m['cases'],e['export'])):
        assert r['index']==h['i']==i and r['n']==z['n']
        assert z['arm_diff']==z['goal_diff']==z['single_export_error']==0
        a,b,c=[sequence(r[k],r['n'])for k in ('executed','old','new')]
        if i!=7:assert a==b
        if i in [0,1]:assert set(c)=={55}
        if i==7:assert b==c and first(a)==126 and first(c)==127
        assert first(c)==r['handover'].get('first')
        assert first(c)==s['open'][i][0]
        assert r['total_mismatch']==sum(u!=v for u,v in zip(b,c))
        mismatch+=r['total_mismatch']
        assert r['near_target']['steady']==r['near_target']['refined']
        assert h['n']==h['valid']
        if i<2:
            v=h['sections']['near']
            assert v['refined']['mean'][1]>v['sustain']['mean'][1]
            assert v['refined']['any']==0
    assert mismatch==96 and sum(c['n']for c in m['cases'])==761
    for name in ['steady','refined']:
        old=[v['sections']['gripped'][name]for v in m['cases'][2:7]]
        h=m['aggregate'][name]
        for k in ('n','down','up','out','straight','side','out_closed','closed','push','any','down_path'):
            assert sum(c[k]for c in old)==h[k],(k,h)
        for k in range(3):
            assert abs(sum(c['n']*c['mean'][k]for c in old)/h['n']-h['mean'][k])<1.e-5
    h=m['aggregate']['refined']
    assert h==m['aggregate']['sustain']==m['aggregate']['hybrid']
    assert [h[k]for k in ('n','out_closed','down','side','down_path')]==[212,203,9,32,17]
    assert m['cases'][5]['sections']['slip']['refined']['out_closed']==24
    assert m['cases'][7]['sections']['gripped']['refined']['out_closed']==65
    assert s['open'][0]==[None,143,143,143,143,143]
    assert all(c['first']==None for v in s['views'] if v['stream']!='none'for c in v['results'])
    assert all(row['closed'][1]==0 for group in s['input_changes']for row in group['tests'])
    assert all(r['invalid']==0 for r in m['horizon'])
    print('PASS 9 x 2430 updates | Retain E15 step 1215 | 8 runs / 2161 decisions | 761 paired six-step starts | 203 of 212 outward+closed')
if __name__=='__main__':check()
