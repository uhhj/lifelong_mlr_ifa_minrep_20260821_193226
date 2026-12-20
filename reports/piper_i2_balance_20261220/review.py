"""Read-only check of the released numerical evidence. Python standard library only."""
import hashlib,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT if (ROOT/'provenance.json').exists()else ROOT/'released'
def get(name):return json.loads((DATA/(name+'.json')).read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check():
    p=get('provenance');a=p['adapter'];v=p['verification'];h=get('demonstrations')
    i=get('index')['data'];t=get('training');s=get('scores');g=get('response')
    lock=p['locked'];choice=lock['choice']
    for k,x in p['code'].items():
        f=ROOT/k
        assert f.suffix=='.py' and f.parent==ROOT and sha(f)==x,k
        compile(f.read_text(encoding='utf8'),f.name,'exec')
    for f in DATA.glob('*.json'):
        if f.name=='provenance.json':continue
        assert p['evidence'][f.name]==sha(f),f.name
    assert set(p['evidence'])=={f.name for f in DATA.glob('*.json')if f.name!='provenance.json'}
    assert a['parent']==i['base']==lock['base']==t['base']
    assert a['weight']==v['weight'] and a['head']==lock['head']==h['head']==t['variants'][choice]['head']
    assert i['jaw_epoch']==13 and a['jaw']==v['jaw']==lock['jaw']==t['jaw']==i['jaw']
    assert i['transport']=='pika_usb17' and i['duration_s']==30 and i['targets_mm']==[5,30,55]
    assert len(a['changed'])==8 and a['kept']==80 and a['unchanged_jaw_rows']
    assert all(k.startswith(('policy_head.share.','policy_head.mean_layer.'))for k in a['changed'])
    assert p['intact'] and p['checked_files']==197 and a['station_ok'] and h['station_ok'] and v['station_ok']
    assert len(v['records'])==6 and sum(r['rows']for r in v['records'])==1832
    for r,b in zip(v['records'],i['archive']):
        assert r['inputs']==b['inputs'] and r['rows']==b['n'] and r['max_error']<1e-10
        assert r['component']and r['jaw']and r['phase']and r['dispatch_jaw'] and not any(r['latent_errors'])
    for f in t['families'].values():
        assert f['interval']==120 and f['steps']==1800 and f['smoke_updates']==2 and f['validation']==250
    for k,b in t['variants'].items():
        assert b['batch']in t['families'] and b['steps']==1800 and len(b['scores'])==15
        assert abs(b['scores'][b['best']//120-1]-min(b['scores']))<1e-5
    rows=[r for f in sorted(DATA.glob('candidates_*.json'))for r in json.loads(f.read_bytes())]
    assert [r['name']for r in rows]==s['order']
    assert set(s['order'])==set(t['variants'])|{'aligned'}==set(p['inputs'])
    assert len(rows)==lock['observed']+1 and len(rows)==len(set(s['order']))
    assert [r['name']for r in sorted(rows,key=lambda r:r['score'])]==s['original_order']
    assert all(r['balanced']<=q['balanced']for r,q in zip(rows,rows[1:]))
    for r in rows:
        assert abs(sum(r['parts'].values())-r['score'])<2.e-5
        assert abs(r['score']+sum(r['penalties'].values())-r['balanced'])<2.e-5
        assert r['n']==1832 and math.isfinite(r['balanced'])
        if r['name']!='aligned':assert r['step']==t['variants'][r['name']]['best']
    assert choice==s['choice']==a['name'] and a['step']==lock['step']
    for side in ['baseline','selected']:
        metrics=g[side]['metrics']
        rr=get(side+'_trials')
        name='aligned'if side=='baseline'else choice
        line=next(r for r in rows if r['name']==name)
        assert len(rr)==6 and [r['counts']for r in rr]==[b['n']for b in i['archive']]
        assert sum(t['near']['pre_forward']for t in rr[:5])==line['approach']
        assert abs(line['pre_x']-rr[3]['pre']['raw']['peak'])<1.e-4
        for k,ref in metrics.items():
            group,field=k.split('_')
            sub=rr[:5]if group=='hold'else rr[5:]if group=='m7'else rr[3:4]
            phase='slip'if group=='empty'else'gripped'
            pieces=[z['phases'][phase][field]for z in sub]
            assert sum(z['n']for z in pieces)==ref['n']
            for key,value in ref['limits']['2'].items():assert sum(z[key]for z in pieces)==value,(k,key)
            for j in range(3):
                avg=sum(z['mean'][j]*z['n']for z in pieces)/ref['n']
                assert abs(avg-ref['avg'][j])<1.1e-5
            for key in ref['limits']['1']:
                if key=='straight':continue
                q=[ref['limits'][str(b)][key]for b in range(1,5)]
                assert q==sorted(q,reverse=True)
        assert [metrics[k]['n']for k in ['hold_raw','hold_path','empty_raw','empty_sent','m7_path']]==[240,212,50,45,65]
        for k in ['down','up','side','out','straight']:
            assert line[k]==metrics['hold_path']['limits']['2'][k]
            if 'm7_'+k in line:assert line['m7_'+k]==metrics['m7_path']['limits']['2'][k]
        assert line['push_cmd']==metrics['empty_sent']['limits']['2']['push']
        assert line['out_end']==metrics['empty_path']['limits']['2']['out']
        u=get('width_diagnostic')['cases']
        for k in ['hold','empty','m7']:
            assert u[k][side]['observed']['out']==metrics[k+'_raw']['limits']['2']['out']
    for k,match in get('paired_changes').items():
        for key,rec in match.items():
            for side,part in [('baseline','removed'),('selected','added')]:
                assert g[side]['metrics'][k]['limits']['2'][key]==rec['persist']+rec[part]
    folds=get('refits')
    assert folds['station_ok'] and len(folds['results'])==5 and folds['name']==choice
    for f in folds['results']:
        for tag in ['baseline','selected']:
            k='aligned'if tag=='baseline'else 'candidate'
            assert [f[k][q]['n']for q in ['hold','m7','empty','fifth']]==[212,65,45,43]
    assert h['max_reference_error']<.0005 and i['split']['test']['sha']==h['index']
    for d in h['results'].values():
        overall=d['arm']['all']
        assert sum(v['n']for v in d['episodes'])==overall['n']==3321
        assert sum(v['active']for v in d['episodes'])==overall['active']==3317
        assert abs(sum(d['axis_deg'])/6.-overall['mae_deg'])<1.e-6
        for field,count in [('vs_future_mm','active'),('vs_command_mm','n'),('mae_deg','n')]:
            assert abs(sum(v[field]*v[count]for v in d['episodes'])/overall[count]-overall[field])<1.e-6
    print('PASS',choice,lock['step'],len(rows)-1,'candidates',len(p['code']),'sources',len(p['evidence']),'evidence files')
if __name__=='__main__':check()
