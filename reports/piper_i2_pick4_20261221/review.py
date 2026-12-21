"""Public aggregate verification, using the standard library. Run Python without -O."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/(name+'.json')).read_bytes())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def totals():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    v=read('verification')
    for name,h in v['sources'].items():
        assert Path(name).name==name and digest(root/name)==h,name
    assert v['settings']==dict(close=5,cube=30,open=55,duration=30,transport='pika_usb17')
    assert v['hardware_commands']==0 and not v['draft_installed'] and v['station_unchanged']
    assert v['n_files']==203 and v['motion_unchanged']and v['original_frozen']
    assert [v['splits'][s]['episodes']for s in ('train','val','test')]==[50,8,8]
    assert v['signals']['test']['gap_intervals'][-1]==[-2,13]
    for sp,z in v['banks'].items():
        assert z['usable']+z['dropped']==z['route']and sum(z['segments'].values())==z['usable']
        assert z['usable']==v['signals'][sp]['baseline_total']
    assert v['banks']['train']['usable']==8146 and v['splits']['train']['frames']==22135
    methods=read('methods')
    assert methods['round1'][0][0]=='tempo_0900'
    for key,name in [('round2','patch_1350'),('round3','late_0450'),('round4','jointview_0900')]:
        d=methods[key]
        assert max(r['score']for r in d.values())==d[name]['score']
    training=read('training')
    assert all(k['count']==50 and k['restored'] and k['gradients'] for k in training.values())
    assert sum(k['steps']for key,k in training.items()if key!='smoke')==32800
    name=v['selected']
    assert name=='jointview_0900' and v['weights']==methods['round4'][name]['sha']
    f=read('forward');z=f['export']
    assert not z['installed'] and z['stream']==v['stream']and z['projection']==v['projection']and z['weights']==v['weights']
    assert z['parents']==v['prefix']and len(z['parents'])==6
    a=f['session']
    assert not a['hardware_commands'] and a['station']==v['station']
    rec=read('episodes')['records']
    assert len(rec)==len(z['checks'])==len(a['rows'])==len(f['records'])==6
    for i,(item,check,session,logged)in enumerate(zip(rec,z['checks'],a['rows'],f['records'])):
        assert session['trial']==check['trial']==item['trial']==logged['episode']==i+1
        assert item['n']==check['windows']==session['verified']==logged['n']
        if i<5:assert item['n']==logged['match']and item['prefix']==check['exact_prefix']
        assert item['same_prefix']and check['jaw'] and session['same_grip']
        assert check['max_rad']<2.e-5 and session['max_rad']<2.e-5
        assert item['fourth']['events']==methods['diagnostic_replay'][i]['models'][name]
        assert all(k[1] in [5,30,55]for k in item['fourth']['events'])
        assert item['n']==item['fourth']['projected']==item['previous']['projected']
    assert sum(r['n']for r in rec[:5])==3370 and rec[5]['n']==704
    assert sum(r['prefix']for r in rec[:5])==1775
    assert rec[1]['fourth']['fault']['index']==670 and rec[3]['prefix']==rec[3]['n']
    assert all(p['fourth']['fault']is None for i,p in enumerate(rec)if i!=1)
    probe=rec[2]['empty_probe']
    assert probe['open']-probe['forced']==16 and probe['prior_held']==202 and not probe['later_close']
    assert probe['projected']['toward']==20 and probe['next_20']['down']==0
    m7=rec[5]['m7_actions']
    assert m7['closed']==[365,478]and m7['original']==[360,474]
    assert m7['hold']==113 and m7['loaded_release']==m7['reclose']==0
    assert m7['motion']['lift']['fourth']['rise']==26
    assert [r['decision']for r in f['feedback']['episodes']]==[365,368]
    p=f['diagnostic']
    assert p['before']==p['after'] and p['unavailable']and not p['draft_installed']and p['hardware']==0
    assert len(p['tests'])==8
    for t in p['tests']:
        if not t['accepted']:assert t['events'][:2]==['stop','off'] and t['events'][-1]=='end'
    ds=read('direction')
    rows={r['trial']:r for r in ds['rows']}
    for k,model,stage,segment,hit,down,n in v['spans']:
        q=rows[k][segment][model][stage]
        assert [q['toward'],q['down'],q['n']]==[hit,down,n]
    def cnt(field,which,mode='raw',part='approach'):
        return sum(rows[i][part][which][mode][field]for i in (1,3,5))
    assert cnt('n','fourth')==115
    assert [[cnt('toward',w,p)for p in ('raw','step')]for w in ('previous','fourth')]==[[22,22],[115,101]]
    assert [cnt('down',w,'step','low')for w in ('previous','fourth')]==[60,0]
    assert sum(ds['recurrent'][str(i)]['rec_toward']for i in (1,3,5))==115
    assert [rows[6]['approach'][m]['step']['toward']for m in ('previous','m7','fourth')]==[16,43,59]
    for sp in ('val','test'):
        table=read(sp);cur=table[name]['natural']
        events=cur['events'];ep=events['episodes']
        assert events['found']==sum(e['close']is not None for e in ep)==8
        assert sum(-5<=e['close']<=8 for e in ep)==events['on_time']
        assert all(e['count']==1 and e['duration']>=20 for e in ep)
        assert cur['pre']['toward']>table['baseline']['pre']['toward']
    assert table['patch_1350']['events']['found']==7 and cur['events']['on_time']==7
    assert cur['pre']['toward']==347 and cur['pre']['n']==354
    s=read('stress')
    def cycle(k):return next(u for u in s[k]if u['origin']=='m7' and u['synthetic']==30.)
    assert cycle('before_synthetic')['repeat']==9 and cycle('load_table')['repeat']==0
    assert cycle('load_table')['opened']==43
    print('PASS 50/8/8 | 8146 supervised | 3370 + 704 replay | 1775 unchanged prefix | 22->115 raw, 22->101 converted, 60->0 down | no hardware')
if __name__=='__main__':totals()
