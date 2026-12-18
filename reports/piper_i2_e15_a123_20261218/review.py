"""Recompute the comparisons from the published records. Standard library only."""
import ast, hashlib, json, math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODELS=['A0','A1','A2','A3']
def read(k):
    return json.loads((ROOT/(k+'.json')).read_bytes())
def digest(p):
    return hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def total(rows,k):
    return sum(x[k] for x in rows)
def selection(c):
    return round(.25*c['full']/c['episodes']+.15*c['approach']/c['segments']
        +.15*c['hold']/c['segments']+.20*c['steady']/c['segments']
        +.15*c['kept']/c['opportunity']+.10*c['next']/c['segments'],10)
def rank(item):
    c=item['counts']
    return selection(c),c['segment'],-max(0,c['actual_events']-c['event_hits'])
def check_demos(group):
    counts=group['counts']
    items=group['per_object']
    tests=group['correction']
    assert len(items)==counts['segments']==16 and counts['episodes']==8
    for k in ('segment','hold','grasp','steady','approach','release','next','valid_release','reverse','early_frames','hold_bad'):
        assert counts[k]==total(items,k)
    assert counts['full']==sum(a['segment']and b['segment']for a,b in zip(items[::2],items[1::2]))
    assert counts['opportunity']==len(tests)
    assert counts['hit']==sum(a[0]for a in tests)
    assert counts['kept']==sum(a[1]for a in tests)
    assert counts['kept_complete']==sum(a[1]*a[2]for a in tests)
    assert counts['complete']==sum(a[2]for a in tests)
    assert math.isclose(selection(counts),group['score'],abs_tol=1e-9)
def field(name,version='matched'):
    result=read('field_'+name+'_'+version)
    rows=result['records']
    sums=result['totals']
    extra=read('durations_'+name)[version]
    assert len(rows)==8 and total(rows,'first_close_ref')==990
    for key in ['early','spans','n','switches','outside_6','turns','last_30']:
        assert sums[key]==total(rows,key)
    assert sums['n']==3913
    assert all(r['early']>0 for r in rows)
    phases=[r[tag] for r in rows[3:] for tag in ('handle','block')]
    assert len(phases)==len(extra)==10
    assert all(r['normal']['opened'] for r in phases)
    for tag in ('handle','block'):
        obj=[x[tag]for x in rows[3:]]
        for key in ('lost','held','ready_hold','active','strict','post_ok','next_ok','missed','wrong_width'):
            assert total(obj,key)==sums[tag][key]
        assert sum(x['active'] and x['normal']['reverse']for x in obj)==sums[tag]['qualified_reverse']
        assert sum(x['normal']['reverse']for x in obj)==sums[tag]['all_reverse']
        assert sum(x['normal']['episodes']for x in obj)==sums[tag]['all_reverse_count']
    for j,(x,y) in enumerate(zip(phases,extra)):
        assert y['i']==3+j//2 and y['key']==('handle','block')[j%2]
        a=y['post']
        assert (a['rows']>0)==x['normal']['reverse']
        assert a['episodes']==x['normal']['episodes']==len(a['repeat_mm'])
        assert a['first_delay_ms']==x['normal']['after_ms']
        assert a['before_rise']==x['normal']['reversed_before_rise']
        assert a['rows']==a['before_rise_rows']+a['after_rise_rows']
        assert x['active']==(not x['missed'] and x['ready_hold']==x['held'] and x['frozen']['before_rise'])
        assert x['post_ok']==(x['active'] and x['normal']['opened'] and not x['normal']['reverse'])
        assert x['strict']==(x['post_ok']and not x['frozen']['reverse'])
        assert [d['lag']for d in y['levels']]==[0,3,6,9,12]
        if j%2:assert a['until_close'] and a['before_rise']
    def indep(k):
        return [sum(r['retry'][k][q] for r in phases) for q in range(3)]
    def challenge(k):
        return [sum(l[k][q] for v in extra for l in v['levels'])for q in range(3)]
    rv=[r['post']for r in extra]
    assert total(phases,'missed')==0
    assert all(r['next_ok'] for r in phases)
    assert sum(a['strict'] and b['strict'] for a,b in zip(phases[::2],phases[1::2]))==0
    return dict(early=sums['early'],switches=sums['switches'],outside6=sums['outside_6'],
        lost=total(phases,'lost'),wrong=total(phases,'wrong_width'),hold=total(phases,'held'),
        active=total(phases,'active'),qualified_reverse=sum(x['active']and x['normal']['reverse']for x in phases),
        stable=total(phases,'post_ok'),strict=total(phases,'strict'),next=total(phases,'next_ok'),
        reverse=sum(x['normal']['reverse'] for x in phases),reclose_rows=total(rv,'rows'),
        reclose_spans=total(rv,'episodes'),reclose_ms=round(total(rv,'ms_total')),
        reclose_wood_rows=total(rv[1::2],'rows'),reclose_wood_spans=total(rv[1::2],'episodes'),
        retry_close=indep(0),retry_release=indep(1),probe_close=challenge('close'),probe_release=challenge('release'))
def check():
    v=read('verification')
    assert v['station_unchanged'] and v['input_hashes_checked'] and v['model_and_cache_verified']
    assert all(v['log_ends'].values()) and v['source_integrity']
    for k,h in v['published_files'].items():
        assert digest(k)==h,k
        if k.endswith('.py'):
            assert h==v['original_files'][k],k
            ast.parse((ROOT/k).read_text(encoding='utf8'))
    lock=read('lock')
    src=v['original_files']
    for k in ['base','A0','parent']:assert v[k]==lock[k]
    for k,h in lock['sources'].items():assert src[k]==h
    d=read('demonstrations');a=read('field_index');b=read('replay')
    assert d['lock']==a['lock']==b['lock']==src['lock.json']
    assert b['index']==src['field_index.json']
    expected=[(50,21150,20711),(8,3408,3316),(8,3321,3317)]
    prep=read('prepared')
    assert [(q['episodes'],q['windows'],q['valid'])for q in [prep['train'],prep['val'],read('test_cache')]]==expected
    assert [r['window']for r in a['logs']]==['222614','222736','222854','205040','204039','204232','204546','204811']
    assert total(a['logs'],'length')==3913
    assert all(max(r['A0_error'],r['A0_fixed_error'])<1e-5 and r['width_error']==0 for r in a['logs'])
    assert all(r['fk_error']==0 for r in a['logs'][:4])
    assert len({r['arm_sha']for r in a['logs']})==8
    smoke=read('smoke')
    plan=smoke['sampler']
    assert plan['total']==plan['epochs']*plan['steps']*plan['clips_per_step']*plan['length']==622080
    assert sum(plan['variants'])==plan['num_clips']==19440
    assert smoke['protocol']['targets']==[5,30,55] and smoke['smoke']['A3']['prefix_actions_equal']
    assert smoke['smoke']['A3']['prefix_max']<1.e-5
    for k in MODELS[1:]:
        logs=read(k);history=logs['epochs']
        assert len(history)==30 and max(history,key=rank)==logs['best']
        assert all(t['epoch']==i+1 and t['updates']==(i+1)*81 and t['score']==selection(t['counts']) for i,t in enumerate(history))
        assert logs['weight_hash']==lock['models'][k]['hash']==v['weights'][k]
        assert logs['best']['epoch']==lock['models'][k]['epoch']
        assert logs['best']['counts']==d['val'][k]['causal']['counts']
        assert lock['models'][k]['history']==src[k+'.json']
        assert logs['training_windows']==plan['total'] and logs['updates']==2430
        assert logs['sampler_digest']==plan['index_sha'] and logs['smoke']==src['smoke.json']
    assert [read(k)['best']['epoch']for k in MODELS[1:]]==[23,23,7]
    stream=read('streaming')
    assert len(stream)==8 and sum(total(rows,'n')for rows in stream.values())==31304
    assert all(r['different']==0 and r['cpu_sha']==r['gpu_sha']for rows in stream.values()for r in rows)
    detail=read('block_probe')
    for k in MODELS:
        for version in ['matched','causal']:
            assert b[k+'_'+version]==src['field_'+k+'_'+version+'.json']
            for sp in ['val','test']:check_demos(d[sp][k][version])
            row=field(k,version)
            assert row['next']==10 and row['retry_close'][0]==row['retry_release'][0]==10
        assert len(detail[k])==5
        assert all(u['first']['closed']and u['first']['to_next_ms']>1200 and u['next']['closed'] for u in detail[k])
        if k!='A0':assert all(u['first']['without_event']>0 for u in detail[k])
    stats=[field(k)for k in MODELS]
    for key,target in dict(early=[93,101,101,101],outside6=[56,64,64,66],qualified_reverse=[5,4,4,5],
        active=[7,7,7,8],stable=[2,3,3,3],lost=[3,4,3,2],reclose_rows=[37,18,20,37],
        reclose_wood_rows=[32,18,20,35],switches=[27,30,32,36]).items():
        assert [x[key] for x in stats]==target
    assert [d['test'][k]['matched']['counts']['kept']for k in MODELS]==[75,74,74,75]
    assert [d['test'][k]['causal']['counts']['kept']for k in MODELS]==[74,73,73,74]
    assert [d['test'][k]['causal']['counts']['segment']for k in MODELS]==[3,4,4,3]
    assert all(d['test'][k]['causal']['counts']['full']==0 for k in MODELS)
    # Distinguish the number of affected episodes from reversal duration.
    for variant in ['matched','causal']:
        trial=[read('durations_'+m)[variant][1::2] for m in MODELS]
        assert all(len(x)==5 and all(y['key']=='block' for y in x)for x in trial)
        for pos in (1,2):
            assert all(a['post']['ms_total']<b['post']['ms_total']for a,b in zip(trial[pos],trial[0]))
        assert [sum(y['post']['before_rise_rows']for y in x)for x in trial]==(
            [20,8,9,15]if variant=='matched'else[21,8,9,16])
        assert [sum(y['post']['after_rise_rows']for y in x)for x in trial]==[12,10,11,20]
        rows=[read('field_'+k+'_'+variant)['records'] for k in MODELS]
        assert [total(x[:3],'early')for x in rows]==[55,65,66,66]
        assert [total(x[3:],'early')for x in rows]==[38,36,35,35]
        assert all(not r['block']['strict'] for x in rows for r in x[3:])
        assert all(not r['block']['late_window_false_close']for x in rows for r in x[3:])
        assert all(not r['handle']['wrong_width']for x in rows for r in x[3:-1])
        assert [x[-1]['handle']['wrong_width']for x in rows]==(
            [0,0,0,0]if variant=='matched'else[5,2,2,8])
        assert [field(k,variant)['lost'] for k in MODELS]==(
            [3,4,3,2]if variant=='matched'else[3,3,3,2])
        for group in MODELS[1:]:
            assert all(u['first']['uniform_stage']>0 for u in detail[group])
    assert sum(u['first']['without_gru']<0 for u in detail['A3'])==1
    assert [sum(l['release'][2]for y in read('durations_'+m)['matched'][1::2]for l in y['levels'])
            for m in MODELS]==[2,7,5,4]
    assert [round(sum(y['post']['ms_total']for y in read('durations_'+m)['matched'][1::2]))
            for m in MODELS]==[1234,734,800,1300]
    print('Checked four jaw heads, fixed arm hashes, 31304 matching decisions and paired fault injections.')
    for k,r in zip(MODELS,stats):print(k,r)
if __name__=='__main__':check()
