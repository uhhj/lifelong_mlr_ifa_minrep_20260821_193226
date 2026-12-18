"""Recompute the comparisons from the published records. Standard library only."""
import ast, hashlib, json, math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODELS=['A2','A4']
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
        if j%2 and name=='A2':assert a['until_close'] and a['before_rise']
    def indep(k):
        return [sum(r['retry'][k][q] for r in phases) for q in range(3)]
    def challenge(k):
        return [sum(l[k][q] for v in extra for l in v['levels'])for q in range(3)]
    rv=[r['post']for r in extra]
    assert total(phases,'missed')==0
    assert all(r['next_ok'] for r in phases)
    both=sum(a['strict'] and b['strict'] for a,b in zip(phases[::2],phases[1::2]))
    assert both==sums['strict_both'] and sums['full_both']==0
    return dict(both=both,early=sums['early'],switches=sums['switches'],outside6=sums['outside_6'],
        lost=total(phases,'lost'),wrong=total(phases,'wrong_width'),hold=total(phases,'held'),
        active=total(phases,'active'),qualified_reverse=sum(x['active']and x['normal']['reverse']for x in phases),
        stable=total(phases,'post_ok'),strict=total(phases,'strict'),next=total(phases,'next_ok'),
        reverse=sum(x['normal']['reverse'] for x in phases),reclose_rows=total(rv,'rows'),
        reclose_spans=total(rv,'episodes'),reclose_ms=round(total(rv,'ms_total')),
        reclose_wood_rows=total(rv[1::2],'rows'),reclose_wood_spans=total(rv[1::2],'episodes'),
        retry_close=indep(0),retry_release=indep(1),probe_close=challenge('close'),probe_release=challenge('release'))
def paired(x,y):
    assert len(x)==len(y)
    return dict(gain=sum(bool(b)and not a for a,b in zip(x,y)),
                loss=sum(bool(a)and not b for a,b in zip(x,y)))
def recovery(version):
    trials=[read('durations_'+k)[version]for k in MODELS]
    def decisions(group,task):
        return [s[task][2]for t in group for s in t['levels']]
    demo=read('demonstrations')['test']
    return {**{t:paired(*[decisions(z,t)for z in trials])for t in ('release','close')},
        'test':paired(*[[v[1]for v in demo[m][version]['correction']]for m in MODELS])}
def agreement(key):
    group=[item['parts'][key] for item in read('agreement')['field'] if key in item['parts']]
    return {k:total(group,k)for k in group[0]}
def check():
    checks=read('verification')
    assert all(checks[k]for k in ['station_unchanged','input_hashes_checked','source_integrity','model_and_cache_verified'])
    assert all(checks['log_ends'].values())
    for k,h in checks['published_files'].items():
        assert digest(k)==h,k
        if k.endswith('.py'):
            assert h==checks['original_files'][k]
            ast.parse((ROOT/k).read_text(encoding='utf8'))
    a=read('prepared');b=read('smoke');log=read('A4');lock=read('lock')
    dig=checks['original_files']
    for k,v in lock['inputs'].items():assert dig[k]==v
    for k in ['A4.json','smoke.json']:assert dig[k]==lock['files'][k]
    assert lock['files']['A4.pt']==checks['weight']==log['weight_hash']
    assert checks['base']==lock['base']==a['base']
    assert checks['parent']==lock['parent']==a['parent']
    assert a['parent_epoch']==b['configuration']['epoch']==23
    assert b['initial_z_maxdiff']==0 and all(b[k]for k in [
        'unchanged_prefix','unchanged_stage','split_actions_match','heads_updated','finite'])
    assert b['inputs']==lock['inputs']
    assert b['params']==log['parameter_count']==604570 and b['inherited_params']==521283
    assert b['configuration']['targets']==[5,30,55]
    train=a['train'];meta=[train,a['val'],read('test_cache')]
    assert [(q['episodes'],q['windows'],q['valid']) for q in meta]==[
        (50,21150,20711),(8,3408,3316),(8,3321,3317)]
    assert sum(train['phase_counts'])==train['valid']
    assert len(train['cuts'])==50 and sum(t['withdraw']is None for t in train['cuts'])==17
    assert all(x['sep']<x['pre']<x['close']for x in train['cuts'])
    assert sum(t['visual_open']>=20 for t in train['cuts'])==3
    sampler=b['sampler']
    assert sampler['total']==sampler['epochs']*sampler['steps']*sampler['clips_per_step']*sampler['length']==622080
    assert log['updates']==2430 and log['training_windows']==sum(b['phase_views'])==622080
    assert sampler['index_sha']==log['sampler_digest']=='d05955f4fc3c8334c804face7193cd8d7d7229eb4c01163aa3ba654cc866d82a'
    assert all(z['updates']==i*81 and z['epoch']==i and selection(z['counts'])==z['score']
               for i,z in enumerate(log['epochs'],1))
    assert len(log['epochs'])==30 and max(log['epochs'],key=rank)==log['best']
    assert lock['epoch']==log['best']['epoch']==18 and lock['score']==.535
    assert sum(x['counts']['full']for x in log['epochs'])==1
    for k in ['support','sensitivity','agreement','field_index','replay','demonstrations']:
        assert read(k)['lock']==dig['lock.json']
    prep=read('field_index');stream=read('streaming');res=read('replay')
    assert dig['field_index.json']==res['index']
    assert [z['window']for z in prep['logs']]==['222614','222736','222854','205040','204039','204232','204546','204811']
    assert total(prep['logs'],'length')==3913 and all(z['wrist_reproduction_max']==0 for z in prep['logs'])
    assert sum(total(q,'n')for q in stream.values())==15652
    for rows in stream.values():
        assert len(rows)==8 and all(x['different']==0 and x['cpu_sha']==x['gpu_sha'] and
            x['arm_sha']==y['arm_sha'] and x['n']==y['length']for x,y in zip(rows,prep['logs']))
    demos=read('demonstrations')
    assert b['baseline']['counts']==demos['val']['A2']['causal']['counts']
    assert log['best']['counts']==demos['val']['A4']['causal']['counts']
    for version in ('matched','causal'):
        ca=version=='causal'
        for m in MODELS:
            assert res[m+'_'+version]==dig['field_'+m+'_'+version+'.json']
            for sp in ('test','val'):check_demos(demos[sp][m][version])
            c=demos['test'][m][version]['counts']
            assert c['full']==0 and c['segment']==4 and c['grasp']==15
            assert c['kept']==(73 if ca else 74)
            assert c['early_frames']==(29 if m=='A2'else 23) and c['hold_bad']==(23 if m=='A2'else 11)
        data=[field(m,version)for m in MODELS]
        for name,expected in dict(early=[101,89],outside6=[64,55],switches=[32,27],
            lost=[3,2 if ca else 3],active=[7,8],strict=[3,5],both=[0,1],next=[10,10],wrong=[2,2]if ca else[0,0],
            reclose_rows=[20,12 if ca else 10],reclose_ms=[800,399 if ca else 333],reclose_spans=[11,6],
            probe_release=[[48,35,30],[48,40,35]],probe_close=[[47,45,45],[49,47,47]]).items():
            assert [v[name]for v in data]==expected,name
        assert recovery(version)=={'test':{'gain':0,'loss':0},'release':{'gain':5,'loss':0},'close':{'gain':3,'loss':1}}
        for m in MODELS:
            g=read('field_'+m+'_'+version);rec=g['records']
            z=read('timing_'+m)[version];d=read('durations_'+m)[version]
            assert total(rec,'early')==total(z,'side_early')+total(z,'final_run')
            assert [n for n,t in enumerate(rec[3:],3)if t['handle']['strict']and t['block']['strict']]==([]if m=='A2'else[6])
            assert sum(q['post']['until_close']for q in d[1::2])==(5 if m=='A2'else 3)
            assert [q['post']['before_rise']for q in d[1::2]]==([True]*5 if m=='A2'else[True,True,False,False,True])
            assert sum(v['release'][2]for t in d[1::2]for v in t['levels'])==(5 if m=='A2'else 10)
            assert sum(q['post']['episodes']for q in d[::2])==0
    sup=read('support')
    missing=sup['availability']['test']
    assert len(missing)==1 and missing[0]['episode']==8 and missing[0]['excluded_by_gap']==12
    assert missing[0]['raw_labels']==12 and missing[0]['available']==0 and missing[0]['first_offset']==13
    for m in MODELS:
        for z in sup['first_after'][m].values():
            assert z[0]['first_target']==30 and z[0]['first_correct_offset']==13
    pts=[p for r in sup['paired_views']for p in r['points']]
    rev=[p for p in pts if p['tag']=='block_reverse'and p['to_next_ms']>1000]
    assert len(rev)==3 and all(t['phase']==8 and t['aux_open']>.99 and t['cls']==0 for t in rev)
    assert all(q['aux_open']>.5 for q in pts if q['tag']=='early_handle')
    assert agreement('before_handle')['only_auxiliary_ok']==78
    assert agreement('block_hold')['auxiliary_ok']==419 and agreement('block_hold')['primary_ok']==478
    assert all(not q['parts']['handle_edge']['aux_agrees_at_first_target']for q in read('agreement')['field'][3:])
    sens=read('sensitivity')
    for k,e,l,r in zip(sens['variants'],[89,105,97,78,76,87],[3,5,5,4,13,3],[10,20,18,12,7,10]):
        rows=[q[k]for q in sens['records']]
        assert (total(rows,'early'),total(rows,'lost'),sum(q['block']['reverse']for q in rows[3:]))==(e,l,r)
    print('Verified E15, A2 E23 -> A4 E18, 2430 steps, matching splits and 15652 replay decisions.')
    for mode in ['matched','causal']:
        for name in MODELS:print(name,mode,field(name,mode))
if __name__=='__main__':check()
