"""Read-only audit of the published measurements and the epoch selections. Python 3 standard library."""
import json,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
def data(stem):return json.loads((D/(stem+'.json')).read_bytes())
def sha(name):return hashlib.sha256((D/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def score(c):
    return round(.25*c['full']/8+.15*c['approach']/16+.15*c['hold']/16+.20*c['steady']/16
               +.15*c['kept']/c['opportunity']+.10*c['next']/16,10)
def rank(c):return score(c),c['segment'],-max(0,c['actual_events']-c['event_hits'])
def audit():
    assert __debug__
    v=data('verified')
    assert v['station_unmodified']and v['station_profile_absent']and v['hardware_commands']==0
    assert v['goal_mm']==[5,30,55]and v['seconds']==30
    for name,h in v['sources'].items():assert sha(name)==h,name
    assert len(v['sources'])==46
    comp=data('comparison');models=comp['models'];cols=comp['columns']
    pre=data('preflight');aug=data('augment')
    assert pre['base']==v['arm'] and pre['sampler']['index_sha']==aug['index']
    assert pre['train']['valid']==20711 and pre['train']['episodes']==50
    assert pre['train']['label_hash']==aug['target']
    assert sum(aug['count'])==30*81*8
    for key,run in comp['epochs'].items():
        hist=[dict(zip(cols,x))for x in run]
        assert len(hist)==30 and all(c['opportunity']==80 for c in hist)
        best=max(range(len(hist)),key=lambda i:rank(hist[i]))
        result=models[key]
        assert best+1==result['epoch']and result['score']==score(hist[best]),key
        assert all(result['counts'][k]==hist[best][k]for k in cols)
        assert result['updates']==2430 and result['samples']==622080 and all(math.isfinite(z)for z in result['smoke_losses'])
    assert v['full_runs']==len(comp['epochs'])==20
    a=data('selection');b=data('push_selection')
    assert sha('selection.json')==v['fixed_selection']==b['selection']
    assert sha('push_selection.json')==v['extension']
    for k,t in a['candidates'].items():
        m=models[k];f=m['causal']
        assert (t['score'],t['epoch'],t['weight'],t['field_early'],t['field_both'])==(m['score'],m['epoch'],m['weight'],f['early'],f['full_both'])
    assert max(a['candidates'],key=lambda k:(models[k]['score'],models[k]['causal']['full_both'],-models[k]['causal']['early']))==a['name']=='A22'
    for k,e in b['scored'].items():
        m=models[k];r=m['causal'];p=e['val']+e['archives']
        assert len(p)==13 and m['weight']==e['weight']
        assert all(x['stable']==(x['timely'] and not x['lost'])for x in p)
        assert e['rank']==[m['counts']['full']+r['full_both'],-r['early'],sum(x['stable']for x in p),
            -sum(max(0,-x['offset'])if x['offset']!=None else 45 for x in p),
            sum(r['close'])+sum(r['release'])+m['counts']['kept'],m['score']]
    assert max(b['scored'],key=lambda k:b['scored'][k]['rank'])==b['name']=='A23'and b['epoch']==13
    assert b['head']==models['A23']['weight']==data('compiled_A23')['head']
    print('Epochs recomputed',len(comp['epochs'])*30,'initial',a['name'],'final',b['name'],b['epoch'])
    checks=data('fixed_splits');reaction=data('reaction')['splits']
    for k,den in [('val',8),('test',8),('reserve',6)]:
        c=checks[k];ev=c['events'];t=c['counts']['A23']
        assert len(c['objects'])==2*den and len(c['push'])==den
        full=[int(all(y['segment']for y in c['objects'][2*i:2*i+2]))for i in range(den)]
        assert t['full']==sum(full) and t['segment']==sum(y['segment']for y in c['objects'])
        assert t['early_frames']==ev['pre_rows']and t['grasp']==ev['grasp_hits']
        assert sum(y['eligible']for y in ev['per_event'])==ev['usable']
        for name in ('A2','A23'):
            rows=reaction[k][name]['rows']
            matches=[t[4] if t[3]is not None and t[3]<6 else 0 for t in rows]
            assert sum(matches)==c['counts'][name]['kept'] and len(rows)==c['counts'][name]['opportunity']
        print(k,'full',t['full'],den,'hold opens',ev['hold_open_rows'],'complete on supported',ev['passed'],ev['available'],
              'push',sum(q['stable']for q in c['push']),den)
    assert checks['test']['events']['grasp_observable']==15
    trials=data('trials');r=trials['records']
    assert len(r)==8 and sum(i['n']for i in r)==3913 and sum(i['pre']for i in r)==990 and sum(i['early']for i in r)==0
    m=models['A23']['causal']
    assert m==models['A23']['matched']
    assert sum(x['handle']['complete']and x['block']['complete']for x in r[3:])==m['full_both']==5
    for tag in ('handle','block'):
        assert sum(x[tag]['hold'] for x in r[3:])==m[tag]['held']==m[tag]['ready_hold']
        assert all(not x[tag]['lost'] and not x[tag]['reversed']and not x[tag]['reversed_frozen'] for x in r[3:])
    for key in ('close','release'):
        z=[sum(level[key][1] for t in trials['stress']for level in t['levels']if level['lag']==lag)for lag in (0,3,6,9,12)]
        assert z==m[key]==[8,10,10,10,10]
    actual=data('active_A23')['records']
    assert len(actual)==28 and all(t['frozen']['stable'] for t in actual if t['i']>=3)
    response=data('response')['items']
    assert all(x['command_mismatches']==0 and len(x['cross'])==4 for x in response)
    cross=[(x['i'],t)for x in response for t in x['cross']]
    assert len({(i,u['donor'])for i,u in cross})==20 and all(i!=u['donor'] and u['both'] and u['press']['stable']for i,u in cross)
    evidence=data('endtoend_A23');h=data('handoff');test=data('validation_preview')
    assert evidence['step']==h['readout']==test['step_file_sha']==data('compiled_A23')['step']
    assert all(h['station'][k]==pre['station'][k]for k in h['station'])
    assert evidence['predictor']==sha('ready_predictor.py') and evidence['source']==sha('end_to_end.py')
    assert test['runner_replay']==sha('endtoend_A23.json') and test['code']==sha('stage_preview.py')
    assert not evidence['hardware_access']and test['hardware_commands']==0
    assert test['compare']['unchanged_jaw']and test['compare']['intent_hash']==data('preview_oracle')['intent']
    assert test['n']==sum(q['n']for q in test['windows'])==3408
    assert len(evidence['measurements'])==8 and sum(q['n']for q in evidence['measurements'])==3913
    assert all(x['arm_unchanged']and x['arm_hash']==y['arm']and x['max_rad']==0 and x['mismatches']==x['mapped_mismatch']==0
                 for x,y in zip(evidence['measurements'],r))
    assert evidence['goals']==[55,5,55,30,55] and all(abs(x-y)<.021 for x,y in zip(evidence['goals'],evidence['packet']))
    assert data('mock_A23')['repeat_equal'] and data('mock_A23')['code']=='0x17'
    arm=data('arm_diagnostic')
    assert sum(x['correct']for x in arm['items'])==arm['aligned']==110
    assert sum(x['n']for x in arm['items'])==sum(x['jaw5']for x in arm['items'])==arm['frames']==236
    assert sum(x['pre_response'] for x in actual if x['i']>=3 and x['order']in(0,2))==2
    assert sum(x['frozen']['before'] for x in actual if x['i']>=3 and x['order']in(1,3))==10
    assert sum(x['changes']for x in r[3:])==25
    verify_package(h,test,arm)
    print('PASS. No device access. Verified',len(v['sources']),'experiment scripts, 3913 archive windows, 3408 previews, 20 sensitivity runs')

def verify_package(h,test,arm):
    def pkg(name):
        return data('packaging/'+name)
    def att(name):
        return sha('packaging/'+name)
    p=pkg('handoff')
    menu=pkg('menu')
    proof=pkg('validation_preview')
    assert p['status']=='OFFLINE_ONLY' and p['profile']==menu['profile']==proof['profile']==h['profile']
    assert menu['source']==att('package_ready.py')and menu['draft_manifest']==sha('handoff.json')
    assert menu['manifest']==att('handoff.json')and menu['preview']==att('validation_preview.json')
    assert menu['draft_profile']==data('endtoend_A23')['profile_hash']!=menu['candidate_profile']
    assert menu['selectable_epochs']==[1,15,100]and menu['task_labels']==1
    assert menu['changes']==['label','version']and menu['station_unmodified'] and menu['hardware_commands']==0
    assert menu['runner_evidence'] and menu['runner_patch_compiles'] and menu['offline'] and menu['preview_verified']
    assert all(h[k]==p[k]for k in h if k!='files')
    assert p['files']['ready_predictor.py']==sha('ready_predictor.py')
    assert p['files']['runner.patch']==h['files']['runner.patch']
    assert proof['execution']=='mock'
    assert proof['n']==3408 and proof['compare']['mode_diff']==0 and proof['compare']['unchanged_jaw']
    assert proof['compare']['intent_hash']==test['compare']['intent_hash']
    assert all(proof[k]==test[k]for k in proof if k not in ('compare','latency_ms'))
    assert proof['hardware_commands']==0
    sig=pkg('signal')
    assert sig['source']==att('feedback_motion.py') and sig['previous']==sha('response.json')
    assert sig['profile']==menu['candidate_profile'] and sig['manifest']==menu['manifest']
    assert sig['control_equal']==5 and sig['hardware_commands']==0 and sig['end_to_end']==sha('endtoend_A23.json')
    q=sig['trials']
    assert {(a['i'],a['donor'])for a in q}=={(i,j) for i in range(3,8) for j in range(3,8) if i!=j}
    assert len(q)==20 and all(z['cycles']and z['push_goal']and z['changes']==5 and z['prior_summary_equal']for z in q)
    for k in ('n','component_changed','goal_changed','over_1mm','over_2mm','y_matches','push'):
        assert sum(z['metrics'][k]for z in q)==sum(z[k]for z in sig['stages'])==sig['metrics'][k]
    a=sig['metrics']
    assert (a['n'],a['goal_changed'],a['over_1mm'],a['component_changed'])==(13668,58,2,2)
    assert a['push']==arm['frames']*4 and a['y_matches']==arm['aligned']*4
    assert max(z['metrics']['tip_mm'][-1]for z in q)==a['tip_mm'][-1] and sig['quantiles']==[50,95,99,100]
    jump=pkg('switch')
    assert jump['signal']==att('signal.json') and jump['source']==att('inspect_switch.py')
    assert jump['hardware_commands']==0 and jump['unique_steps']==1 and jump['index']==3 and jump['controls']==55
    assert len(jump['pairs'])==2 and {z['donor']for z in jump['pairs']}=={4,6}
    for z in jump['pairs']:
        assert z['branch']==[1,2]and z['index']==504 and max(z['adjacent_mm'][::2])<.1
        assert math.isclose(math.sqrt(sum(i*i for i in z['delta_xyz_mm'])),z['adjacent_mm'][1],abs_tol=.0002)
        assert z['adjacent_mm'][1]==next(w['metrics']['tip_mm'][-1] for w in q if w['i']==3 and w['donor']==z['donor'])
    repeat=pkg('local_delay')
    assert repeat['switch']==att('switch.json') and repeat['source']==att('local_delay.py')
    assert repeat['hardware_commands']==0 and repeat['record']==3 and repeat['center']==504
    assert len(repeat['evidence'])==16 and sum(z['flips']for z in repeat['evidence'])==4
    assert [z['lag_steps']for z in repeat['evidence']if z['center_flip']]==[10,12,15,18]
    print('Isolated final package verified. E1, E15+A23 and E100 distinct. Crossed feedback windows',a['n'])

if __name__=='__main__':audit()
