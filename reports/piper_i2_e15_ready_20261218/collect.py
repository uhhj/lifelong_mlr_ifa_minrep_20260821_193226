"""Build the allowlisted, lightweight evidence. All tensors and raw traces stay on the host."""
from check_fixed import *
from push_select import PUSH_KEYS
from pathlib import Path
import datetime
COLUMNS=['full','segment','approach','hold','steady','kept','opportunity','next','actual_events','event_hits','early_frames']
ROWS=['early','outside_6','episodes_with_early','strict_both','full_both','pre','n','turns']
FIELDS=['missed','grasp_reversals','lost','held','ready_hold','strict','all_reverse','active','next_ok','full','late_stable']
def field_results(k):
    folder=A4DIR if k in ('A2','A4')else ROOT
    output={}
    for mode in ('matched','causal'):
        raw=read(folder/('field_'+k+'_'+mode+'.json'))
        totals=field.aggregate(raw['records'])
        assert totals==raw['totals']
        summary={p:totals[p]for p in ROWS}
        for tag in ['handle','block']:summary[tag]={p:totals[tag][p]for p in FIELDS}
        trial=read(folder/('durations_'+k+'.json'))[mode]
        for tag in ('close','release'):
            summary[tag]=[sum(v[tag][1]for e in trial for v in e['levels']if v['lag']==lag)for lag in (0,3,6,9,12)]
        output[mode]=summary
    return output
def bests():
    specs=read(ROOT/'preflight.json')
    reports={};curve={}
    for k in ['A2','A4']+['A'+str(i)for i in range(5,25)]:
        short=field_results(k)
        if k in ['A2','A4']:
            rep=read(A4DIR/'demonstrations.json')['val'][k]['causal']
            short.update(epoch=23 if k=='A2'else 18,counts=rep['counts'],score=rep['score'])
        else:
            rep=read(ROOT/(k+'.json'))
            m=read(ROOT/('smoke_'+k+'.json'))
            assert m['sampler']==specs['sampler']
            assert sha(ROOT/('smoke_'+k+'.json'))==rep['smoke']
            assert rep['updates']==2430 and rep['samples']==622080
            assert rep['best']==max(rep['history'],key=rank)
            assert rep['inputs']==source_hashes(k)
            assert all(m[q] for q in ('causal','stage_frozen','teacher_endpoints_checked','split_actions_match'))
            assert rep['weight']==sha(ROOT/(k+'.pt'))
            assert rep['configuration']['base']==PIN
            assert m['configuration']==rep['configuration']
            reg=read(ROOT/('regression_'+k+'.json'))
            assert reg['index']==sha(A4DIR/'field_index.json')and reg['weights']==rep['weight']
            assert reg['paths']==sha(ROOT/('private_'+k+'.npz'))
            assert reg['code']==sha(ROOT/'paired.py')
            for mode in ('matched','causal'):
                assert sha(ROOT/('field_'+k+'_'+mode+'.json'))==reg[mode]
            for tag in ('durations','timing'):
                assert sha(ROOT/(tag+'_'+k+'.json'))==reg[tag]
            short.update(epoch=rep['best']['epoch'],counts=rep['best']['counts'],score=rep['best']['score'],
                weight=rep['weight'],updates=rep['updates'],samples=rep['samples'],smoke_losses=m['losses'],
                trained=m['params'],history_hash=sha(ROOT/(k+'.json')),peak_mib=rep['peak_mib'])
            curve[k]=[[v['counts'][p]for p in COLUMNS] for v in rep['history']]
        reports[k]=short
    return reports,curve
def compare(sp,selected):
    prev=read(ROOT/('check_'+sp+'.json'));new=read(ROOT/('confirm_'+sp+'.json'))
    assert prev['selection']==TOKEN and new['baseline']==sha(ROOT/('check_'+sp+'.json'))
    assert new['selected']==sha(ROOT/'push_selection.json') and new['name']==selected
    assert new['code']==sha(ROOT/'confirm.py')
    pairs=prev['results'];pairs.update(new['results'])
    counts={q:v['causal']['counts']for q,v in pairs.items()}
    focus=pairs[selected]
    return dict(index=prev['index'],counts=counts,events=focus['support'],push=focus['push'],
        objects=focus['causal']['per_object'],matched=focus['matched']['counts'])
def build(s):
    src.ch.setup();audit(s);check()
    lock=read(ROOT/'push_selection.json')
    name=lock['name']
    assert name=='A23' and lock['head']==sha(ROOT/'A23.pt') and lock['arm']==PIN
    assert max(PUSH_KEYS,key=lambda q:lock['scored'][q]['rank'])==name
    results,curves=bests()
    save('comparison',dict(models=results,columns=COLUMNS,epochs=curves))
    cases={sp:compare(sp,name)for sp in ('val','test','reserve')}
    save('fixed_splits',cases)
    current=read(ROOT/('field_'+name+'_causal.json'))
    assert field_results(name)['matched']==field_results(name)['causal']
    meta=read(A4DIR/'field_index.json')['logs']
    per_record=[]
    for j,q in enumerate(current['records']):
        assert q['changes']==0 and q['binary_changes']==0
        line=dict(index=j,clock=meta[j]['window'],n=q['n'],pre=q['first_close_ref'],early=q['early'],changes=q['turns'],
            arm=meta[j]['arm_sha'],input_hash=meta[j]['inputs'],capture_hash=meta[j]['log'])
        if j<3:line['attempt']=q['first_target_in_available']
        for tag in ('handle','block')if j>=3 else ():
            item=q[tag]
            line[tag]=dict(complete=item['full'],missed=item['missed'],lost=item['lost'],hold=item['held'],n=item['ready_hold'],
                 reversed=item['normal']['reverse'],reversed_frozen=item['frozen']['reverse'],strict=item['strict'])
        per_record.append(line)
    timecases=read(ROOT/('durations_'+name+'.json'))['causal']
    save('trials',dict(records=per_record,stress=[dict(i=b['i'],obj=b['key'],levels=b['levels'])for b in timecases]))
    staged=ROOT/'offline_handoff'
    h=read(staged/'manifest.json')
    assert h==read(ROOT/'handoff.json')
    assert all(sha(staged/p)==v for p,v in h['files'].items())
    p=read(staged/'profile.fragment.json')[h['profile']]
    assert p['sha256']==sha(CP)==h['model']==PIN
    assert p['jaw_step']['sha256']==sha(s.parent/p['jaw_step']['path'])==h['readout']
    assert (p['duration'],p['gripper_transport'],p['gripper_close_mm'],p['field_m6']['cube_mm'],p['gripper_open_mm'])==(30,'pika_usb17',5,30,55)
    assert p['jaw_step']['model']==name and p['epoch']==15 and p['updates']==6855
    assert all(sha(s/p)==v for p,v in h['station'].items())
    assert h['profile']not in read(s/'profiles.json')
    assert read(ROOT/'compiled_A23.json')['head']==lock['head']
    assert read(ROOT/'endtoend_A23.json')['step']==h['readout']
    assert read(ROOT/'mock_A23.json')['profile_hash']==read(ROOT/'endtoend_A23.json')['profile_hash']
    assert read(ROOT/'response.json')['source']==sha(ROOT/'response.py')
    assert read(ROOT/'arm_diagnostic.json')['aligned']==110
    assert read(ROOT/'validation_preview.json')['compare']['unchanged_jaw']
    audit(s)
    save('verified',dict(station_unmodified=True,station_profile_absent=True,weights_intact=True,goal_mm=[5,30,55],
        seconds=30,protocol='Pika USB 0x17',mode='offline',hardware_commands=0,
        fixed_selection=TOKEN,extension=sha(ROOT/'push_selection.json'),arm=PIN,
        trainer_files_verified=True,handoff_checked=True,full_runs=len(curves),updates_per_run=2430,
        n_windows=3913,old_replay=sha(A4DIR/'replay.json'),sources={p.name:sha(p)for p in sorted(ROOT.glob('*.py'))}))
    print('verified',name,flush=True)
if __name__=='__main__':build(Path(sys.argv[1]))
