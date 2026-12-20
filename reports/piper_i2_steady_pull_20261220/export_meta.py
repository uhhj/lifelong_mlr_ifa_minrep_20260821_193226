"""Create aggregate, non-image evidence only after all comparisons finish."""
from basis import *
from reencode import SOURCES,file
FAMILIES=('selected','follow','balanced','stress','distill','events','views','actuation','retention','mixture','response','centered')
def doc(name):return read(D/(name+'.json'))
def collapse(v):
    if isinstance(v,dict):return {k:collapse(x)for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [collapse(x)for x in v]
    if isinstance(v,float):return round(v,7)
    return v
def expose(name,v):
    out=D/'public_evidence';out.mkdir(exist_ok=True)
    buf=json.dumps(collapse(v),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    with (out/(name+'.json')).open('w',encoding='utf-8')as f:f.write(buf)
    print(name,len(buf.encode()),flush=True)
def selection():
    info=doc('integrity')
    assert unchanged() and info['station_files']==len(read(D/'before_private.json'))
    assert info['split']['test']['sha']==doc('selected_test')['test_index']
    validation=doc('centered_validation')
    assert list(FAMILIES)==validation['sources']
    names=validation['ranking']['training']
    assert names[0]==validation['ranking']['fp32'][0] and names[0]!='steady'
    selected=names[0]
    plans=[];sweep={}
    for f in FAMILIES:
        first=f=='selected'
        seed={'selected':'steady','events':'distill','views':'events','actuation':'views',
              'retention':'actuation','mixture':'retention','response':'mixture','centered':'response'}.get(f,'selected')
        a=doc(f)
        c=doc(f+'_artifact')
        path='smoke'if first else f+'_plan'
        p=doc(path)
        if not first:assert p['init']==a['first']==doc(seed)['sha']
        assert a['plan']==sha(D/(path+'.json')) and a['station_ok'] and c['unchanged']
        assert sha(D/(a['chosen']+'_offline.pt'))==c['weight'] and c['head']==a['sha']
        assert c['parent']==WEIGHT and c['jaw']==JAW_HASH
        assert all(sha(D/k)==v for k,v in p['training_code'if first else 'code'].items())
        approaches=a['alternatives']
        alt={}
        for key,v in approaches.items():
            run=doc(key+'_done');history=doc(key+'_history')
            assert sha(D/(key+'_best.pt'))==v['head']==run['head_sha' if first else 'head']
            assert [j['step'] for j in history]==list(range(120,p['updates']+1,120))
            assert all(np.isfinite(j['score'])for j in history)
            assert min(history,key=lambda r:r['score'])==run['best']
            assert run['best']['step']==v['step'] and run['updates']==v['updates']==p['updates']
            assert abs(run['best']['score']-v['score'])<1.e-5
            sm=p['smoke'][key]['batches'] if first else run['smoke']
            assert np.isfinite(sm).all()
            alt[key]=dict(smoke=sm,min_step=v['step'],best=v['score'],head=v['head'],
                     scores=[r['score']for r in history],peak_mib=run['peak_mib'])
        assert min(alt,key=lambda x:alt[x]['best'])==a['chosen']
        plans.append(dict(family=f,start=seed,first_score=p['baseline_score'if first else 'score'],
            updates=p['updates'],batch=p['batch'],draws=p['sample_sha' if first else 'draws'],
            plan=a['plan'],candidates=alt,winner=a['chosen'],step=a['step'],weight=c['weight'],
            end=a['when'],changed=c['changed']))
        rep=doc(f+'_reproduction')
        real=rep['replay']['baseline']
        new=rep['replay'][f]
        for j,(old,t)in enumerate(zip(real,new)):
            assert old['goal_edges']==t['goal_edges'] and t['same_logits'] and t['same_stage'] and t['same_features']
            assert not t['jaw_differences'] and t['n']==old['n']==SOURCES[j][3]
            assert all(sha(D/('private_'+tag+'_%d.pt'%j))==d['hash']for tag,d in [('baseline',old),(f,t)])
            if j<5:assert old['observed_max']==0.
        assert rep['unchanged'] and len(new)==6
        profiles=doc(f+'_comparison_private')['profiles']
        assert all(t['both']['steady']['jaw_sequence']==t['both']['candidate']['jaw_sequence'] and
                t['both']['steady']['jaw_changes']==t['both']['candidate']['jaw_changes']for t in profiles)
        assert all(not t['both']['steady']['sent_error']for t in profiles[:5])
        test=doc(f+'_test')
        assert test['test_index']==info['split']['test']['sha'] and test['head']==a['sha']
        sweep[f]=dict(arm=test['results']['candidate']['arm'],jaw_changes=sum(t['jaw_differences']for t in new),
                      archived_windows=sum(t['n']for t in new),exact_logits=True,exact_features=True,
                      peak_inference_mib=rep['peak_mib'],at=rep['when'])
    assert sum(t['n']for t in new)==1832
    assert all(file(j).is_file()for j in range(6))
    inputs=dict(ledger=info,episodes=[dict(tag=t,log=l,input=x,n=n)for t,l,x,n in SOURCES],
        bank=doc('bank'),low_load=doc('loss_examples'),window_map_sha=sha(D/(selected+'_comparison_private.json')),
        offset_replay=sha(D/(selected+'_memory.json')),actuation=doc(selected+'_comparison_private')['checks'],
        event_rows={sp:[dict(group=r['group'],tag=r['tag'],log=r['source'],boundaries=r['landmarks'])
                  for r in doc(sp+'_events')]for sp in ('train','val')},
        original_unchanged=unchanged(),station_changes=0,hardware_commands=0,installed=False,at=clock())
    inputs['dispatch_check']=doc('actuation_plan')['station_math']
    inputs['artifacts']={k.name:sha(k)for k in sorted(D.glob('*.py'))}
    inputs['code_frozen']=all(sha(STATION/k)==v for k,v in inputs['actuation'].items())
    assert inputs['code_frozen']
    expose('sources',inputs)
    record={mode:{k:v['score']for k,v in entries.items()}for mode,entries in validation['metrics'].items()}
    expose('selection',dict(plans=plans,common_score=record,preferred=selected,artifact=doc(selected+'_artifact'),
                    interval=120,validation_source=validation['function'],retention={k:v['extra']['retention'] for k,v in validation['metrics']['fp32'].items()},mixture={k:v['extra']['components']for k,v in validation['metrics']['fp32'].items()},validation_maps={k:v['extra']['commands'] for k,v in validation['metrics']['fp32'].items() if k in ('steady','views','actuation',selected)},evaluated_at=validation['when']))
    expose('test',dict(winners=sweep,steady=test['results']['steady']['arm'],
           final_phase={k:{u:v['stages'][u]for u in ('approach','center_demo','closing_demo','opening_demo','late')}for k,v in doc(selected+'_test')['results'].items()},
           final_by_episode={k:v['episodes']for k,v in doc(selected+'_test')['results'].items()}))
    return selected
def replay(selected):
    short={}
    def row(v):
        return [v[k]for k in ('n','down','side','up','out','out2','straight','mean','mean_abs')]
    for method in ['steady',*FAMILIES]:
        f=selected if method=='steady'else method
        key='steady'if method=='steady'else 'candidate'
        r=doc(f+'_memory')['result'][key]
        g=r['groups'];p=doc(f+'_comparison_private')['profiles']
        short[method]=dict(groups={k:{mode:row(t['0'])for mode,t in vals.items()}for k,vals in g.items()},
             approach={k:np.sum([x['both'][key]['near'][k] for x in p[:5]],0).tolist()
                 for k in ('positive','negative','pre_up5','pre_forward')},
             previous=doc('approach_history')[method],m7=p[-1]['both'][key]['motion'])
    expose('families',short)
    p=doc(selected+'_comparison_private')['profiles']
    memory=doc(selected+'_memory')['result']
    episodes=[]
    for i,r in enumerate(p):
        facts=dict(tag=r['stamp'],n=r['n'],marks=r['indices'],arm_change_mm=r['approach_drift'])
        for k,v in r['both'].items():
            mem=memory[k]['episodes'][i]
            def parts(t,a):
                def n(a):return [a[b]for b in ('n','down','side','up','out','out2','aligned','avg','abs')]
                return dict(raw=n(a['raw']),matched=n(a['dispatch']),carried=row(mem['individual'][t]),
                     angle=a['angle_mean'],chain=[a['raw']['longest_down'],a['raw']['longest_side'],a['raw']['longest_aligned']])
            facts[k]=dict(max_joint_error=v['sent_error'],goal=v['jaw_sequence'],changes=v['jaw_changes'],
               near=v['near'],overlap=mem['n'],segments={t:parts(t,a)for t,a in v['sections'].items()if t not in ['near','first50']})
        episodes.append(facts)
    expose('trials',episodes)
    tool={}
    for k,v in memory.items():
        tool[k]={l:{mode:{h:row(j)for h,j in g[mode].items()}for mode in ('raw','matched','carried')}
                for l,g in v['groups'].items()if l in ('hold','middle','sides','reference')}
    expose('geometry',dict(orientation=doc(selected+'_orientation'),tool=tool))
    q=doc('nearest_verified')
    faults={m:doc(m+'_orientation')['candidate']['overlap_failure']for m in ('views','actuation','retention','mixture','response','centered')}
    w={k:doc(k+'_width')['results']for k in ['baseline','stress','distill','events','views','actuation','retention','mixture','response','centered',selected]}
    plan=doc('response_plan')
    assert plan['response_draws']==doc('centered_plan')['response_draws']
    assert plan['response']==doc('centered_plan')['response']
    assert plan['draws']==doc('centered_plan')['draws']
    assert plan['response'][1]['logged']==doc('response_check')['mixture']['n']
    report=doc('response_summary')
    old=doc('first_response_summary')
    assert report['name']==selected and old['name']=='mixture'
    assert old['checks']==report['checks'] and old['fit']==report['fit']
    assert plan['response'][0]['kernel']==plan['response'][1]['kernel']==report['fit']
    assert all(report['simulation'][k][g]['steady']==old['simulation'][k][g]['steady']
               for k in report['simulation'] for g in report['simulation'][k])
    history=doc('motion_history')
    assert history['selected']==selected
    expose('history',history)
    expose('response',report)
    extra={k:{s:v['candidate'][0] for s,v in group.items()} for k,group in old['simulation'].items()}
    validation=doc('centered_validation')
    previous=doc('second_response_summary')
    assert previous['checks']==report['checks'] and previous['fit']==report['fit']
    prev_candidate={k:{s:v['candidate'][0]for s,v in group.items()}for k,group in previous['simulation'].items()}
    expose('transfer',dict(original_five=extra,six_step=prev_candidate,fit=plan['response'],seed_hash=plan['response_draws'],
             scoring={k:v['extra']['local'] for k,v in validation['metrics']['fp32'].items()},
             partial_steps=doc('revisions/partial_drift_history')[-1]['step'],
             first_curve=doc('revisions/partial_drift_history')[0]['score'],
             retry_curve=doc('r6_drift_history')[0]['score'],
             verified=doc('response_check')))
    expose('diagnostics',dict(sensitivity_max=doc('width_outlier'),separable=doc('separable'),pika=doc('trace_verified'),branches=doc('branch_audit'),overlap_faults=faults,neighbors=q['lookup']['3'],bank_size=q['bank_size'],width=w))
    assert unchanged()
if __name__=='__main__':
    init(False)
    chosen=selection()
    replay(chosen)
    print('VERIFIED',chosen,flush=True)
