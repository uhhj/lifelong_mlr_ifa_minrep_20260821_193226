"""Read-only reduction of the offline I2 experiment. Only summary JSON is for publication."""
from fixed_eval import *
from pathlib import Path
def grab(key):return read(D/(key+'.json'))
def take(d,*keys):return {k:d[k]for k in keys}
def vec(x):
    if isinstance(x,float):return round(x,5)
    if isinstance(x,list):return [vec(k)for k in x]
    if isinstance(x,dict):return {k:vec(v)for k,v in x.items()}
    return x
def reduce_eval():
    seed(cuda=False)
    a=audit();m=grab('candidate');prior=grab('selection')
    lock=grab('lock')
    chk=grab('reload')
    assert a==chk['audit'] and chk['manifest']==sha(D/'candidate.json')
    for fn,h in prior['frozen'].items():assert h==sha(D/fn)
    for p in (STEADY,SUSTAIN,A23,RETAIN,D/'held.pt',D/'transition.pt'):assert m['artifacts'][p.name]==sha(p)
    for name,h in m['training'].items():assert sha(D/name)==h
    assert all(not p.is_symlink() for p in D.glob('*.py'))
    metadata=read(C/'metadata.json')['episodes']
    ids=[set(t['episode_id']for t in metadata if t['split']==sp)for sp in ['train','val','test']]
    assert list(map(len,ids))==[50,8,8]and len(set.union(*ids))==66
    info=grab('index')
    assert info['split']==sha(C/'metadata.json') and info['index']==sha(INC/'windows.npz')
    results=dict(settings=m['settings'],name=m['name'],classifier=m['classifier'],hashes=m['artifacts'],
         chain=m['training'],frozen_parent=a['parent'],shared=a['shared_non_head'],station=a['station'],
         source_manifest=chk['manifest'],split=info['split'],index=info['index'],reload=chk['field'],
         initial_selection=take(prior,'choices','pick','selection_split','time_utc'),split_audit={})
    for sp in ('train','val','test'):
        b=grab('frozen_'+sp);i=grab('anchors_'+sp);t=grab('samples_'+sp)
        r=take(b,'episodes','windows','valid');r.update(take(i,'anchored','clean'));r.update(take(t,'natural','per_type','anchored_natural'))
        r['final']=chk['demo'][sp]
        if sp!='train':
            v=grab('held_chrono_'+sp)
            r['phase']={k:take(u,'n','orig','new','over1mm','abs_change','wrong_retry')for k,u in v['phases'].items()}
        results['split_audit'][sp]=r
    results['tuning']={}
    for n in ('local','joint','paired','revisit','context','dual','sequence','distinct','ease','sense2','semantic','held'):
        d=grab(n+'_fit');p=d.get('choice',d.get('pick',d.get('chosen',d.get('best'))))
        out=dict(best=p['step'],updates=d.get('steps',d.get('updates',d.get('total'))),batch=d['batch'],seed=d['seed'])
        if n in ['local','joint','paired','revisit']:
            out.update(epochs=p.get('epoch'),score=p['val'].get('score',p['val']['cost']),episodes=d['episodes'])
        results['tuning'][n]=out
    results['sampled']=grab('paired_fit')['sampled']
    results['chronology']={k:{s:take(grab(k+'_chrono_'+s),'changes','unchanged','approach_equal','peak_retry')for s in ('val','test')}for k in ('selected','distinct','held')if (D/(k+'_chrono_val.json')).exists()}
    results['first_test']=take(grab('selected_chrono_test'),'changes','unchanged','phase_diff')
    results['first_interference']=take(grab('selected_chrono_test')['phases']['sustain'],'over1mm','abs_change','wrong_retry')
    results['calibration']=take(grab('calibration'),'world','n')
    results['synthetic_sides']=grab('paired_offsets')
    stress={}
    for k in ['variable','seating','settle','separate','held']:
        rows={}
        for sp in ['val','test']:
            for variant in ['regular','vary']:
                n=k+'_'+variant+'_checks_'+sp
                if not(D/(n+'.json')).exists():continue
                g=grab(n)
                rows[sp+'_'+variant]=dict(n=len(g),**{j:sum(int(u[j])for u in g)for j in ['clean','early','cube','further_open','opened','stopped','reclose']})
        stress[k]=rows
    results['synthetic']=stress
    fixed=grab('held_fixed');orig=grab('fixed');side=grab('held_direction')
    res=grab('held_sensitivity');fit=grab('sensitivity')
    response=grab('held_response_stress');base=grab('response_stress')
    fieldout=[];horizon=[];private=[]
    modes=['immediate','blend','contact']
    for i,(tag,h,h1,n) in enumerate(lock['records']):
        path,=(WD/'policy_runs').glob(tag+'_*I2-*.jsonl')
        assert sha(path)==h and sha(path.with_suffix('')/'inputs.jsonl')==h1
        b=field(i);data=decisions(i,'held_');d=data['model'];s=fixed[i]
        g=s['spans'];c,t=g['closing'];v=s['summary'];u=side[i]['events']
        rec=grab('reconstructed')[i]
        assert s['pre_identical']==c
        old=data['directions']['immediate'];new=data['directions']['contact']
        assert torch.equal(old[:c],new[:c]) and torch.equal(d['code'][:c+1],b['code'][:c+1])
        assert len(b['code'])==n
        if i<4:assert torch.equal(WIDTH_TO(b['code']),b['recorded'][:,6])
        if i==4:assert torch.equal(b['code'],d['code'])
        r=dict(episode=i+1,window=tag,log=h,inputs=h1,frames=rec['image_digest'],count=n,baseline_checked=rec['checked'],
           maximum_projection_error=rec['baseline_error'],first_close=c,index_under16=t,pre_identical=c,
           before=v['immediate']['decisions'],after=v['contact']['decisions'],lateral=side[i]['lateral'])
        r['closing']={k:v[k]['stat']['closing']['mean']for k in modes}
        r['first_six']=[v[k]['stat']['first6']['mean']for k in modes]
        r['existing_projection']={key:[len(v[k]['one_faults']),v[k]['carry_faults']]for key,k in zip(modes,modes)}
        if i<4:
            first,last=g['loss']
            assert int((d['code'][first:last]==2).sum())==last-first
            assert int((b['code'][first:last]==0).sum())==last-first
            r['gap']=dict(first=first,n=last-first,original_open=v['immediate']['open_loss'],new_open=v['contact']['open_loss'],
              open_window=u['contact']['open'],open_mm=u['contact']['open_at_obs'],send_mm=u['contact']['open_at_send'],
              relative_ms=u['contact']['relative_ms'],max_abs=v['contact']['stat']['loss']['extreme'],
              outward2=v['contact']['stat']['loss']['out'])
            r['opening_replay']=[take(j,'scale','mm','obs_at_retry','dt_ms')for j in response[i][:3]]
            r['held_replay']=[take(j,'level','n','open','cube','positive')for j in response[i][3:]]
            r['probe_ablation']=[sum(j['mm']==30 for j in base[i][:3]),sum(j['open']>0 for j in base[i][3:])]
        if i in [2,4]:
            r['loaded']={k:take(v[k]['stat']['load'],'mean','n','out','ab','extreme')for k in modes}
            r['at140_100ms']={k:u[k]['change100ms']for k in modes}
            if i==2:
                r['following']=[v[k]['last8']['y'][-1]for k in modes]
                r['gripper']=[v[k]['last8']['width']for k in ['immediate','contact']]
                r['early_revision']=orig[i]['summary']['contact']['stat']['load']['extreme']
            if i==4:
                r['stable']={k:take(v[k]['stat']['established'],'mean','n','out','ab','extreme')for k in modes}
                r['later']=take(v['contact']['stat']['rest'],'n','mean')
                r['actual_events']=list(zip([int(x) for x in (np.where(np.diff(arr(b['recorded'][:,6]))!=0)[0]+1)],
                       [int(x)for x in arr(b['recorded'][:,6])[np.where(np.diff(arr(b['recorded'][:,6]))!=0)[0]+1]]))
        fieldout.append(r)
        entry={}
        for method in ['paired','anchored']:
            z=res['choices'][i][method]
            entry[method]={}
            for region in ['close','ramp','loss','load','settled']:
                if region not in z['contact']:continue
                data0=[z[k][region]for k in modes]
                entry[method][region]=dict(counts=[u['valid']for u in data0],total=data0[0]['total'],ms=data0[0]['ms'],
                   mean=[u['estimate']['mean']for u in data0],out=[u['estimate']['out']for u in data0])
            entry[method]['earlier_ramp']=fit['choices'][i][method]['contact']['ramp']['estimate']['mean']
        horizon.append(entry)
        # Local plots only. No raw series are included in the publication files.
        ii=np.arange(max(0,c-12),min(n,c+(110 if i==4 else 63)))
        times=arr(b['send_ns']);actual=arr(b['q']);a0=pos(actual[:,:6])
        curves=[pos(arr(data['directions'][k]))-a0 for k in modes]
        row=np.c_[ii,(times[ii]-times[c])*.000001,actual[ii,6],arr(b['meas'])[ii,6],arr(b['recorded'])[ii,6],
             WIDTH[arr(b['code'])[ii]],WIDTH[arr(d['code'])[ii]],a0[ii,1],
             curves[0][ii],curves[1][ii],curves[2][ii],arr(d['prob'])[ii]]
        private.append(dict(i=i,region=g,points=row.round(4)))
    assert sum(x['count']for x in fieldout)==1958 and sum(x['baseline_checked']for x in fieldout)==1254
    return results,fieldout,dict(calibration=res['cal'],order=modes,trials=horizon),private
def WIDTH_TO(code):return torch.as_tensor(WIDTH[arr(code)])
if __name__=='__main__':
    a,b,c,d=reduce_eval()
    for key,row in [('evidence',a),('outcomes',b),('horizon',c),('curves_private',d)]:
        if 'verify'in sys.argv:
            assert read(D/(key+'.json'))==json.loads(json.dumps(row,default=py)),key
        else:save(key+'.json',row)
    log('PASS',len(b),sum(t['count']for t in b),sum(len(t['points'])for t in d))
