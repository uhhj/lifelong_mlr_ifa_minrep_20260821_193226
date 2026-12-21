"""Recompute release/transfer metrics, protected parameters and the existing USB split offline."""
from paired_path import *
from scene35 import width
from i2_m6_motion import split_goal
from i2_m5_motion import OpenObserver
from calibrate35 import risk
from stable35 import robustness
def dispatch(v,i):
    p,d=record(i);source=rows(p)
    events=[t for t in source if t.get('sent')]
    s=next(t['mono_ns']for t in source if t['event']=='start')
    y=v['candidate'];stage=v['route'].copy()
    stage[v['active']&(y[:,6]==30.)]=4
    prev=None;watch=OpenObserver();writes=[]
    for t,part,mm in zip(events,stage,y[:,6]):
        request=split_goal(5. if mm<50 else 55.,prev,int(part),30.)
        assert request==mm
        g=t['gripper_at_image']
        ev=watch.update(t['send_started_ns']*1e-9,request,g['stamp_ns'],t['q'][6],g['current_ma'],g['status'])
        if request!=prev or ev:
            writes.append([round((t['send_started_ns']-s)/1e9,4),int(mm),ev[0] if ev else 'dispatch'])
        prev=request
    assert len(y)==len(events)
    return writes
def scenes(i):
    p,d=record(i);src=rows(p)
    q=[x for x in src if x.get('sent')]
    def points(j):
        w=[width(cv2.imread(str(d/q[t]['images']['scene'])))for t in range(j-5,j+1)]
        return float(np.nanmedian(w))if np.isfinite(w).sum()>=3 else None
    a=[]
    for fn in ('field','path_field','pair_field'):
        r=read(D/(fn+'_%s.json'%i))
        a.append(dict(t=r['releases'][0]['sec'],gap=points(r['releases'][0]['idx']),pull=r['releases'][0]['pull_mm'])if r['releases']else None)
    return a
def check():
    lock=read(D/'pair_lock.json');cfg=lock['settings']
    assert cfg==json.loads(json.dumps(audit()))
    assert station()==read(D/'incident.json')['station']
    assert cfg['config']==[5,30,55,30,'pika_usb17']
    mods=read(D/'stable_board.json')
    assert mods['order'][0]=='pair'
    for key,board,score,tag in [('lock','selection','score','selected'),('path_lock','path_scores','robust_metric','model'),('pair_lock','pair_board','choice','model')]:
        db=read(D/(board+'.json'));a=read(D/(key+'.json'))
        w=db.get('scores',db.get('board'))
        assert min(w,key=lambda k:(w[k][score],k))==a[tag]
    inputs=read(D/'pair_field.json')
    assert inputs['locked']==lock['sha']==read(D/'pair_response.json')['model']==read(D/'pair_sensitivity.json')['locked']
    dst=read(D/'pair_checks.json')
    stats={}
    net=chosen('pair')
    assert robustness(net,data('val'))==mods['scores']['pair']
    for sp in ('val','test'):
        a=data(sp);rz=risk(net,a);assert rz==dst[sp]
        t=banks()['stamps_ns'];d=demo(sp)
        delta=[];pairs=read(D/'pair_retention.json')[sp]['episodes']
        for m,e,r in zip(rz['rows'],array(d['edges']),pairs):
            b=int(e[1])
            assert m['f']==r['intent_frame']
            delta.append([(int(t[b+m[k]])-int(t[b]))*1.e-6 for k in ('baseline','f')])
        stats[sp]=dict(before_ms=np.mean(np.abs(delta),0)[0],after_ms=np.mean(np.abs(delta),0)[1],
            same_block=sum(r['original']['pick']==r['candidate']['pick']and r['original']['place']==r['candidate']['place']for r in pairs),
            grip_diff=sum(r['after_grip_disagreements']for r in pairs),max_rad=max(r['after_peak_joint_rad']for r in pairs),
            windows=sum(r['after_frames']for r in pairs),old_frames=rz['parent_mae'],new_frames=rz['mae'],exit_frames=rz['exit_mae'])
    trials=[]
    for i,r in enumerate(inputs['trials']):
        p=D/f'pair_{i}.npz';assert sha(p)==r['private_digest']
        z=dict(np.load(p,allow_pickle=False));n=len(z['dt']);a=z['candidate'];b=z['base']
        assert n==r['n'] and decisions(a[:,6],z['dt'])==r['new']
        assert decisions(b[:,6],z['dt'])==r['events']
        k=r['prefix']
        assert np.array_equal(a[:k],b[:k])
        if i==0:assert n==k and np.unique(a[:,6]).tolist()==[55.]
        if i==2:assert np.array_equal(a[:215],b[:215]) and np.all(a[k:,6]==55.)
        if i==3:assert n==k and np.array_equal(a,b)
        before=np.flatnonzero(z['prev']);after=np.flatnonzero(z['active'])
        full=np.flatnonzero((z['active'])&z['prev'])
        same=abs(a[full,:6]-b[full,:6]).max() if len(full)else None
        trials.append(dict(id=i+1,n=n,raw=r['raw'],base=r['events'],new=r['new'],prefix=k,release=r['releases'],
          transfer=r['transfers'],before_pick=z['dt'][before[0]]if len(before)else None,after_pick=z['dt'][after[0]]if len(after)else None,
          byte_equal_head_count=r['exact_prefix'],intersection=len(full),overlap_rad=same,dispatch=dispatch(z,i),image_hash=r['input_hash'],
          baseline_log_n=r['checked_vs_log'],max_rad=r['axis_max_rad'],max_logit=r['logit_max'],
          developing=scenes(i) if i in (1,2) else []))
    src={p.name:sha(p)for p in sorted(D.glob('*.py'))}
    out=dict(utc=stamp(),verified=cfg,weights=lock['sha'],bytes=(D/(lock['model']+'.pt')).stat().st_size,chosen=lock['model'],
        field=trials,check=stats,unchanged_files=205,hardware_commands=0,baseline_reproduced=sum(t['baseline_log_n']for t in trials),
        windows=sum(t['n']for t in trials),code=src,log_hashes=ORIG,mode='offline',installed=False)
    assert out['windows']==2526 and out['baseline_reproduced']==1822
    return out
if __name__=='__main__':
    init();torch.set_num_threads(1)
    with torch.no_grad():out=check()
    if '--verify'in sys.argv:
        test=read(D/'verified.json')
        assert out.pop('utc')and test.pop('utc')
        assert test==json.loads(json.dumps(out,default=js))
    else:
        save('verified',out)
        save('candidate',dict(utc=out['utc'],frozen=out['verified'],weights=out['weights'],file=out['chosen']+'.pt',
            installed=False,source=sha(D/'verified.json'),adapter='offline_adapter.Replay',load_head="paired_path.chosen('pair')"))
    print('PASS',out['windows'],out['check'])
