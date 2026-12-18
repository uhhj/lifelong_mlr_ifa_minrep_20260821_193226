"""Replay A0--A3 on the archived I2 frames. All sensor streams are off-policy."""
from extract import *
MM=np.array([5,30,55])
def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def first(mask):
    return int(mask.argmax()) if mask.any() else None
def time_ms(t,k,j):
    return round(float(t[k]-t[j])*1000.,3) if k is not None else None
def recovery(seq,target):
    correct=seq==target
    j=first(correct)
    return [int(j is not None),int(j is not None and correct[j:].all()),int(j is not None and j<6)]
def decode_main(u,db,matched):
    x=db['x'][0:1]
    w=observations(x)
    z=encode_seq(u.m,x,w)
    route=db['route'][0:1] if matched else None
    states,stage=u.decode(z,w,db['stage'][0:1],db['times'][None],route=route)
    g=MM[array(states[0,1:,0]).astype(int)]
    return z,states,g,array(stage[0])

def fork(u,db,matched,z,states,start,stop,mode=0,override=None,omit=0):
    # The observed prefix, GRU state, last switch time, preceding targets and
    # width at the last edge all come from this same model before the new branch.
    r=slice(start,stop)
    x=db['x'][mode,r][None]
    w=observations(x)
    t=db['times'][r][None]
    feat=db['stage'][mode,r][None]
    route=db['route'][mode,r][None] if matched else None
    zf=encode_seq(u.m,x,w,z[:,start-1])
    prior=states[:,start]
    if override is not None:
        before=states[:,start-1]
        q0=observations(db['x'][mode,start-1:start])
        prior=advance(before,torch.full_like(before[:,0],override),db['times'][start-1:start],q0[:,0])
    force=None
    if omit:
        force=-torch.ones_like(t)
        force[:,:omit]=-2
    path,_=u.decode(zf,w,feat,t,prior,route,force)
    return MM[array(path[0,1:,0]).astype(int)],zf,path

def retry_open(u,db,matched,reference,path,zf,j,obj):
    # Replicate the archived +6 single wrong-previous-target perturbation.
    before=path[:,5]
    prior=advance(before,torch.full_like(before[:,0],obj),db['times'][j+5:j+6],
        observations(db['x'][1,j+5:j+6])[:,0])
    sl=slice(j+6,j+18)
    route=db['route'][1,sl][None]if matched else None
    retry,_=u.decode(zf[:,6:18],observations(db['x'][1,sl][None]),db['stage'][1,sl][None],
        db['times'][sl][None],prior,route)
    return MM[array(retry[0,1:,0]).astype(int)]

def evaluate_record(u,db,i,matched,ref):
    z,states,g,stage=decode_main(u,db,matched)
    cmd=array(db['cmd']);e=archived.boundaries(cmd)
    t=array(db['times']).astype(float);w=array(db['width'])
    k=int(e[0]);early=g[:k]!=55
    stats=runs(early);dur=stats[:,1]-stats[:,0]
    out=dict(i=i,n=len(g),first_close_ref=k,early=int(early.sum()),
        switches=int(np.count_nonzero(np.diff(g[:k]))),spans=len(stats),single=int((dur==1).sum()),
        longest=int(dur.max()) if len(dur)else 0,
        first_ms=time_ms(t,first(early),k),outside_6=int(early[:-6].sum()),
        last_30=int(early[-30:].sum()),starts_stage0=int((stage[stats[:,0]]==0).sum()),
        turns=int(np.count_nonzero(np.diff(np.r_[55,g]))))
    orig=ref[i]
    exact=matched and u.m.name=='A0'
    if exact:
        assert np.array_equal(g,archived.goals(orig))
        assert orig['early']==out['early'] and orig['switch']==out['switches']
    if i<3:
        out['first_target_in_available']=bool(np.any(g[k:k+18]==5))
        return out,g
    for obj,(key,(c,j,b)) in enumerate(archived.profile(e).items()):
        target=int(MM[obj]);next_target=int(MM[1-obj])
        ready=c+(18 if obj==0 else 15)
        stop=min(b,j+45);size=stop-j
        missed=not bool((g[c:ready]==target).any())
        hold=g[ready:j]
        held=int((hold==target).sum())
        bad=int(((hold!=target)&(hold!=55)).sum())
        lost=int(((hold==55)&(g[ready-1:j-1]==target)).sum())
        error=first(hold==55)
        wrong_ms=time_ms(t,ready+error,j)if error is not None else None
        frozen,zf,path=fork(u,db,matched,z,states,j,stop,1)
        real=g[j:stop]
        rise=first(w[j:stop]-w[j]>=1.)
        if rise is None:rise=size
        def analyze(seq):
            op=seq==55
            fresh=op&np.r_[g[j-1]!=55,~op[:-1]]
            hit=first(op)
            rev=first((~op)&(np.cumsum(op)>0))
            return dict(opened=hit is not None,before_rise=bool(fresh[:rise].any()),
                delay_ms=time_ms(t,j+hit,j)if hit is not None else None,
                reverse=rev is not None,after_ms=time_ms(t,j+rev,j+hit)if rev is not None else None,
                target=int(seq[rev])if rev is not None else None,
                episodes=int(len(runs((~op)&(np.cumsum(op)>0)))),
                reversed_before_rise=bool(rev is not None and rev<rise))
        normal=analyze(real);probe=analyze(frozen)
        qualified=bool(not missed and held==len(hold) and probe['before_rise'])
        release_ok=bool(qualified and normal['opened'] and not normal['reverse'])
        strict=bool(release_ok and not probe['reverse'])
        c_retry=fork(u,db,matched,z,states,c+6,ready,override=2)[0]
        o_retry=retry_open(u,db,matched,ref,path,zf,j,obj)
        # A second perturbation suppresses all transitions over the first six rows.
        c_delayed=fork(u,db,matched,z,states,c,ready,override=2,omit=6)[0][6:]
        o_delayed=fork(u,db,matched,z,states,j,j+18,1,override=obj,omit=6)[0][6:]
        recovered=[recovery(seq,goal)for seq,goal in [(c_retry,target),(o_retry,55),
            (c_delayed,target),(o_delayed,55)]]
        next_ok=any((g[r:r+8]==next_target).all() for r in range(b-8,min(b+16,len(g)-7)))
        vc=first(g[c:ready]==target)
        full_grasp=bool(vc is not None and (g[c+vc:j]==target).all())
        stable_pre=bool((g[c-30:c]==55).all())
        firstopen=first(g[j:b]==55)
        extended=bool(firstopen is not None and j+firstopen<b-6 and (g[j+firstopen:b-6]==55).all())
        item=dict(missed=missed,grasp_reversals=int(((g[c:ready-1]==target)&(g[c+1:ready]==55)).sum()),
            late_window_false_close=int((g[c-30:c]!=55).sum()),
            ready_hold=len(hold),held=held,wrong_width=bad,lost=lost,early_open_ms=wrong_ms,
            rise=rise,active=qualified,normal=normal,frozen=probe,retry=recovered,
            post_ok=release_ok,strict=strict,next_ok=bool(next_ok),extended=extended,
            full=bool(strict and full_grasp and stable_pre and next_ok and extended))
        if exact:
            old=orig['handle' if obj==0 else 'cube']
            assert all(item[q]==old[p] for q,p in [('missed','missed'),('held','held_target'),('lost','lost'),
                ('wrong_width','wrong_target'),('active','qualified'),('rise','rise'),('grasp_reversals','grip_reversals')])
            assert normal['reverse']==old['real']['reclose'] and probe['reverse']==old['fixed']['reclose']
            assert first(c_retry==target)==old['retry_close'] and first(o_retry==55)==old['retry_open']
        out[key]=item
    return out,g

def aggregate(rows):
    objs={}
    for key in ['handle','block']:
        seg=[r[key]for r in rows[3:]]
        total={name:sum(int(r[name])for r in seg) for name in ('missed','grasp_reversals',
               'ready_hold','held','wrong_width','lost','active','post_ok','strict','next_ok','full')}
        total.update(qualified_reverse=sum(r['active']and r['normal']['reverse']for r in seg),
             qualified_frozen_reverse=sum(r['active']and r['frozen']['reverse']for r in seg),
             all_reverse=sum(r['normal']['reverse']for r in seg),all_open=sum(r['normal']['opened']for r in seg),
             all_reverse_count=sum(r['normal']['episodes']for r in seg),late_stable=sum(r['extended']for r in seg),
             early_open_rows=sum(r['ready_hold']-r['held']-r['wrong_width'] for r in seg),
             trials=len(seg),pre_30=sum(r['late_window_false_close']for r in seg),
             retry=np.sum([r['retry']for r in seg],axis=0).tolist())
        objs[key]=total
    summary={k:sum(y[k] for y in rows)for k in ['n','early','switches','spans','single','outside_6','last_30','turns','starts_stage0']}
    summary.update(episodes_with_early=sum(y['early']>0 for y in rows),
       episodes_outside_6=sum(y['outside_6']>0 for y in rows),
       sustained_early=sum(y['longest']>=3 for y in rows),pre=sum(y['first_close_ref']for y in rows),
       longest=max(y['longest']for y in rows))
    for k in ['strict','post_ok','full','active','next_ok']:
        summary[k+'_both']=sum(y['handle'][k]and y['block'][k]for y in rows[3:])
    summary.update(objs)
    return summary
@torch.inference_mode()
def evaluate(s):
    ch.setup();signed=audit_run(s)
    ctx=init_stage(s)
    manifest=read(ROOT/'field_index.json')
    assert manifest['lock']==signed
    ref=read(CHAIN/'comparison.json')['chain']
    info=dict(lock=signed,index=sha(ROOT/'field_index.json'))
    paths={}
    for k in ['A0']+ORDER:
        u=Runner(selected_model(k,ctx))
        for variant in ['matched','causal']:
            records=[]
            for i,meta in enumerate(manifest['logs']):
                p=ROOT/f'field_{i}.pt'
                assert sha(p)==meta['private_hash']
                db={n:v.cuda()for n,v in load(p).items()}
                arm=digest(array(db['arm']))
                assert arm==meta['arm_sha']
                result,path=evaluate_record(u,db,i,variant=='matched',ref)
                assert digest(array(db['arm']))==arm and set(path)<={5,30,55}
                paths[k+'_'+variant+str(i)]=path
                if variant=='causal':
                    base=paths[k+'_matched'+str(i)]
                    result['changes']=int((path!=base).sum())
                    result['binary_changes']=int(((path==55)!=(base==55)).sum())
                records.append(result)
            key=k+'_'+variant
            out=dict(records=records,totals=aggregate(records))
            dump('field_'+key,out)
            info[key]=sha(ROOT/('field_'+key+'.json'))
            print(key,out['totals']['early'],out['totals']['active_both'],out['totals']['strict_both'],flush=True)
    np.savez(ROOT/'paths_private.npz',**paths)
    info['paths']=sha(ROOT/'paths_private.npz')
    assert audit_run(s)==signed
    dump('replay',info);print('done',flush=True)
if __name__=='__main__':evaluate(Path(sys.argv[1]))
