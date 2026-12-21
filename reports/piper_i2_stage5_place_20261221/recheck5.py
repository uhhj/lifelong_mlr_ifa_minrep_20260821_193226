"""Final read-only recomputation using only local recordings and frozen assets.
No sensor access, no writes to previous jobs and no UI changes."""
from release5 import *
from replay5 import old_decisions,band
from transport5 import sent_rows
from datetime import datetime,timezone
def source_check():
    a=get('audit')
    assert a['config']==state()['config'] and a['artifacts']==hashes()
    m=equipment();paths=sorted(D.glob('*.py'))
    scripts={p.name:sha(p)for p in paths}
    assert sha(D/(KEY+'.pt'))==m['package']
    assert a['split']==sha(C/'metadata.json')and a['index']==sha(I/'windows.npz')
    c=get('choice')
    assert c['source']==sha(D/'audit.json')
    r=[]
    for f in ['ranked','rank_separation','rank_confirm']:
        assert sha(D/(f+'.json'))==c['valid'][f] and get(f)['sp']=='val'
        r.extend(get(f)['rows'])
    win=max(r,key=lambda v:v['ranking'])
    assert win['name']==c['tag'] and win['step']==c['step'] and win['sha']==m['head']
    evidence={};names=set()
    for k in c['boards']:
        assert sha(D/(k+'.json'))==c['valid'][k]
        board=get(k);assert board['sp']=='val'
        for q in board['rows']:
            t=q['name'];j=q['step'];names.add(t)
            train=get('training_'+t);smoke=get('training_smoke_'+t)
            assert train['data_sha']==smoke['data_sha']==get('place_train')['private']
            assert train['sp']=='train'and train['count']==50 and smoke['updates']==12 and smoke['grad']>0
            assert train['updates']==2400 and j%300==0 and train['batch']==768
            assert sum(train['draws'])==train['batch']*train['updates']
            assert sha(model_file(t,j))==train['saved'][str(j)]==q['sha']
            if t not in evidence:
                evidence[t]=dict(family=t,seed=train['seed'],updates=train['updates'],batch=train['batch'],
                  initial=train['initial'],draws=train['draws'],training=sha(D/('training_'+t+'.json')),smoke=smoke['updates'],
                  parameters=train['parameters'],rows=train['rows'],gradient=smoke['grad'],peak_mib=train['peak'],time_s=train['seconds'])
    assert len(names)*8==c['n']==152 and len(r)==c['shortlist']==45
    counts={}
    for sp in ['train','val','test']:
        b=bank(sp)
        assert get('place_'+sp)['valid_hash']==digest(b['valid'])
        idx=b['j'][b['valid']]
        assert len(idx)==len(set(idx.tolist()))
        assert len(idx)==get('place_'+sp)['usable']
        a0=banks();g=np.r_[0,np.cumsum(a0['gap_after'].astype(int))];inv=np.r_[0,np.cumsum(~a0['gripper_valid'].astype(bool))]
        assert (g[idx]==g[idx+3]).all()and(inv[idx]==inv[idx+4]).all()
        counts[sp]=len(idx)
    log=get('release_forward')
    assert log['package']==m['package']==get('release_field')['sha']==get('release_sim')['sha']
    return dict(scripts=scripts,inputs=a,checks=evidence,counts=counts,head=c['sha'],package=m['package'],
          updates=sum(s['updates']for s in evidence.values()),picked_training=get('training_'+c['tag'])['sampler'],
          ranks=[dict(tag=x['name'],step=x['step'],score=x['ranking'])for x in sorted(r,key=lambda a:-a['ranking'])],
          build='release5.OfflinePredictor')
def rawband(u,t,lo,hi):
    # Separate spectral implementation using a direct DFT, not the archived metric arrays.
    z=np.arange(lo,hi-.0005,.005)
    a=np.stack([np.interp(z,t,q)for q in u.T],1)
    n=len(z);w=.5-.5*np.cos(2*np.pi*np.arange(n)/(n-1))
    f=np.arange(n//2+1)*200./n
    X=np.c_[z,np.ones(n)];a=a-X@np.linalg.lstsq(X,a,rcond=None)[0]
    f=f[(f>=4-1.e-8)&(f<=10+1.e-8)]
    weights=np.exp(-2j*np.pi*f[:,None]*np.arange(n)*.005)
    return np.sqrt((abs(weights@(w[:,None]*a))**2).sum(0)*2/(n*(w@w)))
def one(i):
    b=cached(i);x=field_data(b);m=restore()
    y=blended(b,x,m)['smoothed']
    k=get('release_field')['records'][i]
    e=get('release_forward')['records'][i]
    assert e['vector']==digest(y)==k['candidate_sha']and e['log']==HASH[i]
    assert np.array_equal(y,np.load(D/f'chosen{i}.npz')['final'])
    assert np.all(y[:x['pick']+1,6]==b['p'][:x['pick']+1,6])
    assert np.array_equal(y[:k['begin']],b['p'][:k['begin']])
    full=dispatch(b,y);old=dispatch(b,b['p'])
    assert np.allclose(full,np.load(D/f'chosen{i}.npz')['chrono'],atol=1.e-10,rtol=0)
    assert np.max(abs(old_decisions(i,b)-b['sent']))<1.e-8
    c=x['pick'];t=b['t'];errs=[]
    for name,target in [('parent',old),('emulated',full)]:
        for timewin,l,r in [('grasp',t[c]-.60,t[c]+.40),('payload',t[c],t[c]+3.)]:
            z=rawband(np.c_[pose(target[:,:6])[:,0],np.rad2deg(target[:,:6])],t,l,r)
            ref=k['oscillation'][name][timewin]
            errs.append(np.max(abs(z-np.r_[ref['x'],ref['joints']])))
    err=max(errs)
    assert err<1.e-7,err
    lo,hi=k['actual'];s=np.arange(lo,hi)
    motion={}
    for key,target in [('parent',old),('new',full)]:
        a=pose(target[s,:6])[:,:3]-pose(target[s-1,:6])[:,:3]
        g=x['goal'][s,:2]-pose(b['meas'][s,:6])[:,:2]
        proj=(g*a[:,:2]).sum(1)/np.linalg.norm(g,axis=1)
        motion[key]=dict(n=len(a),toward=int(sum(proj>0)),away=int(sum(proj<0)),mean=proj.mean(),xyz=a.mean(0))
    for key,target in [('parent',b['p']),('final',y)]:
        err1=band(b,target,x,s)
        assert err1['toward']==k['actions']['requested'][key]['toward']
    index=int(k['begin'])
    gap=np.rad2deg(abs(np.diff(full[:,:6],axis=0)))
    ref=np.rad2deg(abs(full[:-1,:6]-b['meas'][1:,:6]))
    return dict(n=len(full),dft=err,old_error=np.max(abs(old_decisions(i,b)-b['sent'])),chronological=motion,
                prefix=index,source=get('record'+str(i))['private'],stream=e['stream'],payload_sha=sha(D/f'chosen{i}.npz'),
                largest_deg=gap.max(),previous_gap_deg=ref.max(),camera_to_send_ms=np.percentile((t-b['cam'])*1000,[50,95,100]))
def main():
    init()
    q=source_check();r=[one(i)for i in range(3)]
    assert sum(v['n']for v in r)==2228
    assert get('release_sim')['sha']==q['package']
    assert all(v['dispatch']['ok']for v in get('release_forward')['records'])
    assert state()['config']==q['inputs']['config']
    q.update(rechecks=r,utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),state=state())
    out('reviewed',q)
    emit('PASS',q['updates'],q['counts'],[float(x['dft'])for x in r])
if __name__=='__main__':main()
