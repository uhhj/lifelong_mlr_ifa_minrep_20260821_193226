"""Assemble split-pure motion contexts and paired aperture perturbations."""
from lineage import *
from features import shifted
from support import source as history
from latent import state_layers

# Training and audit annotations only. No runtime transition logic.
REAL,FIELD,MISSED,EMPTY_REAL,AUG_ON,AUG_OFF,AUG_NEAR,AUG_EDGE,AUG_LATE=range(9)
def roots(sp):
    groups=source(sp)
    data=inc.cached(3,sp)if sp!='test'else load(previous.PRE/'heldout_inputs.pt')
    v=data['feature'][data['index']][:,:,1:3].half().contiguous()
    assert len(v)==sum(len(r['q'])for r in groups if r['source']==0)
    pix=[v]+[g['vis'].reshape(-1,8,2,512).half()for g in groups if g['source']]
    if sp!='test':
        events={e['group']:e for e in priv(sp+'_events')}
        for g in groups:
            if g['source']!=1:continue
            e=events[g['group']]
            assert e['source']==sha(history(e['tag']))
            c,k,p,stable,o,_,clear=e['landmarks']
            g['tag'][c:p]=CLOSE
            g['tag'][p:o]=PULL
            g['tag'][o:clear]=OPEN
            assert np.all(np.diff(g['j'])==1)
        for j,g in enumerate(load(PRIOR/'loss_examples.pt')):
            info=priv('loss_examples')['sources'][j]
            if (info['role']=='train')!=(sp=='train'):continue
            v=g['vis'].view(-1,8,2,512).half()
            pix.append(v)
            n=len(v);a=numpy(g['hist'])
            assert n==info['n'] and g['name']==info['tag'] and (a[:,-1,6]<6.).all()
            groups.append(dict(group=300+j,source=EMPTY_REAL,hist=a,j=np.arange(n),q=a[:,-1],
                    z=g['z'],tag=np.full(n,FREE),ok=np.ones(n,bool),valid=np.ones(n,bool),future=a[:,-1,:6]))
    def cat(k):return np.concatenate([g[k]for g in groups])
    q=cat('q').astype('f');hist=cat('hist').astype('f')
    t=cat('tag')
    src=np.repeat([g['source']for g in groups],[len(g['q'])for g in groups]).astype('int64')
    z=torch.cat([g['z']for g in groups]).float()
    assert np.max(abs(hist[:,-1]-q))<.0001 and torch.isfinite(z).all()
    images=torch.cat(pix)
    assert images.shape==(len(hist),8,2,512)
    index=np.repeat([g['group']for g in groups],[len(g['q'])for g in groups])
    return dict(h=hist,t=t,src=src,group=index,q=q,j=cat('j'),future=cat('future'),
           valid=cat('valid').astype(bool),ok=cat('ok').astype(bool),z=z,vis=images)
def build(sp):
    rng=np.random.default_rng({'train':44103,'val':77159,'test':93113}[sp])
    r=roots(sp);n=len(r['q'])
    h=r['h'];x=fk(r['q'][:,:6])[0]
    on=(r['src']==FIELD)|(r['src']==REAL)
    good=r['valid']&r['ok']
    pull=np.flatnonzero(on&good&(r['t']==PULL)&(r['q'][:,6]<18.)&(x[:,1]>35.))
    early=np.flatnonzero(good&(r['t']==APP)&(x[:,1]>103.)&(x[:,1]<198.))
    edge=np.flatnonzero(on&good&((r['t']==CLOSE)|(r['t']==OPEN)))
    later=np.flatnonzero(on&good&(r['t']==LATE))
    meta=[]
    def add(typ,idx,hist,stage,variant,age=0,pair=-1):
        assert len(idx)>0 and np.isfinite(hist).all()
        meta.append(dict(row=idx,typ=np.broadcast_to(typ,len(idx)),h=hist.astype('f'),
          stage=np.broadcast_to(stage,len(idx)),variant=np.full(len(idx),variant),
          age=np.broadcast_to(age,len(idx)),pair=np.broadcast_to(pair,len(idx))))
    add(r['src'],np.arange(n),h,r['t'],0)
    if sp!='test':
        serial=0
        for mode in range(7):
            ix=pull
            q=h[ix].copy()
            if mode:
                q,_=shifted(q,r['t'][ix],mode,rng)
            count=len(q)
            # Matched pairs have the very same joint history and both views.
            # The sign and onset of aperture change are varied independently.
            target=rng.uniform(8.4,15.7,(count,1))
            if mode==0:target.fill(12.)
            q[:,:,6]=target+rng.normal(0,.18,(count,8))
            absent=q.copy()
            age=rng.choice([1,2,3,4,5,6,7,8],count,p=[.03,.07,.1,.1,.1,.1,.1,.4])
            if mode==0:
                q[:,:,6]=12.
                age[:]=8
            where=np.arange(8)[None,:]>=8-age[:,None]
            low=rng.uniform(4.2,6.3,(count,1))+rng.normal(0,.13,(count,8))
            if mode==0:low[:]=5.
            absent[:,:,6]=np.where(where,low,q[:,:,6])
            ids=serial+np.arange(count);serial+=count
            add(AUG_ON,ix,q,PULL,mode+1,age,ids)
            add(AUG_OFF,ix,absent,FREE,mode+1,age,ids)
        for variant in range(1,7):
            mix,_=shifted(h[early],r['t'][early],variant,rng)
            add(AUG_NEAR,early,mix,APP,variant)
        for variant in (1,2,3,4):
            mix,_=shifted(h[edge],r['t'][edge],variant,rng)
            add(AUG_EDGE,edge,mix,r['t'][edge],variant)
        # Preserve naturally occurring later movements even at small openings.
        if len(later):
            idx=rng.choice(later,min(len(later),5000),replace=False)
            alter=h[idx].copy()
            alter[:,:,6]+=rng.normal(0,.5,(len(idx),1))
            add(AUG_LATE,idx,alter,LATE,1)
    doc={k:np.concatenate([v[k]for v in meta])for k in meta[0]}
    feat=r.pop('vis');z=r.pop('z')
    row=doc['row']
    assert len(set(doc['pair'][doc['pair']>=0]))*2==sum(doc['pair']>=0)
    left=doc['typ']==AUG_ON;right=doc['typ']==AUG_OFF
    for name in ['row','pair','variant','age']:assert np.array_equal(doc[name][left],doc[name][right])
    assert np.array_equal(doc['h'][left,:,:6],doc['h'][right,:,:6])
    assert (r['ok'][row[n:]]&r['valid'][row[n:]]).all()
    info={k:torch.from_numpy(np.asarray(v).copy())for k,v in doc.items()}
    info.update({k:torch.from_numpy(v.copy())for k,v in r.items() if k not in ('t','h')})
    info['original']=z
    savept(sp+'_inputs',info)
    savept(sp+'_images',feat)
    result=dict(contexts=n,all=len(row),pairs=int(left.sum()),stage=np.bincount(doc['stage'],minlength=7),
             types=np.bincount(doc['typ'],minlength=9),width=stats(doc['h'][doc['typ']==REAL,-1,6]),
             identifier=sig(np.stack([row,doc['typ'],doc['stage'],doc['variant'],doc['pair']],1)),
             hashes=[sha(OUT/(sp+'_'+s+'.pt'))for s in ('inputs','images')])
    save(sp+'_stats',result);print(sp,result,flush=True)
    return result
def load_bank(sp,images=False):
    k=sp+('_images'if images else '_inputs')
    assert sha(OUT/(k+'.pt'))==val(sp+'_stats')['hashes'][int(images)]
    return load(OUT/(k+'.pt'))
if __name__=='__main__':
    prep(False)
    for sp in ('train','val','test'):build(sp)
    assert clean();print('PASS',flush=True)
