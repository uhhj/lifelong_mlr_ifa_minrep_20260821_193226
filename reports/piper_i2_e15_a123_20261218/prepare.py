"""Offline I2 data. No robot or station writes. Training data and features stay private."""
from pathlib import Path
import numpy as np, torch, sys, json, hashlib, os, time
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
CHAIN=ROOT.parent/'i2_e15_chain_20261218'
DIAG=ROOT.parent/'i2_e15_diagnosis_20261218'
sys.path.insert(0,str(CHAIN))
sys.path.insert(0,str(DIAG))
import archived
import chain_utils as ch
from chain_utils import details,read,sha,load,CACHE,INC,CP,PIN,features,branches
A0='9429b2e2411e4b32003c999ff0aa2cfd2b08332e14ec7e03d419809b626c1007'
PARENT='9134852d17bd14d84b29c2b5e503bd9dd6e282b52721b276a3a4d69750302fb2'
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def js(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def dump(k,x):
    path=ROOT/(k+'.json')
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(x,default=js,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
    tmp.replace(path)
def private(k,x):
    p=ROOT/(k+'.pt')
    tmp=p.with_suffix('.writing')
    torch.save(x,tmp)
    tmp.replace(p)
    return sha(p)
def check():
    ch.audit()
    archived.validate()
    assert sha(CHAIN/'chain.pt')==A0 and sha(archived.REC/'recovery.pt')==PARENT
    assert read(CHAIN/'selection.json')['best']['epoch']==18
    assert sha(CP)==PIN
def station_audit(s):
    station=read(archived.PREV/'manifest.json')['station']
    station.update({'i2_m6.py':'849a22171c1884b350e4942e10ab0aaed30a3f480f83729f07c8056224d08cda'})
    assert all(sha(s/k)==v for k,v in station.items())
    return station
def init_stage(s):
    hashes=station_audit(s)
    sys.path.insert(0,str(s))
    import i2_cube_m3 as cube
    from i2_m6 import repair
    import cv2
    cv2.setNumThreads(1)
    spec=next(p['cube_m3']for p in read(s/'profiles.json').values()if p.get('incremental_i2'))
    bundle=s.parent/spec['path']
    assert all(sha(bundle/k)==v for k,v in spec['sha256'].items())
    can=cube.Candidate(bundle)
    return cube,repair,can,spec['sha256']

def make_stages(ctx,first,wrist,obs,episodes):
    cube,repair,m,_=ctx
    goals=np.zeros((len(obs),2))
    for (ids,_,_),a in zip(episodes,first):
        pts=np.stack([cube.top(x)for x in a])
        good=pts[np.isfinite(pts).all(1)]
        uv=np.median(good,axis=0)if len(good)else m.norm['uv']
        goals[ids]=(cube.design(uv[None])@m.norm['beta'])[0]
    rows=np.stack([repair(v) for v in obs])
    pos=cube.fk(rows[:,-1,:6].astype(float))[0]
    vel=pos-cube.fk(rows[:,0,:6].astype(float))[0]
    visual=np.stack([cube.wrist(x)for x in wrist])
    def build(q):
        # I2 M3 takes the preceding 1, 8, 24, 48 close intentions.
        # These four terms are inserted causally in the recurrent decoder.
        arr=cube.feats(pos,vel,q,np.zeros((len(q),4)),goals)
        assert arr.shape==(len(q),26) and (arr[:,21:25]==0).all()
        return np.column_stack([arr,visual])
    raw=build(rows)
    for i in range(0,len(obs),73):
        a=cube.features(np.array([[wrist[i],wrist[i]]]),rows[i],goals[i],[])
        assert np.max(np.abs(raw[i]-a))<1e-5
    def add_state(q):
        a=build(np.stack([repair(v)for v in q]))
        return torch.from_numpy(((a-m.norm['center'])/m.norm['scale']).astype('f'))
    return add_state

def info(sp):
    d=details(sp)
    ix=d['idx'];z=d['j'];ok=d['ok'];gap=np.load(CACHE/'gap_after.npy')
    t=np.load(CACHE/'stamps_ns.npy')
    rows=len(t)
    spec=read(INC/'index.json')['splits']['I2'][sp]
    assert len(z)==spec['windows'] and sum(~ok)==spec['masked']
    valid=(ix[:,:-1]<rows)&(ix[:,1:]<rows)
    assert np.all(np.diff(ix,axis=1)[valid]==1)
    assert not gap[ix[:,:-1][valid]].any()
    assert (z<rows).all() and len(set(z.tolist()))==len(z)
    meta=[e for e in read(CACHE/'metadata.json')['episodes'] if e['split']==sp]
    matches=[]
    indices=[]
    tsec=np.zeros(len(z),'f')
    stages=np.zeros(len(z),int)
    for (k,edges,_),m in zip(d['es'],meta):
        a=ix[k];b=a[a<rows]
        assert b.min()>=m['start'] and b.max()<m['stop']
        assert (np.diff(z[k])>0).all() and (np.diff(t[z[k]])>0).all()
        tsec[k]=(t[z[k]]-t[z[k[0]]])/1e9
        # Auxiliary labels only. A3 never receives stage labels as input.
        c,j,x,l,b=edges[:5]
        stages[k]=np.searchsorted([c,c+18,j,j+18,x,x+15,l,l+18,b],z[k],side='right')
        indices.append(k)
        matches.append(int(np.isin(edges,z[k][ok[k]]).sum()))
    assert np.array_equal(np.concatenate(indices),np.arange(len(z)))
    desc=dict(episodes=len(meta),windows=len(z),valid=int(ok.sum()),masked=int((~ok).sum()),
         windows_sha=spec['windows_sha'],prefix=spec['prefix'],events=sum(len(e)for _,e,_ in d['es']),
         valid_events=sum(matches),n_jumps=int(sum((np.diff(z[k])>1).sum() for k in indices)),
         time_hash=digest(t[z]),labels_hash=digest(d['goal']),mask_hash=digest(ok))
    return d,tsec,stages,desc

def train_clips(d):
    valid=[]
    for k,_,_ in d['es']:
        ix=np.lib.stride_tricks.sliding_window_view(k,32)
        keep=d['ok'][ix].all(1)&(np.diff(d['j'][ix],axis=1)==1).all(1)
        valid.append(ix[keep])
    clips=np.concatenate(valid)
    assert d['ok'][clips].all() and len(clips)>0
    return clips

def reencode(net,tokens,rev,rows,step=128):
    parts=[]
    for i in range(0,len(rows),step):
        s=slice(i,i+step)
        parts.append(features(net,tokens[rev[s]],torch.as_tensor(rows[s],dtype=torch.float32,device='cuda'),False).cpu())
    x=torch.cat(parts)
    assert torch.isfinite(x).all()
    return x

def test_tokens(net,d):
    import encode
    used,rev=np.unique(d['idx'],return_inverse=True)
    im=np.load(CACHE/'images.npy',mmap_mode='r')
    pref=np.load(CACHE/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    n=len(im);vv=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        lang=net.text(input_ids=net.ids,attention_mask=net.attention).pooler_output[3:4]
        scale=net.film_scale(lang);shift=net.film_shift(lang)
        for start in range(0,len(used),96):
            a=used[start:start+96]
            images=np.concatenate([im[a[a<n]],pref[a[a>=n]-n]],axis=0)
            pixels=encode.prep(net,torch.from_numpy(images).cuda().flatten(0,1))
            vis=net.image_proj(net.vision(pixel_values=pixels).pooler_output)
            vv.append((vis*(1+scale)+shift).view(-1,2,512))
        tokens=torch.cat([lang[:,None].expand(len(used),1,-1),torch.cat(vv),
               torch.zeros_like(vv[0][:1,:1]).expand(len(used),1,-1)],1).float()
    return tokens,rev.reshape(d['idx'].shape)

def simulate(d,delay):
    # Delayed rise only. Preserve the original 6 joint channels and the visual sequence.
    idx=d['idx'];width=d['q'][:,6];sim=width.copy();stamps=np.load(CACHE/'stamps_ns.npy')
    for ids,e,_ in d['es']:
        for j,b in [(e[1],e[2]),(e[3],e[4])]:
            before=float(width[j-1])
            x=stamps[j:b]-stamps[j]
            sim[j:b]=np.interp(x-delay*1e6,x,width[j:b],left=before)
    state=d['q'][idx].copy()
    state[:,:,6]=sim[idx]
    return state
def stale_rows(d):
    q=d['q'][d['idx']].copy()
    ids=np.flatnonzero(d['dt']<18)
    y=d['idx'][ids]
    u=d['ref'][ids]
    q[ids,:,6]=np.where(y>=u[:,None],d['q'][u-1,6,None],q[ids,:,6])
    return q,ids

@torch.inference_mode()
def prepare(sp,net,stage):
    d,tsec,stage_gt,desc=info(sp)
    print('verified',sp,desc,flush=True)
    ids=d['idx'];q=d['q'][ids].astype('f')
    im=np.load(CACHE/'images.npy',mmap_mode='r')
    pref=np.load(CACHE/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    def top(j):
        return (im[j] if j<len(im) else pref[j-len(im)])[0]
    first=[np.stack([top(j) for j in ids[k[0]]])for k,e,_ in d['es']]
    phase=make_stages(stage,first,im[d['j'],1],q,d['es'])
    if sp!='test':
        path=INC/f'I2_{sp}.pt'
        assert sha(path)==read(INC/'export.json')['I2_'+sp]['sha256']
        blob=load(path);rev=blob['index'].numpy()
        assert np.array_equal(rev,np.unique(ids,return_inverse=True)[1].reshape(ids.shape))
        tok=blob['feature'].cuda()
        _,native,ci,fx=ch.source(sp)
        x=native.cpu()
        assert torch.equal(reencode(net,tok,rev,q),x)
    else:
        tok,rev=test_tokens(net,d)
        x=reencode(net,tok,rev,q)
        ci,fx=ch.stale(net,d,tok,rev)
    fr,idx=stale_rows(d)
    assert np.array_equal(idx,ci)
    frozen=x.clone()
    frozen[idx]=fx.cpu()
    assert torch.isfinite(frozen).all()
    assert torch.allclose(frozen[:,-1]*1000,torch.from_numpy(fr[:,-1,6]),atol=1e-4)
    a=ch.selected()
    score=ch.score_chain(branches(a,x.cuda()),d,idx,branches(a,fx.cuda()))
    if sp!='train':
        ref=(read(CHAIN/'holdout.json')['chain'] if sp=='test' else read(CHAIN/'selection.json')['best'])
        assert score['counts']==ref['counts'] and score['chain']==ref['chain']
    desc.update(a0_reference=score['chain'],a0_recovery=score['counts']['recovery'])
    raw=[x,frozen];st=[phase(q),phase(fr)]
    if sp=='train':
        clips=train_clips(d)
        desc['eligible_clips']=len(clips)
        desc['clip_hash']=digest(clips)
        for lag in [350,700]:
            alt=simulate(d,lag)
            x2=reencode(net,tok,rev,alt)
            assert torch.equal(x[:,512:-56],x2[:,512:-56])
            assert np.array_equal(alt[:,:,:6],q[:,:,:6])
            raw.append(x2);st.append(phase(alt))
    payload=dict(x=torch.stack(raw),stage=torch.stack(st),times=torch.from_numpy(tsec),
        aux=torch.from_numpy(stage_gt),valid=torch.from_numpy(d['ok']),target=torch.from_numpy(d['goal']))
    desc['private_hash']=private(sp,payload)
    print('prepared',sp,desc['private_hash'],flush=True)
    return desc
def run(s,holdout):
    ch.setup();check()
    ctx=init_stage(s)
    assign=read(CACHE/'metadata.json')['episodes']
    assert len(set(v['episode_id']for v in assign))==len(assign)==66
    assert [sum(v['split']==sp for v in assign)for sp in ['train','val','test']]==[50,8,8]
    net=ch.original()
    if holdout:
        assert (ROOT/'lock.json').exists()
        spec=prepare('test',net,ctx)
        dump('test_cache',spec)
    else:
        assert not (ROOT/'prepared.json').exists()
        data=dict(station=station_audit(s),stage=ctx[3],base=PIN,parent=PARENT,baseline=A0,
                  split_hash=sha(CACHE/'metadata.json'),index_hash=sha(INC/'windows.npz'))
        for sp in ['train','val']:data[sp]=prepare(sp,net,ctx)
        dump('prepared',data)
    check();print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),'--held-out' in sys.argv)
