"""Offline A4 inputs. Only observed wrist frames and current/past state at inference."""
from pathlib import Path
import sys, json, hashlib, os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
BASE=D.parent/'i2_e15_A123_20261218'
sys.path.insert(0,str(BASE))
import prepare as src
import fit_heads as ft
import memory as old
from prepare import read,sha,load,digest,archived,station_audit,init_stage,CACHE,INC,PIN,CP
from rollout import Runner,DemoEval,encode_seq,array
from memory import observations,advance,teacher_start
from fit_heads import Feedback,snapshot,restore,rank,trainables,seed
PARENT='99786b84897ca34dd6ad8a530ed56bec753024869a71b83c2c2f89da86c06d3b'
PINS={
  "prepare.py": "1c518ac7e64b7c6a6f787ee6738279e4d73037044eb4ad1b8014a0a8c4960c4e",
  "memory.py": "e41dac5172f7eadb97ec08f366ec1e3076902f6b4720a02e829d8e8a08ee6b40",
  "rollout.py": "c065bf86dc32aa54f3a998455eabcc49ddf4ad305824510286d58433ae0c58a3",
  "fit_heads.py": "c408f949d4c12e78fb0e77df40180d67fed5807561ce3f81988827db7f31befd",
  "series.py": "99efb39279b3dde79d862a582bf8aa1f1ae44212beb2d6dabbe67150f7b84563",
  "demonstrations.py": "32fdeda111d6e7c5bbf33f830962794680082b59a1751b0d9a6390539fac26c5",
  "extract.py": "770c97dd4911d4dda0ca15df5aa15dbea1d2177f7fd81734599e9ed86b56407b",
  "replay_heads.py": "342b1af95e3f4e657862ebfaaeccb94cb09dbfa3457f31690881704576241715",
  "streaming.py": "1af53340148e18665ac2028ec30dbe304bf3552d489592964eda1fd468cde007",
  "stress.py": "c87b2beaa7fd913b7e2dfa555f50066b8dc99265d5e1a11c034a8ef4efc3092e",
  "block_probe.py": "854e316b6413223bc0e938bc6ba34f9b98585be54ec30569964b0967094245c4",
  "prepared.json": "12ae99cfb6d944b0a79603e2f01b33acdfc2faf4fc7d8fcfdb03dc40166cd070",
  "smoke.json": "a3ca29b5cee77bac884a791772ce31cb20a1cf18f97f61107363e672c9c816b3",
  "A2.json": "1a5847ffb72d3e87a35478e717edb0be8911d03efde0fdbd2de2811f9089fdc2",
  "lock.json": "472e047ebdf361d29b02fd4bb54cedf8ffad31f38c18e894e6315cf08f439a9e"
}
CUES=4*16*24
PHASES=['approach','final_approach','grasp_handle','pull','release_handle',
        'approach_block','grasp_block','carry','release_pending','separation',
        'withdrawal','prepare_push','close_for_push']
def save(name,obj):
    path=D/(name+'.json')
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,default=src.js,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    tmp.replace(path)
def private(name,item):
    path=D/(name+'.pt')
    tmp=path.with_suffix('.writing')
    torch.save(item,tmp)
    tmp.replace(path)
    return sha(path)
def verify(s):
    src.check()
    assert all(sha(BASE/k)==v for k,v in PINS.items())
    r=read(BASE/'prepared.json')
    lock=read(BASE/'lock.json')
    row=lock['models']['A2']
    assert row['epoch']==23 and row['hash']==PARENT==sha(BASE/'A2.pt')
    assert row['history']==sha(BASE/'A2.json')
    assert r['base']==lock['base']==PIN==sha(CP)
    assert sha(INC/'windows.npz')==r['index_hash']
    assert sha(CACHE/'metadata.json')==r['split_hash']
    assert station_audit(s)==r['station']
    eps=read(CACHE/'metadata.json')['episodes']
    assert len(set(e['episode_id']for e in eps))==len(eps)==66
    assert [sum(e['split']==key for e in eps) for key in ('train','val','test')]==[50,8,8]
    return r

def tile(frames):
    # Trained and replayed at the original observation resolution. Frames are RGB CHW.
    assert frames.shape[1:]==(3,144,192)
    roi=frames[:,:,48:,24:168].astype('float32').reshape(len(frames),3,16,6,24,6).mean((3,5))
    r,g,b=roi[:,0],roi[:,1],roi[:,2]
    return np.stack([((r+g+b)/3-110.)/65.,(r-b)/22.],axis=1)

def side(last,first3):
    return np.concatenate((last,last-first3.mean(axis=1)),axis=1).reshape(len(last),-1)

def demo_pixels(idx):
    im=np.load(CACHE/'images.npy',mmap_mode='r')
    pref=np.load(CACHE/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    ix=idx[:,[7,0,1,2]]
    used,inverse=np.unique(ix,return_inverse=True)
    raw=[]
    for i in range(0,len(used),128):
        ids=used[i:i+128]
        frames=np.concatenate([im[ids[ids<len(im)],1],pref[ids[ids>=len(im)]-len(im),1]])
        raw.append(tile(frames))
    all_frames=np.concatenate(raw)[inverse.reshape(ix.shape)]
    return side(all_frames[:,0],all_frames[:,1:])

def training_labels(d,ctx):
    # Label-only weak supervision. No event, future position or interval endpoints
    # are provided to the actor. Motion may begin only after the next close.
    wrist=np.load(CACHE/'images.npy',mmap_mode='r')
    state=d['q'][:len(wrist)]
    xyz=ctx[0].fk(state[:,:6].astype(float))[0]
    gap=state[:,6]
    good=np.load(CACHE/'gripper_valid.npy').astype(bool)
    a=np.full(len(d['j']),-1,dtype=np.int64)
    cuts=[]
    for u,(k,e,_)in enumerate(d['es']):
        assert len(e)==5
        c,h,b,l,r=e
        before=np.arange(l-5,l)
        g0=np.median(gap[before[good[before]]])
        roi=wrist[l-2:r,1,:,87:,61:135].astype('float32').mean(1)
        change=np.abs(roi[2:]-np.median(roi[:3],axis=0)).mean((1,2))
        evidence=(gap[l:r]-g0>=4.5)&(change>=7.)&good[l:r]
        cross=np.flatnonzero(evidence)
        assert len(cross)>0
        # Two frames beyond a joint visual/feedback change approximate separation.
        sep=l+int(cross[0])+2
        assert l<sep<r-2
        prep=max(sep+1,r-5)
        v=xyz[sep:prep]-xyz[sep]
        moved=np.flatnonzero((v[:,2]>=4.)|(np.linalg.norm(v,axis=1)>=8.))
        lift=sep+int(moved[0])if len(moved)else prep
        order=np.array([c-6,c,c+18,h,h+18,b,b+15,l,sep,lift,prep,r])
        assert np.all(np.diff(order)>=0)
        a[k]=np.searchsorted(order,d['j'][k],side='right')
        lag=np.flatnonzero((gap[l:r]-gap[l]>=1.)&good[l:r])
        assert len(lag)>0
        cuts.append(dict(episode=u,rise1=int(lag[0]),visual_open=int(cross[0]),sep=int(sep-l),
                         withdraw=int(lift-l)if lift<prep else None,pre=int(prep-l),close=int(r-l)))
    assert (a>=0).all()and (a<=12).all()
    assert np.array_equal(np.isin(a,[0,1,4,5,8,9,10,11]),d['goal']==2)
    return a,cuts

def build(sp,ctx):
    assert sp in ('train','val','test')
    if sp=='test':assert (D/'lock.json').is_file()
    d,tm,_,audit=src.info(sp)
    prior=read(BASE/'test_cache.json') if sp=='test' else read(BASE/'prepared.json')[sp]
    assert all(prior[k]==v for k,v in audit.items())
    assert sha(BASE/(sp+'.pt'))==prior['private_hash']
    db=load(BASE/(sp+'.pt'))
    assert np.array_equal(db['times'].numpy(),tm)
    assert np.array_equal(db['target'].numpy(),d['goal'])
    assert np.array_equal(db['valid'].numpy(),d['ok'])
    assert torch.equal(db['stage'][0,:,:6].expand_as(db['stage'][:,:,:6]),db['stage'][:,:,:6])
    assert torch.equal(db['stage'][0,:,26:].expand_as(db['stage'][:,:,26:]),db['stage'][:,:,26:])
    im=demo_pixels(d['idx'])
    assert im.shape==(len(tm),CUES) and np.isfinite(im).all()
    # Check independence from frames that are not part of the observation.
    ii=np.arange(0,len(tm),149)
    assert np.array_equal(im[ii],demo_pixels(d['idx'][ii]))
    cue=dict(pixels=torch.from_numpy(im))
    audit['wrist_sha']=digest(im)
    audit['reference_cache']=prior['private_hash']
    if sp=='train':
        labels,cuts=training_labels(d,ctx)
        cue['phase']=torch.as_tensor(labels)
        audit['cuts']=cuts
        audit['phase_sha']=digest(labels)
        audit['phase_counts']=np.bincount(labels[d['ok']],minlength=len(PHASES))
        audit['names']=PHASES
        clips=src.train_clips(d)
        assert digest(clips)==prior['clip_hash']
        audit['clip_sha']=digest(clips)
    audit['side_hash']=private(sp,cue)
    print('verified',sp,audit['valid'],audit['side_hash'],flush=True)
    return audit

def pack(data,pixels):
    x=data['x']
    assert x.shape[-1]==2616 and data['stage'].shape[-1]==149
    assert pixels.shape==(x.shape[1],CUES)
    fk=data['stage'][:,:,:6]
    # Preserve the final 56 E15 joint/gap features in their exact original positions.
    data=dict(data)
    data['x']=torch.cat([pixels[None].expand(len(x),-1,-1),fk,x],dim=-1)
    return data

def split(sp,enhanced=True):
    original,d=old.split_data(sp)
    if not enhanced:return original,d
    record=read(D/'test_cache.json') if sp=='test' else read(D/'prepared.json')[sp]
    assert sha(D/(sp+'.pt'))==record['side_hash']
    sidecar=load(D/(sp+'.pt'))
    x=pack(original,sidecar['pixels'].cuda())
    if sp=='train':x['aux']=sidecar['phase'].cuda()
    assert torch.equal(x['x'][...,-2616:],original['x'])
    assert torch.equal(observations(x['x']),observations(original['x']))
    return x,d

def setup(s,heldout=False):
    src.ch.setup()
    r=verify(s);ctx=init_stage(s)
    if heldout:
        save('test_cache',build('test',ctx))
    else:
        v={k:r[k] for k in ('index_hash','split_hash','base','station','stage')}
        v.update(parent=PARENT,parent_epoch=23,source_hashes=PINS,train=build('train',ctx),val=build('val',ctx))
        save('prepared',v)
    verify(s)
    print('done',flush=True)
if __name__=='__main__':setup(Path(sys.argv[1]),'--test' in sys.argv)
