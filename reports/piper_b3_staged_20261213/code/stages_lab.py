"""Offline B3 staged protocol. The command and measured arms share all eligible anchors."""
from pathlib import Path
import sys, os, time, json, hashlib
import numpy as np
import torch
import train5 as tr
from train5 import T, geom, ROOT, OLD, read
from score5 import direction
from train_p0 import memory
from runner import verify as verify_sources

D = Path(__file__).resolve().parent
J = ROOT/'variants/J'
P = ROOT.parent/'b3_drawer_j_p0_20261213'
FRONT = J/'weights/ema_035.pt'
POST = P/'weights/ema_010.pt'
HASH_J = '7c8258dd8f6d30ba0e6993682dc7ff88f4a05ad26840c29ca295ece879116eb7'
HASH_P = '2d7ba8a4f436a29cdee7df246cf5f8feac43289b93a42bc009f7ba0f1d6638f3'
GROUPS = ['CMD','OBS']
EPOCHS = 50
STEPS = 321
SEED = 42
STAGES = ['close_to_hold','hold_to_10','pull10_to_50','moving','release','after']
SHARES = [5,9,6,4,5,3]
assert sum(SHARES)==32

def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def model(ds,post=True):
    return tr.load_ema(ds, POST if post else FRONT, read((P if post else J)/'preflight.json'))

def protocol():
    return dict(front='J35 frozen until the first completed chunk containing CLOSE/HOLD',
        next='post expert at the next chunk, no oracle state, no forced close or pull, reset on gaps',
        post='P0 epoch 10 frozen encoders and conditioning; train field and four-way jaw only',
        labels=dict(CMD='command t..t+7',OBS='measured t+1..t+8'),
        timing='jaw t..t+7 for both, anchor at measured t, feedback drift evaluated to t+8',
        slots=SHARES,stages=STAGES,iterations=EPOCHS*STEPS,epochs=EPOCHS,updates_per_epoch=STEPS,
        batch=32,seed=SEED,adamw_lr=3e-5,wd=1e-4,warmup=500,ema=.995,
        eval_epochs=list(range(5,51,5)),selection='per branch minimum validation score, tie by 32-step drift then epoch; no field tuning',
        risk='2*direction_miss + align_mm/15 + 3*hold_miss + 2*reopen + 3*pair_miss + 2*init_miss + 2*close_miss + 2*release_miss + drift32_mm/30 + handoff_mm/25',
        direction='sign versus recorded measured lateral, pre-close where abs(measured lateral at t+8)>2 mm; also report original J35 equality',
        align='median per-episode mean Euclidean error of 8th goal vs measured t+8 within last second before closure',
        pair='two adjacent complete chunks with all closed/holding and >5 mm axial endpoint in each; eligible when demonstrated t+8 projects >5 in both, starting in hold..pull50',
        drift='compose consecutive 8-step endpoint transforms while observations stay recorded; compare to measured pose at t+32 in close..release',
        early='score all valid observations from eight phase offsets in each episode; no teacher forcing of grip history in evaluation')

def anchors(ds):
    ids=ds.starts['train'].astype(int)
    marks=[ds.markers[j] for j in ds.owner[ids]]
    assert all(m['split']=='train' for m in marks)
    close=np.array([m['close'] for m in marks])
    post=ids>close
    ok=(ids+8 < np.array([m['stop'] for m in marks]))
    ok &= ~ds.gap[ids[:,None]+np.arange(-7,8)].any(1)
    keep=ok & post
    ids=ids[keep]
    marks=[ds.markers[j] for j in ds.owner[ids]]
    assert all(m['start']<=i-7 and i+8<m['stop'] for m,i in zip(marks,ids))
    assert len(set(ds.owner[ids]))==50
    phases=np.array([0 if i<m['hold'] else 1 if i<m['pull10'] else 2 if i<m['pull50'] else
                     3 if i<m['release']-8 else 4 if i<m['release']+8 else 5 for i,m in zip(ids,marks)])
    hist=[]
    for i,m in zip(ids,marks):
        last=[]
        for z in range(i-1,max(m['start']-1,i-49),-1):
            if not ds.valid[z] or ds.gap[z]:break
            last.append(int(ds.jaw[z] in (1,2)))
        hist.append(memory(last[::-1]))
    obs=ds.inputs[ids].copy()
    assert np.all(obs[:,:6]==0)
    obs[:,:4]=np.array(hist)
    anchor=ds.state[ids,None,:6].astype(float)
    cp=ds.command[ids[:,None]+np.arange(8),:6].astype(float)
    fp=ds.state[ids[:,None]+np.arange(1,9),:6].astype(float)
    y=np.array([geom.relative(anchor,cp),geom.relative(anchor,fp)])
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[0],ds.relative[ids],atol=1e-5,rtol=1e-6)
    errors=[]
    for goal,labels in zip([cp,fp],y):
        p,R=geom.compose(anchor,labels)
        x,Q=geom.fk(goal)
        errors.append([float(np.max(np.linalg.norm(x-p,axis=-1))),float(geom.rotation_deg(R,Q).max())])
    assert np.max(errors)<1e-6
    axis,_=direction(ds)
    _,rot=geom.fk(anchor[:,0])
    local=np.array([*axis,0.])@rot
    jaw=ds.jaw[ids[:,None]+np.arange(8)]
    valid=ds.valid[ids[:,None]+np.arange(8)]
    assert np.all((jaw>=0)&(jaw<4))
    info=dict(eligible=len(ids),episodes=len(set(ds.owner[ids])),windows_by_phase=np.bincount(phases).tolist(),
        excluded_tail_or_gap=int((post&~ok).sum()),axis=axis.tolist(),roundtrip_mm_deg=errors,
        windows=array_hash(ids),history=array_hash(obs),jaw=array_hash(jaw),mask=array_hash(valid),
        labels=[array_hash(a.astype(np.float32)) for a in y],valid_steps=int(valid.sum()),
        mean_shift_mm=float(np.linalg.norm(y[0,:,-1,:3]-y[1,:,-1,:3],axis=1).mean()))
    assert min(info['windows_by_phase'])>0
    return ids,phases,obs,y.astype(np.float32),local,jaw,valid,info

def plan(phases):
    rng=np.random.default_rng(SEED)
    pools=[np.flatnonzero(phases==k) for k in range(6)]
    rows=np.concatenate([rng.choice(pool,size=(EPOCHS,STEPS,n)) for pool,n in zip(pools,SHARES)],2)
    return rows

def precheck():
    check=verify_sources()
    assert T.file_hash(FRONT)==HASH_J and T.file_hash(POST)==HASH_P
    assert read(P/'evaluation/locked.json')['weight']==HASH_P
    ds=tr.Dataset('J')
    original=read(J/'preflight.json')
    assert tr.protocol(ds)==original['protocol']
    assert read(J/'phase_marks.json')==ds.markers
    assert check['phase_source']==read(ROOT/'data_checked.json')['phase_source']
    ids,phases,*_,data=anchors(ds)
    grid=plan(phases)
    split={k:sorted(m['rank'] for m in ds.markers if m['split']==k) for k in ('train','val','test')}
    assert [len(v) for v in split.values()]==[50,8,8] and len(set(sum(split.values(),[])))==66
    assert grid.shape==(50,321,32) and len(set(ds.owner[ids[grid.ravel()]]))==50
    station=ROOT.parents[1]/'agilex_data_tools/piper_test_console_pika_b1_full_v1'
    digest={n:T.file_hash(station/n) for n in ['runner.py','profiles.json','b3_state5_policy.py']}
    rec=dict(at=T.stamp(),code=T.file_hash(Path(__file__)),weights=[HASH_J,HASH_P],journal=digest,
        source=check,split_counts={k:len(v) for k,v in split.items()},split_hash=hashlib.sha256(json.dumps(split).encode()).hexdigest(),
        profile=protocol(),data=data,planned=array_hash(grid),sampled=np.bincount(phases[grid.ravel()]).tolist())
    T.json_write(D/'index.json',rec)
    print(json.dumps(rec),flush=True)
if __name__=='__main__':precheck()
