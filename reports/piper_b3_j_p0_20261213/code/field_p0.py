"""Replay the last J35 failure as fixed observations, with each model's own previous decisions."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import cv2,torch
import train5 as tr
from train5 import OLD,ROOT,T,geom,read
from train_p0 import D,REF,memory
from evaluate_p0 import load
from score5 import predict,direction

WORK=ROOT.parents[1]/'agilex_data_tools'
LOG=WORK/'policy_runs/20261213_191340_616905_B3-Drawer-J35-20261213.jsonl'
def rows(p):return [json.loads(v) for v in p.read_bytes().splitlines() if v.strip()]
def archive(ds):
    signed=read(D/'baseline.json')
    folder=LOG.with_suffix('')
    assert T.file_hash(LOG)==signed['log']=='fac31889e9d883b7a3dc6e168af46f5696f4c45cf6da66103af98ec306630b4f'
    assert T.file_hash(folder/'inputs.jsonl')==signed['inputs']=='6915c2f108ef56264de528dab187b629aca30dd4a5c8b0724c04bb94c7ccacef'
    e=rows(LOG)
    t0=next(r for r in e if r['event']=='start')['mono_ns']
    sent=[r for r in e if r.get('mode')=='execute' and r.get('sent')]
    assert len(sent)==185 and e[0]['policy']['sha256']==signed['orig_model']
    inputs={r['stamp']:r for r in rows(folder/'inputs.jsonl') if r['mode_at_query']=='execute'}
    frames={}
    rgb=[];plans=[]
    digest=hashlib.sha256()
    for i,r in enumerate(sent):
        row=inputs[r['stamp']]
        plan=row['plan']
        plans.append(plan)
        assert len(row['window'])==8 and not plan['missing_state_indices']
        assert plan['recomputed']==(i%8==0) and plan['offset']==i%8
        assert plan['chunk_stamp']==sent[i-i%8]['stamp']
        assert np.array_equal(np.asarray(row['q'],np.float32),np.asarray(plan['state_rows'][-1],np.float32))
        assert np.array_equal(row['q'],r['q'])
        seq=[]
        for j,f in enumerate(row['window']):
            if j:
                prev=row['window'][j-1]
                assert 0<f['stamp']-prev['stamp']<=50000000
                assert all(f['cameras'][k]['sequence']==prev['cameras'][k]['sequence']+1 for k in ['external','wrist'])
            name=f['images']['model']
            if name not in frames:
                raw=(folder/name).read_bytes()
                digest.update(raw)
                im=cv2.cvtColor(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                frames[name]=np.stack(np.split(im,2,axis=1)).transpose(0,3,1,2)
            seq.append(frames[name])
        rgb.append(np.stack(seq))
    q=np.array([r['q'] for r in sent])
    recorded=np.array([r['p'] for r in sent])
    t=np.array([(r['mono_ns']-t0)*1e-9 for r in sent])
    axis,_=direction(ds)
    P=np.array([[axis[0],-axis[1],0],[axis[1],axis[0],0],[0,0,1]])
    obs=tr.normalize(np.array([x['state_rows'] for x in plans]),'current_width',ds.metadata['state_center'],ds.metadata['state_scale'],None,geom)
    assert np.all(obs[:,:6]==0)
    return dict(q=q,rgb=rgb,t=t,obs=obs,ref=recorded,plans=plans,P=P,
        signature=dict(log=signed['log'],inputs=signed['inputs'],images=digest.hexdigest(),n_frames=len(frames),
            execution_steps=len(sent),recomputations=24,complete=23,actual_first_close=93,final_continuous_close=145))

def runs(mask):
    u=np.r_[False,mask,False]
    return [(int(a),int(b)) for a,b in zip(np.flatnonzero(~u[:-1]&u[1:]),np.flatnonzero(u[:-1]&~u[1:]))]
def metrics(seq,all_blocks,t,offset):
    close=np.isin(seq,[1,2])
    close[:offset]=False
    starts=runs(close)
    reopened=[b for a,b in starts if b<len(t)]
    sustained=next((a for a,b in starts if b==len(t) and b-a>=8),None)
    def sec(i):return None if i is None else round(float(t[i]),4)
    def region(i,full):
        eligible=[b for b in all_blocks if b['index']>=i and (not full or b['used']==8)]
        passed=[b['hit'] for b in eligible]
        pure=[b['hit'] and b['plan']=='HHHHHHHH' for b in eligible]
        longest=max([b-a for a,b in runs(passed)]+[0])
        n=sum(v and u for u,v in zip(passed,passed[1:]))
        stronger=sum(v and u for u,v in zip(pure,pure[1:]))
        return dict(n=len(eligible),hits=sum(passed),pairs=n,hold_pairs=stronger,longest=longest,
             median_d8=float(np.median([b['d8'][0] for b in eligible])) if eligible else None,
             max_d8=max([b['d8'][0] for b in eligible],default=None),
             median_side_abs=float(np.median([abs(b['d8'][1]) for b in eligible])) if eligible else None)
    return dict(offset=offset,first_index=starts[0][0] if starts else None,
        first_s=sec(starts[0][0]) if starts else None,first_three_s=sec(next((a for a,b in starts if b-a>=3),None)),
        stable_s=sec(sustained),stable_index=sustained,late_closed_steps=int(np.sum(close[145:])),
        early_vs_record=bool(np.any(close[t<t[93]-.5])),
        total_reopens=len(reopened),reopen_indices=reopened,block_reopens=sum((i-offset)%8==0 for i in reopened),
        close_steps=int(close.sum()),close_runs=[[a,b-1] for a,b in starts],after_first=region(93,True),
        late_full=region(145,True),late_all=region(145,False))

def replay(model,arc,base,offset=0,ablate=False,verify=False):
    q,t,obs=arc['q'],arc['t'],arc['obs']
    P=arc['P']
    seq=np.full(len(q),-1,dtype=int)
    hist=[];blocks=[];delta=0.
    for i in range(offset,len(q),8):
        x=obs[i].copy()
        if not base and not ablate:x[:4]=memory(hist)
        xyz,R,y=predict(model,arc['rgb'][i][None],q[i:i+1],x[None])
        pos,orient=geom.fk(q[i,:6])
        d=(xyz[0]-pos)@P
        angle=geom.rotation_deg(R[0,-1],orient)
        labels=y[0]
        plan=''.join('OCHR'[v] for v in labels)
        closed=np.isin(labels,[1,2])
        n=min(8,len(q)-i)
        if verify:
            assert plan==''.join(v[0] for v in arc['plans'][i]['jaw_plan'])
            assert np.array_equal(np.where(closed[:n],30,70),arc['ref'][i:i+n,6])
            raw,_=geom.fk(arc['ref'][i:i+n,:6])
            delta=max(delta,float(np.linalg.norm(raw-xyz[0,:n],axis=1).max()))
        hist.extend(closed[:n].tolist())
        seq[i:i+n]=labels[:n]
        blocks.append(dict(index=i,at=round(float(t[i]),4),used=n,
            plan=plan,d8=d[-1].round(4).tolist(),d1=d[0].round(4).tolist(),
            hit=bool(closed.all() and d[-1,0]>5),rot=round(float(angle),4),
            positive_steps=int((d[:,0]>0).sum())))
    assert np.all(seq[offset:]>=0)
    result=metrics(seq,blocks,t,offset)
    if verify:
        assert delta<.001 and result['total_reopens']==7 and result['stable_index']==145
        result['max_reproduction_mm']=delta
    if offset==0:result['blocks']=blocks
    return result

def main(mode):
    cv2.setNumThreads(1);torch.set_num_threads(2)
    ds=tr.Dataset('J')
    arc=archive(ds)
    if mode=='reference':
        model,h=load(ds,35,base=True)
        result=replay(model,arc,True,verify=True)
        T.json_write(D/'smoke/reference.json',dict(weight=h,arch=arc['signature'],result=result))
        print(json.dumps({k:v for k,v in result.items() if k!='blocks'}),flush=True)
        return
    out=D/'evaluation'
    lock=read(out/'locked.json')
    summary=read(out/'summary.json')
    assert summary['selected']==lock and arc['signature']==read(D/'smoke/reference.json')['arch']
    results={}
    for name,epoch in [('J35',35),('P0_35',35),('selected',lock['epoch'])]:
        base=name=='J35'
        if name=='selected' and epoch==35:
            results[name]=results['P0_35']
            continue
        model,h=load(ds,epoch,base)
        assert h==summary['test'][name]['weight']
        primary=replay(model,arc,base,verify=base)
        if base:assert primary==read(D/'smoke/reference.json')['result']
        sensitivity=[replay(model,arc,base,offset) for offset in range(1,8)]
        ablate=None if base else replay(model,arc,False,ablate=True)
        results[name]=dict(epoch=epoch,weight=h,primary=primary,offsets=sensitivity,no_history=ablate)
        print(name,epoch,json.dumps({k:v for k,v in primary.items() if k!='blocks'}),flush=True)
        del model
    T.json_write(out/'field.json',dict(at=T.stamp(),record=arc['signature'],script=T.file_hash(Path(__file__)),results=results))
if __name__=='__main__':main(sys.argv[1])
