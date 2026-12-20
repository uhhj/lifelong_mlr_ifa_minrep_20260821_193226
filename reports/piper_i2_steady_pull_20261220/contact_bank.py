"""Older I2 grip/low-load contexts. No recorded control is used as a target."""
from reencode import *
from ready_predictor import E15
# Retain the previous train / validation designations for overlapping sources.
ranges={
 'train':[
 ('222736','e90e540c1d512107d73ffeff137e07544826637f64f3bb89812fe8cf3ce2e912',129,146,165,'offset'),
 ('203937','8d2991136f2613778ef57c9aa4a47e84ee5fe1558e5632592b365aaf148e097a',102,131,221,'travel'),
 ('204656','750fa17b0f58740e07f6a3eb7332c667ab708e65e9a170feb75db52c03ffe9c8',133,166,196,'miss')],
 'val':[
 ('222614','87fd94fbf9eaca464b51104e4858f69a129b3bd0a8d6612451ab705d04373faf',104,118,139,'offset'),
 ('192946','e2e2a08beda7af437579ac1cc8c068b0bf4489721f0a5474f95374249f6f0eee',109,125,211,'travel'),
 ('191634','21f16e3d2777e6308856db1d47da946cf29fefbd3213ec6ddfe8cdfbc8103626',167,185,199,'miss')]}
@torch.inference_mode()
def build_bank():
    init()
    assert '222736' in SHIFT and '222614' in PROBE
    assert len({x[0]for sp in ranges.values() for x in sp})==6
    assert not any(x[1] in [s[1]for s in SOURCES]for sp in ranges.values()for x in sp)
    core=E15(P)
    bank={};meta={}
    for sp,items in ranges.items():
        assert not set(x[0]for x in items)&set((HOLD+list(PROBE))if sp=='train'else (ON+list(SHIFT)))
        bank[sp]={};meta[sp]=[]
        for name,h,c,k,end,typ in items:
            path=next((WORK/'policy_runs').glob('20261217_'+name+'_*I2-*.jsonl'))
            assert sha(path)==h
            root=path.with_suffix('')
            a=[r for r in lines(path)if r.get('sent')]
            by={v['stamp']:v for v in lines(root/'inputs.jsonl')}
            assert c==next(j for j,r in enumerate(a)if r['sent'][6]==5)
            n=len(a[c:end]);q=[];z=[];v=[];load_ma=[];ids=[]
            core.reset_history();core.clear_frames()
            for j in range(c,end):
                row=by[a[j]['stamp']]
                seq=[tuple(x['cameras'][key]['sequence']for key in ['external','wrist'])for x in row['window']]
                if not(len(seq)==8 and (np.diff(seq,axis=0)==1).all()):continue
                frames=np.stack([image(root/x['images']['model'])for x in row['window']])
                core.predict_window(frames,dict(q=row['q'],state_rows=row['plan']['state_rows']),row['history'],seq)
                state=np.asarray(row['plan']['state_rows'],'f')
                assert state.shape==(8,7) and np.isfinite(state).all()
                q.append(state);z.append(core.latent.clone());v.append(core.visual.clone())
                ids.append(j-k)
                load_ma.append(a[j]['gripper_at_image']['current_ma'])
            t=torch.tensor(ids)
            m=torch.tensor(load_ma)
            if typ!='miss':assert float((m[t>=0]<-800).float().mean())>.90
            hit=t>=0
            if typ=='miss':hit&=(m.abs()<650)
            else:hit&=(m<-800)
            assert hit.sum()>=6
            bank[sp][typ]=dict(hist=torch.tensor(np.stack(q)),z=torch.cat(z).cpu(),
                vis=torch.cat(v).half().cpu().view(-1,8,2,512),delta=t,focus=hit)
            meta[sp].append(dict(tag=name,log=h,kind=typ,n=len(ids),focus=int(hit.sum()),excluded=n-len(ids)))
    pt('bank.pt',bank)
    facts=dict(details=meta,sha=sha(D/'bank.pt'),control_targets=False,station_ok=unchanged())
    save('bank.json',facts)
    print('PASS',meta,flush=True)
if __name__=='__main__':build_bank()
