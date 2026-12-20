"""Independent 17 December empty-closure observations, without action labels."""
from reencode import *
from ready_predictor import E15

# Continuation of an existing training source and five separate diagnostic sources.
files={
 '130225':'6e3835bbbd8d8bcfa98e36edb77738732a56c90ed3cdd54c2053201a93e664a8',
 '140655':'3e46cde28b0371cbd74f10133c8f3e0681cad78d803e05189bf4a2ad04d6a111',
 '150738':'06bfbbec3f42c38c763c40983d19568359774e9aea4fcf905ad5eba5d444cc14',
 '154701':'b989aac8de8fcf68d278231e1914af4252da55082062714b4adab348d155295f',
 '154754':'88d05c82c1cc59185f003626101262af7724d6f7600b291c790e0d18ed6731bc',
 '164518':'0501e73340f4912ae0dd8ec012ce97e6fbe1f3f023edcf1a54077efa5040b403'
}
@torch.inference_mode()
def go():
    init()
    assert '130225'in SHIFT and set(files)&set(ON+list(SHIFT)+list(PROBE)+HOLD)=={'130225'}
    core=E15(P)
    groups=[];facts=[]
    for name,h in files.items():
        path=next((WORK/'policy_runs').glob('20261217_'+name+'_*I2-*.jsonl'))
        assert sha(path)==h and h not in [t[1]for t in SOURCES]
        folder=path.with_suffix('')
        a=[v for v in lines(path)if v.get('sent')]
        inputs={r['stamp']:r for r in lines(folder/'inputs.jsonl')}
        first=next(i for i,v in enumerate(a)if v['sent'][6]==5)
        low=next(i for i,v in enumerate(a)if i>=first and v['q'][6]<16)
        stop=next(i for i,v in enumerate(a)if i>low and v['sent'][6]>=50)
        indices=[i for i in range(low,stop)if a[i]['q'][6]<6.0 and abs(a[i]['gripper_at_image']['current_ma'])<650]
        assert indices
        z=[];visual=[];states=[]
        core.reset_history();core.clear_frames()
        for i in indices:
            raw=a[i]
            row=inputs[raw['stamp']]
            w=row['window']
            seq=[tuple(x['cameras'][k]['sequence']for k in ['external','wrist'])for x in w]
            assert len(w)==8 and (np.diff(seq,axis=0)==1).all()
            im=np.stack([image(folder/x['images']['model'])for x in w])
            obs=np.array(row['plan']['state_rows'],'f')
            assert np.isfinite(obs).all()
            core.predict_window(im,dict(state_rows=obs.tolist(),q=row['q']),row['history'],seq)
            z.append(core.latent.clone())
            visual.append(core.visual.half())
            states.append(obs)
        groups.append(dict(z=torch.cat(z).cpu(),vis=torch.cat(visual).cpu(),hist=torch.from_numpy(np.stack(states)),name=name))
        facts.append(dict(log=h,tag=name,n=len(indices),role='train' if name=='130225' else 'probe',indices=[indices[0],indices[-1]]))
        print(name,len(indices),flush=True)
    pt('loss_examples.pt',groups)
    save('loss_examples.json',dict(sources=facts,sha=sha(D/'loss_examples.pt'),station_ok=unchanged()))
if __name__=='__main__':go()
