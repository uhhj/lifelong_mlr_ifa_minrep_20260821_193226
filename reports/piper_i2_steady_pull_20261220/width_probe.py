"""Readout diagnostic on old independent contexts. No change to any I2 policy."""
from reencode import *
from ready_predictor import E15
from support import source as historical

@torch.inference_mode()
def collect(net,split):
    events=read(D/(split+'_events.json'))
    assert [g['tag'] for g in events]==(ON if split=='train'else HOLD)
    observations=[];counts=[]
    for item in events:
        f=historical(item['tag']);d=f.with_suffix('')
        assert sha(f)==item['source'] and item['source'] not in {z[1]for z in SOURCES}
        idx=item['landmarks']
        sent=[r for r in lines(f)if r.get('sent')][idx[2]:idx[4]]
        keys={r['stamp']for r in sent}
        records={x['stamp']:x for x in lines(d/'inputs.jsonl')if x.get('mode_at_query')=='execute' and x['stamp']in keys}
        assert len(records)==len(sent)
        net.reset_history();net.clear_frames()
        batches=[]
        for row in sent:
            s=records[row['stamp']];w=s['window']
            seq=[tuple(r['cameras'][k]['sequence']for k in ('external','wrist'))for r in w]
            assert len(w)==8 and (np.diff(seq,axis=0)==1).all()
            pix=np.stack([image(d/r['images']['model'])for r in w])
            feats=[]
            for value in (5.,12.,55.):
                obs=copy.deepcopy(s['plan']['state_rows'])
                q=list(s['q']);q[6]=value
                for state in obs:state[6]=value
                net.predict_window(pix,dict(state_rows=obs,q=q),s['history'],seq)
                assert net.trace['ready']and np.allclose(np.asarray(net.trace['state_rows'])[:,6],value)
                feats.append(net.latent.clone())
            batches.append(torch.cat(feats))
        observations.append(torch.stack(batches).cpu())
        counts.append(len(batches))
        print(split,item['tag'],len(batches),flush=True)
    return np.asarray(torch.cat(observations),float),counts

def compare(tr,va,idx,lengths):
    # The threshold is the center of the two training classes. Evaluation
    # uses a single window at a time, without access to its counterfactual.
    a=np.concatenate([tr[:,0],tr[:,idx]])
    center=a.mean(0)
    a=a-center[None]
    y=np.repeat([-1.,1.],len(tr))
    mat=a.T@a;cross=a.T@y
    units={}
    for v in [1.e-5,.001,.1]:
        reg=mat.trace()*v/len(mat)
        fit=np.linalg.solve(mat+np.eye(len(mat))*reg,cross)
        def scores(zz):
            pred=(zz[:,[0,idx]]-center)@fit
            correct=np.column_stack([pred[:,0]<0,pred[:,1]>0])
            n=correct.size
            return dict(total=n,correct=int(correct.sum()),rate=rnd(correct.mean()),
                   detected=int((pred[:,1]>pred[:,0]).sum()),both=int(correct.all(1).sum()),
                   class_accuracy=rnd(correct.mean(0)))
        result=scores(va)
        groups=np.split(va,np.cumsum(lengths)[:-1])
        result['per_log']=[scores(h)['rate']for h in groups]
        result['train_rate']=scores(tr)['rate']
        units[str(v)]=result
    d=np.linalg.norm(va[:,0]-va[:,idx],axis=1)
    z=np.linalg.norm(np.diff(va[:,0],axis=0),axis=1)
    z=np.delete(z,np.cumsum(lengths)[:-1]-1)
    return dict(n=len(va),same=int((d==0).sum()),gap=rnd(np.percentile(d,[10,50,90]),6),
                 next_gap=rnd(np.percentile(z,[10,50,90]),6),linear=units)

def main():
    init()
    net=E15(P)
    tr,tlen=collect(net,'train')
    va,vlen=collect(net,'val')
    result=dict(training=tlen,validation=vlen,mm12=compare(tr,va,1,vlen),mm55=compare(tr,va,2,vlen))
    for name in ('mm12','mm55'):print(name,result[name],flush=True)
    assert unchanged()
    save('separable.json',result)
    print('PASS',flush=True)
if __name__=='__main__':main()
