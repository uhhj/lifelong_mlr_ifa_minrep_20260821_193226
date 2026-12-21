from compare import *
"""Counterfactual arm-only readout, fixed RGB, times and six joints. No commands.
The substitute is a constant observation at the demonstration median, never sent to a device.
"""
def readout(m):
    m.graph.replay()
    h=m.core.obs.cpu().numpy().astype(float)
    q=h[0,-1,:6]
    x=geometry(h,m.sensor['constants'],(12.7,3.76,1.02,10.))
    z=m.embedding.cpu()
    ctx=z+torch.as_tensor(x@m.matrix[:x.shape[1]],dtype=z.dtype)
    raw=m.core.net.policy_head(ctx.cuda())[0].tolist()
    return q+physical(q,np.asarray(raw[:6])*m.units,m.meta)
@torch.inference_mode()
def probe():
    m=SettleHeld(cfg)
    ans=[]
    b=dataset()
    median=float(np.median([b['state'][trans(b,e)[2],6]for e in entries()]))
    for i in (0,2,4,5):
        f=Trial(i).inputs()
        _,_,l,h=phases(f)
        goal=firstgoal(f)[2]if i!=5 else f.xyz[f.c,:2]
        jj=np.arange(h,l)
        a=[];v=[];original=[];w=[]
        m.reset_history()
        with torch.jit.optimized_execution(False):
            for j in jj:
                m.core.predict_window(*payload(f,f.rows[j]))
                assert m.core.trace['ready']
                w.append(m.core.obs[0,:,6].cpu().numpy().copy()*1000)
                a.append(readout(m))
                m.core.obs[0,:,6].fill_(float(np.float32(median)*np.float32(.001)))
                v.append(readout(m))
                if i!=5:original.append(f.pl[j]['sustain_proposal'])
        a=np.stack(a);v=np.stack(v)
        if i!=5:assert abs(a-original).max()<1.e-6
        def metric(x):
            q=f.xq[jj];p=fk(x)[0];d=p-q
            z=np.linalg.norm(q[:,:2]-goal,axis=1)-np.linalg.norm(p[:,:2]-goal,axis=1)
            return dict(toward=(z>0).sum(),gain=round(z.mean(),4),avg=d.mean(0).round(4),down=int((d[:,2]<0).sum()))
        ans.append(dict(i=i+1,interval=[h,l],n=len(jj),true_span_mm=np.round([np.min(w),np.max(w)],3),
            native_error_rad=float(abs(a-original).max())if i!=5 else None,real=metric(a),median=metric(v),
            shift_mm=np.percentile(np.linalg.norm(fk(a)[0]-fk(v)[0],axis=1),[50,95,100]).round(4)))
    output(dict(median_mm=round(median,3),rows=ans))
if __name__=='__main__':probe()
