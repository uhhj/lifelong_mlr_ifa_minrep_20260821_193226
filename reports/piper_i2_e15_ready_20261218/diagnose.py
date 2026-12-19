from optimize import *
from replay_heads import archived,decode_main
@torch.inference_mode()
def diagnose(s,keys):
    src.ch.setup();ctx=init_stage(s)
    tm=a4.reload(ctx).requires_grad_(False)
    inputs=[convert(tm,database(i,True))for i in range(8)]
    for name in keys:
        m=model(ctx,name);u=Runner(m)
        records=[]
        for i,db in enumerate(inputs):
            z,states,g,st=decode_main(u,db,False)
            piv=archived.boundaries(array(db['cmd']))
            w=observations(db['x'][0])
            pr=states[0,:-1];t=db['times']
            p=m.phase(db['stage'][0],pr)
            context=m.context(pr,t,w,p)
            out,h,od=m.output(z[0],pr[:,0],context)
            x=array(db['x'][0])
            def info(k):
                h1=h[k].softmax(-1)
                b=h1.topk(2)
                return dict(k=k,w=round(float(w[k,0]),1),goal=int(g[k]),stage=int(st[k]),phase=int(h1.argmax()),
                    conf=round(float(b.values[0]),2),second=int(b.indices[1]),aux=int(x[k,256:269].argmax()),prior=int(pr[k,0]),
                    approach=round(float(t[k]-t[piv[0]]),3),
                    pose=x[k,271:277].round(3).tolist(),move=round(float(x[k,277]),2),
                    readout=array(out[k].softmax(-1)).round(3).tolist())
            events=np.where(g!=np.r_[55,g[:-1]])[0]
            records.append(dict(i=i,n=len(g),piv=piv.tolist() if hasattr(piv,'tolist')else list(piv),edges=[info(int(k))for k in events]))
        save('inspect_'+name,records)
    print('done')
if __name__=='__main__':diagnose(Path(sys.argv[1]),sys.argv[2:])
