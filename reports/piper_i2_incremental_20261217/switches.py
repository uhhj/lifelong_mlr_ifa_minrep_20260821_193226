"""Validation-only timing and distribution diagnostics on E10, best I2 NLL, final."""
from adapt import *
from timing import crossings, match, timings
@torch.no_grad()
def evaluate(net,d):
    net.eval()
    ys=[];sds=[];n=[]
    for ix in torch.arange(len(d[1]),device='cuda').split(128):
        x,y,m,k=batch(d,ix)
        z,p=net(x)
        u,sd,logit=p
        w=logit.softmax(-1)[:,:,None]
        means=(u*w).sum(1,keepdims=True)
        sds.append(torch.sqrt(((sd.square()+(u-means).square())*w).sum(1)))
        ys.append(u[torch.arange(len(k),device='cuda'),logit.argmax(1)])
        n.append(nll(p,y,m))
    labels=d[4].cpu().numpy()
    scale=np.array(CFG['input']['action_units'])
    guesses=torch.cat(ys).cpu().numpy()*scale
    spread=torch.cat(sds).cpu().numpy()*scale
    values=torch.cat(n).cpu().numpy()
    result={}
    for k,name in enumerate(TASK_NAMES):
        ix=labels==k
        folder=CACHES[k]
        ids,q,_,mask=load_data(k,'val')
        j=ids[:,-1]
        ns=np.load(folder/'stamps_ns.npy')[j]
        cmd=np.load(folder/'command.npy')[j,6]
        pred=q[j,6]+guesses[ix,6]
        events=[];extra=0;episodes=0
        for ep in read(folder/'metadata.json')['episodes']:
            selected=(j>=ep['start'])&(j<ep['stop'])
            if not selected.any():continue
            episodes+=1
            def ev(v):return crossings(v[selected],mask[selected],j[selected],ns[selected])
            aligned,remaining=match(ev(cmd),ev(pred))
            events.extend(aligned);extra+=len(remaining)
        assert episodes==8
        result[name]=dict(timing=timings(events),extra=extra,open=timings([e for e in events if e['direction']=='open']),
                          close=timings([e for e in events if e['direction']=='close']),
                          sd_deg=float(np.rad2deg(spread[ix,:6]).mean()),nll=float(values[ix].mean()),
                          nll_median=float(np.median(values[ix])),p99_nll=float(np.percentile(values[ix],99)))
    return result
def main():
    seed(42)
    torch.cuda.set_per_process_memory_fraction(.08)
    v=data('val')
    net=Decoder().cuda()
    hist=read(OUT/'history.json')
    out={}
    for name in ['base','lowest_i2_val','epoch100']:
        if name=='base':
            ep=0;ref=read(OUT/'base.json')
        else:
            ck=torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu')
            ep=ck['epoch']
            assert ck['parent']==PARENT
            net.load_state_dict(ck['decoder'],strict=True)
            ref=hist[ep-1]['val']
        row=evaluate(net,v)
        assert all(abs(r['nll']-ref[k]['nll'])<.0002+abs(ref[k]['nll'])*1.e-5 for k,r in row.items())
        out[name]=dict(epoch=ep,metrics=row)
        print(name,ep,row['I2']['timing'],flush=True)
    save('switches.json',out)
if __name__=='__main__':main()
