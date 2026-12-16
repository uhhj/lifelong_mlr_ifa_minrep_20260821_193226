"""Recorded-input evaluation of the complete I2 handoff. Never sends to a robot."""
from post_core import *
from visual import shift
def load_all(ds):
    root=ROOT/'variants/J'
    front=tr.load_ema(ds,root/'weights/ema_035.pt',read(root/'preflight.json'))
    back=model(ds)
    ck=torch.load(D/'delay/ema_003.pt',map_location='cpu',weights_only=True)
    assert ck['epoch']==3 and ck['updates']==963
    torch.nn.ModuleDict(dict(field=back.field,gripper=back.gripper)).load_state_dict(ck['ema'])
    wrist=dict(np.load(ROOT/'wrist/wrist.npz'))
    return front.eval(),back.eval(),wrist
def summarize(ds,split,nets):
    front,back,wrist=nets
    rows=[]
    for k,m in enumerate(ds.markers):
        if m['split']!=split or m['rank']!=9:continue
        ids=np.sort(ds.starts[split][ds.owner[ds.starts[split]]==k])
        ids=ids[(ids+8<m['stop'])]
        ids=ids[~ds.gap[ids[:,None]+np.arange(-7,8)].any(1)]
        assert len(ids)>8 and all(ds.owner[ids+8]==k)
        rgb=ds.images[ids[:,None]+np.arange(-7,1)]
        cond=[]
        with torch.no_grad():
            for net in [front,back]:
                cond.append(torch.cat([encode(net,rgb[i:i+24]) for i in range(0,len(ids),24)]))
        hand=0
        pred=np.zeros((len(ids),8,6))
        jaw=np.zeros((len(ids),8),int)
        post=np.zeros(len(ids),bool)
        # All 8 offsets, advancing 8 predictions at once. History contains predicted intent only.
        for phase in range(8):
            prev=-100
            hist=[]
            second=False
            for z in np.where(ids%8==phase)[0]:
                i=ids[z]
                if i-prev!=8 or ds.gap[prev:i].any():
                    hist=[]
                    second=False
                ob=ds.inputs[i].copy()
                if second:ob[:4]=memory(hist)
                post[z]=second
                net=back if second else front
                with torch.no_grad():
                    rel,logits=forward(net,cond[int(second)][z:z+1],torch.as_tensor(ob[None],device=device))
                pred[z]=(rel[0]*net.command_scale[:6]).cpu().numpy()
                jaw[z]=logits[0].argmax(-1).cpu().numpy()
                if not second:
                    pred[z,:,:3]+=shift(rgb[z,:,1],wrist)
                close=np.isin(jaw[z],[1,2])
                hist.extend(close.astype(int).tolist())
                if close.any() and not second:
                    hand+=1
                    second=True
                prev=i
        out=[]
        t=m['second'][0]
        edge=np.flatnonzero(ds.gap[m['start']:m['stop']-1])+m['start']
        for offset in range(8):
            active=ids%8==offset
            g=np.isin(jaw[active].ravel(),[1,2])
            j=(ids[active,None]+np.arange(8)).ravel()
            v=ds.valid[j]
            after=np.repeat(post[active],8)
            def band(a,b):
                sel=(j>=t+a)&(j<=t+b)&v
                return [int(sel.sum()),int(g[sel].sum()),int(after[sel].sum())]
            valid=(np.diff(j)==1)&v[:-1]&v[1:]
            changes=j[1:][valid&(g[:-1]!=g[1:])&(j[1:]>=t-40)&(j[1:]<=t+50)]-t
            out.append(dict(offset=offset,pre=band(-30,-12),onset=band(-6,0),hold=band(1,28),later=band(29,55),
                         switches=changes.tolist(),before=bool(g[j<t][-1]),at=None if t not in j else bool(g[j==t][0])))
        return dict(split=split,rank=m['rank'],gap_after_relative=(edge-t).tolist(),annotations=out)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.22)
    ds=tr.Dataset('J')
    nets=load_all(ds)
    import json
    print(json.dumps(summarize(ds,'test',nets)))
