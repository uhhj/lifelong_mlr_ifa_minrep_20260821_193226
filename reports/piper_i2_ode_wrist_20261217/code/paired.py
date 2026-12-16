"""Independent replay with paired pull, block transport and return metrics. Never sends to a robot."""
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
        if m['split']!=split:continue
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
        target=ds.state[ids[:,None]+np.arange(1,9),:6].astype(float)
        xyz,rot=geom.fk(target)
        p,Q=geom.compose(ds.state[ids,None,:6].astype(float),pred)
        anchor=geom.fk(ds.state[ids,:6].astype(float))[0]
        err=np.linalg.norm(p-xyz,axis=-1)
        assert np.isfinite(err).all()
        sel=ids[:,None]+np.arange(8)
        valid=ds.valid[sel]
        closed=np.isin(jaw,[1,2])
        des=np.isin(ds.jaw[sel],[1,2])
        def stage(begin,end):
            take=(ids>=begin)&(ids<end)
            if not take.any():return None
            dz=xyz[take,-1]-anchor[take]
            dp=p[take,-1]-anchor[take]
            moves=np.linalg.norm(dz,axis=1)>5.
            seen=valid[take]
            return dict(n=int(take.sum()),end_mm=round(float(err[take,-1].mean()),2),
                direction=round(float(((dp*dz).sum(1)[moves]>0).mean()),4) if moves.any() else None,
                grip=round(float((closed[take]==des[take])[seen].mean()),4) if seen.any() else None)
        c,r=m['close'],m['release']
        cc,hh,_,_,rr=m['second']
        phases=[(m['start'],c),(c,m['hold']),(m['hold'],r),(r,cc),(cc,hh),(hh,rr),(rr,m['push']),(m['push'],m['stop'])]
        steps=sel.ravel()
        order=np.argsort(steps)
        def event(reference,left,right,desired):
            # Diagnostic nearest change per chunk offset, independent of future pose.
            errors=[]
            for offset in range(8):
                active=ids%8==offset
                g=closed[active].ravel()
                j=sel[active].ravel()
                hit=j[1:][(np.diff(j)==1)&(g[1:]==desired)&(g[1:]!=g[:-1])]
                hit=hit[(hit>=left)&(hit<right)]
                if len(hit):errors.append(int(hit[0]-reference))
            return [len(errors),float(np.median(np.abs(errors))) if errors else None]
        events=[event(c,m['start'],(c+r)//2,True),event(r,(c+r)//2,(r+cc)//2,False),
            event(cc,(r+cc)//2,(cc+rr)//2,True),event(rr,(cc+rr)//2,(rr+m['push'])//2,False),
            event(m['push'],(rr+m['push'])//2,m['stop'],True)]
        # Two complete, consecutive action blocks during a real held pull.
        consecutive={int(v):j for j,v in enumerate(ids)}
        ref=anchor[:,1]-xyz[:,-1,1]
        est=anchor[:,1]-p[:,-1,1]
        pairs=[]
        for j,start in enumerate(ids):
            if not (start>=m['hold'] and start+16<=r and start+8 in consecutive):
                continue
            k2=consecutive[start+8]
            if not (valid[[j,k2]].all() and min(ref[j],ref[k2])>5):continue
            grip_ok=bool(closed[[j,k2]].all())
            axis_ok=bool(min(est[j],est[k2])>5)
            pairs.append([int(grip_ok),int(axis_ok),int(grip_ok and axis_ok)])
        # Evaluate every eligible close and release independently of the start offset.
        tests=[]
        for pos,left,right,want in [(c,m['start'],(c+r)//2,True),(r,(c+r)//2,(r+cc)//2,False),
                      (cc,(r+cc)//2,(cc+rr)//2,True),(rr,(cc+rr)//2,(rr+m['push'])//2,False)]:
            errors=[]
            for offset in range(8):
                active=ids%8==offset
                g=closed[active].ravel()
                j=sel[active].ravel()
                v=valid[active].ravel()
                h=j[1:][(np.diff(j)==1)&v[1:]&v[:-1]&(g[1:]==want)&(g[1:]!=g[:-1])]
                h=h[(h>=left)&(h<right)]
                errors.append(int(h[0]-pos) if len(h) else None)
            tests.append(errors)
        total=int(sum(all(t[a] is not None and abs(t[a])<=6 for t in tests) for a in range(8)))
        evidence=dict(events=tests,all_within_six=total,eligible=len(pairs),
          pair_pass=np.array(pairs).reshape(-1,3).sum(0).astype(int).tolist())
        rows.append(dict(evidence=evidence,rank=m['rank'],anchors=len(ids),post=int(post.sum()),handoffs=hand,events=events,
            mae=round(float(err.mean()),3),end_mm=round(float(err[:,-1].mean()),3),phases=[stage(*t) for t in phases]))
    assert len(rows)==8
    return rows
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.3)
    ds=tr.Dataset('J')
    nets=load_all(ds)
    result={s:summarize(ds,s,nets) for s in ('val','test')}
    result['sha256']={p.name:T.file_hash(p) for p in [ROOT/'variants/J/weights/ema_035.pt',POST,D/'delay/ema_003.pt',ROOT/'wrist/wrist.npz']}
    original=read(ROOT/'evaluation.json')
    for split in ('val','test'):
        for a,b in zip(result[split],original[split]):
            assert {k:v for k,v in a.items() if k!='evidence'}==b
    T.json_write(ROOT/'paired.json',{s:[dict(rank=q['rank'],**q['evidence']) for q in result[s]] for s in ['val','test']})
    print('evaluation complete',T.stamp())
