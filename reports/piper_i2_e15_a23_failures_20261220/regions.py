"""Post-hoc spatial and earlier approach checks, using the same I/O as replay.py."""
from replay import Log, describe, motion, original, profile, torch, np, json, rnd

@torch.inference_mode()
def main():
    model=original.I2Ready(profile)
    core=model.core
    refs=[Log(r) for r in (5,6,7,8,9)]
    out=[]
    for n,(first,stop) in enumerate([(92,103),(87,99)]):
        a=Log(n)
        regions={}
        early={}
        def pair(j,b):
            m=int(np.argmin(abs(b.x[:b.close,1]-a.x[j,1])))
            pa,qa,ts,seq=a.args(j)
            pb,qb,bt,bs=b.args(m)
            def sample(mask,state=False):
                # Numerical interventions on existing window arrays. No changes to the log.
                img=pa.copy()
                if mask=='top':
                    img[:,1,:72]=pb[:,1,:72]
                elif mask=='bottom':
                    img[:,1,72:]=pb[:,1,72:]
                elif mask=='left_lower':
                    img[:,1,72:,:110]=pb[:,1,72:,:110]
                elif mask=='outside_left_lower':
                    img[:,1]=pb[:,1]
                    img[:,1,72:,:110]=pa[:,1,72:,:110]
                elif mask=='end2':
                    img[-2:,1]=pb[-2:,1]
                elif mask=='first6':
                    img[:-2,1]=pb[:-2,1]
                elif mask=='wrist':
                    img[:,1]=pb[:,1]
                elif mask=='external':
                    img[:,0]=pb[:,0]
                elif mask=='reference':
                    img=pb
                    state=True
                elif mask=='reverse_wrist':
                    img[:,0]=pb[:,0]
                    state=True
                else:assert mask=='base'
                query=qb if state else qa
                pred=core.predict_window(img,query,bt if state else ts,bs if state else seq)
                if mask=='base' and not state:
                    assert pred[:6]==a.rows[j]['p'][:6]
                return motion(pred,query['q'])
            return sample
        for j in range(first,stop):
            for b in refs:
                f=pair(j,b)
                for k in ('top','bottom','left_lower','outside_left_lower','first6','end2',
                          'reverse_wrist','reference','wrist','base'):
                    regions.setdefault(k,[]).append(f(k))
        for plane in [70,90,110,120,130,140,150,155]:
            j=np.argmin(abs(a.x[:first+1,1]-plane))
            bymask={}
            for b in refs:
                f=pair(j,b)
                for k in ('base','wrist','external','state','reference'):
                    bymask.setdefault(k,[]).append(f('base',True) if k=='state' else f(k))
            early[plane]=dict(index=int(j),xyz=rnd(a.x[j],2),mean_delta={k:rnd(np.mean(x,0),3) for k,x in bymask.items()})
        out.append(dict(regions={k:describe(x)for k,x in regions.items()},early=early))
    print(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
