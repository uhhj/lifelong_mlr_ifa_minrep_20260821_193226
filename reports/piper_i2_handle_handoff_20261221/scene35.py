"""Retrospective opening distances. Never read by a runtime policy."""
from dataset import *
def extract(image):
    # At x=300. Split the drawer into stripes for sensitivity to occlusion.
    g=cv2.cvtColor(image[:185,:430],cv2.COLOR_BGR2GRAY)
    out=[]
    for xa,xb in ((264,276),(277,290),(291,303)):
        gx=np.arange(xa,xb)
        gy=np.arange(55,164)[:,None]+np.rint(.08*(gx-300)).astype(int)
        a=np.median(g[gy,gx],axis=1)
        d=a[:-2]-a[2:]
        top=np.argmax(d[7:21])+7
        # Leading edge of the drawer panel. The dark handle is lower in the view.
        valid=[j for j in range(top+24,98)if d[j]>12 and d[j]>=d[j-1] and d[j]>d[j+1] and a[j]>120 and a[j+2]>78 and a[j+1:j+6].mean()>74]
        if not valid:out.append([int(top+56),None,0]);continue
        j=valid[0]
        def center(i):
            l,z,r=d[i-1:i+2]
            return i+.5*(r-l)/max(1e-5,2*z-r-l)
        out.append([round(center(top)+56,2),round(center(j)-center(top),2),int(d[j])])
    return out

def width(image):
    a=extract(image)
    u=[c[1]for c in a if c[1]is not None]
    return float(np.median(u))if len(u)>=2 else np.nan
def raw(sp):
    a=data(sp);b=banks();demos=items(sp);measurements=[]
    for i,v in enumerate(phase_episodes(a['ep'])):
        e=demos[i];path=W/'recordings'/e['episode_id']
        files=sorted((path/'episode0/camera/color/overhead').glob('*.jpg'))
        align=rows(path/'alignment.jsonl')
        assert len(files)==len(align)
        result=[]
        for j in v[(a['rel'][v]>=-13)&(a['rel'][v]<=6)]:
            g=a['idx'][j];row=int(e['trim_lo']+g-e['start'])
            assert align[row]['sample_monotonic_ns']==b['stamps_ns'][g]
            f=cv2.imread(str(files[row]))
            assert f.shape==(480,640,3)
            down=cv2.resize(f[:,:,::-1],(192,144),interpolation=cv2.INTER_AREA)
            assert np.array_equal(down,b['images'][g,0].transpose(1,2,0))
            result.append((int(a['rel'][j]),width(f)))
        use=[k for k,t in enumerate(result)if t[0]==0]
        d=dict(episode=i,aligned=len(result),opening=None,extension=None)
        if use:
            w=[x for k,x in result if -5<=k<=0 and np.isfinite(x)]
            if len(w)>=3:
                j=v[a['rel'][v]==0][0];d.update(opening=np.median(w),extension=a['progress'][j])
        measurements.append(d)
        if i%10==9:print('scenes verified',i+1,flush=True)
    x=np.array([[m['opening'],m['extension']]for m in measurements if m['opening']is not None])
    info=dict(train=measurements,usable=len(x),q=np.percentile(x,[0,5,10,25,50,75,90,95,100],0),match=sum(m['aligned'] for m in measurements),
              correlation=float(np.corrcoef(x.T)[0,1]))
    save('opening_'+sp,info)
    print(info['match'],info['usable'],info['correlation'],info['q'],flush=True)
def field():
    out=[]
    for i in (1,2,3):
        p,d=record(i);log=[q for q in rows(p) if q.get('sent')]
        a=read(D/('field_%d.json'%i));b=read(D/('path_field_%d.json'%i))
        stop={1:560,2:898,3:210}[i]
        events=sorted(set([stop]+[r['idx']for t in (a,b)for r in t['releases']]))
        result={}
        for j in events:
            u=[width(cv2.imread(str(d/log[q]['images']['scene'])))for q in range(j-5,j+1)]
            result[str(j)]=np.nanmedian(u)if np.isfinite(u).sum()>=3 else None
        out.append(result)
    print('field',out);save('opening_field',out)
if __name__=='__main__':
    init();field();raw('train');print('PASS')