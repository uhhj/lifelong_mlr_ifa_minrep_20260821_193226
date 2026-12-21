"""Measure the drawer in the overhead view relative to the cabinet lip. No device or SDK object."""
import json,sys,hashlib
from pathlib import Path
import cv2,numpy as np
cv2.setNumThreads(1)
SOURCES=["20261221_192801","20261221_193320","20261221_193412","20261221_193533","20261221_193634","20261221_193733","20261221_193858","20261221_193947","20261221_194057","20261221_194226","20261221_194449","20261221_194550","20261221_163302","20261221_164946","20261217_205040"]
def lines(p):return [json.loads(b)for b in p.open('rb')if b.strip()]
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
def read_rim(frame):
    rgb=frame[:350,640:]
    r=rgb[:,:,2].astype(float)
    g=rgb[:,:,1].astype(float)
    out=[]
    for j in (110,165,220):
        sig=np.median((r-g)[:,j-9:j+10],1)
        mix=np.convolve(sig,np.ones(5)/5,'same')
        d=mix[:-6]-mix[6:]
        k=55+np.argmax(d[55:320])
        out.append([int(k+3),round(float(d[k]),2)])
    return out

import base64,zlib
def private_images(folder):
    result=[]
    for i,k in enumerate(SOURCES,1):
        log,=folder.glob(k+'_*I2-*.jsonl')
        r=[x for x in lines(log) if x.get('sent')]
        pick=next((j for j,a in enumerate(r) if a['sent'][6]==30),None)
        n=len(r)
        entry=dict(n=n,view={},gap=[],rim=[],meta={})
        d=log.with_suffix('')
        h=hashlib.sha256()
        for j,a in enumerate(r):
            raw=(d/a['images']['scene']).read_bytes()
            h.update(raw)
            img=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            assert img.shape==(480,1280,3)
            entry['gap'].append(extract(img))
            if pick is not None and -.6<=(a['mono_ns']-r[pick]['mono_ns'])*1.e-9<.4:entry['rim'].append([j,read_rim(img)])
            mark=(not j%8 or j>=n-4 or (pick and abs(j-pick)<2))
            if pick is not None and j>=pick and a['sent'][6]==55:
                mark=True
            if j and r[j-1]['sent'][6]!=a['sent'][6]:mark=True
            if mark:entry['view'][j]=base64.b64encode(raw).decode()
        entry['hash']=h.hexdigest()
        for role in ('external','wrist'):
            timing=d/('camera_timing_'+role+'.jsonl')
            if not timing.exists():continue
            dev={a['sequence']:a.get('device_frame_counter')for a in lines(timing) if a.get('kind')=='frame'}
            first=r[0]['stamp'];last=r[-1]['stamp']
            seq=[a for a in lines(timing) if a.get('kind')=='frame' and first<=a['host_monotonic_ns']<=last]
            v=[a['device_frame_counter'] for a in seq]
            windows={u['stamp']:[dev.get(b['cameras'][role]['sequence'])for b in u['window']]for u in lines(d/'inputs.jsonl')if u.get('mode_at_query')=='execute'}
            steps=[windows[a['stamp']]for a in r]
            entry['meta'][role]=dict(frames=len(v),jumps=sum(b-a!=1 for a,b in zip(v,v[1:])),missing=sum(v.count(None)>0 for v in steps),gaps=sum(not all(b-a==1 for a,b in zip(v,v[1:]))for v in steps if None not in v))
        result.append(entry)
    return base64.b64encode(zlib.compress(json.dumps(result,separators=(',',':')).encode(),1)).decode()
if __name__=='__main__':print(private_images(Path(sys.argv[1])))
