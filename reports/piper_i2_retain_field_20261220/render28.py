"""Build an offline-only interactive viewer from the private scene archive."""
from pathlib import Path
import base64,sys,json
import numpy as np
from analyze28 import T,load
from vision28 import frames

def render(raw,template,output):
    runs=load(raw); data=[]
    for i in (0,1,2,3,4,6,11):
        t=T(runs[i])
        j=int(t.j)
        end=238 if i==11 else 212 if i==6 else len(t.a)-1
        keys=[k for k in frames[i]if k<=end]
        gallery={}
        for k in keys:
            img=Path(f'snap28_{i}_{k}.jpg').read_bytes()
            gallery[str(k)]='data:image/jpeg;base64,'+base64.b64encode(img).decode('ascii')
        a=np.c_[t.cam/1000,t.ms/1000,t.x,t.q[:,6],t.u[:,6],t.current,t.b[:,1]-t.x[:,1],t.b[:,2]-t.x[:,2],t.m[:,6]]
        events=[[0,145,161,168,454],[0,139,149,154,209],[0,121,136,142,144,319],[0,124,135,139,268],
                [0,106,124,131,200],[0,120,139,170,212],[0,126,140,165,190,210,238]][len(data)]
        assert all(str(z)in gallery for z in events)
        data.append(dict(rank=i,index=j,zero=float(t.usb_ms[j]/1.e3),frames=keys,marks=events,wall=t.r['wall'][5:10]+' '+t.r['wall'][11:19],curve=a[:end+1].round(5).tolist(),images=gallery))
    template=Path(template).read_text(encoding='utf8')
    page=template.replace('/*INPUT*/null',json.dumps(data,allow_nan=False,separators=(',',':')))
    assert page.count('data:image/jpeg;base64,')==sum(len(x['frames'])for x in data)
    out=Path(output);out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(page,encoding='utf-8',newline='\n')
    print(len(data),page.count('data:image/jpeg;base64,'),len(page))
if __name__=='__main__':render(*sys.argv[1:])
