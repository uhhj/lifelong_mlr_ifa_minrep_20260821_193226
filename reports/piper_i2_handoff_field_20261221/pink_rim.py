"""Track fixed pink tray rim in recorded wrist view as a camera-space cross-check."""
import cv2,sys,json,hashlib
import numpy as np
from pathlib import Path
cv2.setNumThreads(1)
CASES=[('20261221_163302',504),('20261221_164946',623),('20261221_144800',788),('20261217_205040',360)]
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
def measure(folder):
    data=[]
    for stamp,p in CASES:
        file,=folder.glob(stamp+'_*I2-*.jsonl')
        y=[r for b in file.open('rb') if b'"sent"'in b and (r:=json.loads(b)).get('sent')]
        assert (y[p-1]['sent'][6],y[p]['sent'][6])==(55,30)
        ns=y[p]['mono_ns']
        vals=[];h=hashlib.sha256()
        for j,r in enumerate(y):
            if -.6<=(r['mono_ns']-ns)*1e-9<.4:
                raw=(file.with_suffix('')/r['images']['scene']).read_bytes()
                h.update(raw)
                im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
                assert im.shape==(480,1280,3)
                vals.append([j,read_rim(im)])
        data.append(dict(rows=vals,source=h.hexdigest()))
    return data
if __name__=='__main__':print(json.dumps(measure(Path(sys.argv[1]))))
