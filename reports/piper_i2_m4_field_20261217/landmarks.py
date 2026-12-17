from inputs import *
import time,hashlib
key='I2-Drawer-J35-E03-M4-5-20261217'
files=[f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[9:15] in ['154455','154701','154754','154856']]
def check():
    im=[]
    for f in files:
        r,start,a,h=get(f)
        raw=cv2.imread(str(f.with_suffix('')/a[0]['images']['scene']),0)
        im.append([raw[:,:640],raw[:,640:]])
    out=[]
    # Manually selected stable landmarks on the first frame at 640x480
    zones=[[(420,105,494,184),(254,76,320,127)],[(258,14,417,128),(35,127,165,254)]]
    for pair in im:
        result=[]
        for camera,regions in enumerate(zones):
            for x,y,x2,y2 in regions:
                patch=im[0][camera][y:y2,x:x2]
                score=cv2.matchTemplate(pair[camera],patch,cv2.TM_CCOEFF_NORMED)
                _,best,_,(u,v)=cv2.minMaxLoc(score)
                result.append([u-x,v-y,round(float(best),3)])
        out.append(result)
    windows=[]
    for f in files:
        r,start,a,h=get(f)
        windows.append(rgb(f,h[0]))
    results=[]
    for f,wnd in zip(files,windows):
        r,start,a,h=get(f)
        states=np.asarray(h[0]['plan']['state_rows'])
        score=[]
        for v in wnd:
            sample=cv2.cvtColor(v[1].transpose(1,2,0),cv2.COLOR_RGB2GRAY)
            base=cv2.cvtColor(windows[0][-1,1].transpose(1,2,0),cv2.COLOR_RGB2GRAY)
            patch=base[38:76,11:49]
            _,peak,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(sample,patch,cv2.TM_CCOEFF_NORMED))
            score.append([x-11,y-38,round(float(peak),3)])
        results.append(dict(handle=score,joint_span_deg=field(np.ptp(np.rad2deg(states[:,:6]),axis=0))))
    return dict(scene=out,model=results)
if __name__=='__main__':print(json.dumps(check()))