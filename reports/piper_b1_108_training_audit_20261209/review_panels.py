"""Private visual review of pickup, release, and withdrawal, in raw row order."""
from pathlib import Path
import sys,json,cv2,numpy as np

def tile(path,dims,roi=None):
    image=cv2.imread(str(path))
    if roi:
        x,y,w,h=roi;image=image[y:y+h,x:x+w]
    return cv2.resize(image,dims,interpolation=cv2.INTER_AREA)

def main(root,work):
    rows=[r for r in json.loads((work/'source_identity.json').read_bytes()) if r['outcome']=='success'][::-1]
    private=work/'private_sheets';private.mkdir(exist_ok=True)
    panels=[]
    for j,item in enumerate(rows,1):
        ep=root/item['id']
        lines=[json.loads(x) for x in (ep/'alignment.jsonl').read_bytes().splitlines()]
        g=np.array([v['feedback']['gripper_mm'] for v in lines])
        candidate=np.flatnonzero(np.maximum.accumulate(g)-g>=8)
        c=int(candidate[0]) if len(candidate) else 0
        op=np.diff(g,n=1);op4=g[4:]-g[:-4];op4[:c]=-np.inf
        r=min(len(g)-1,int(np.argmax(op4))+2)
        files=sorted((ep/'episode0/camera/color/overhead').glob('*.jpg'))
        assert len(files)==len(g)
        group=[]
        # Latest B1 layout: blue dish in the upper central-right part of the overhead image.
        for i in (0,min(c+8,len(g)-1),r,min(r+15,len(g)-1),len(g)-1):
            group.append(tile(files[i],(125,94)))
        for i in (c,r,len(g)-1):
            group.append(tile(files[i].parent.parent/'wrist'/files[i].name,(125,94)))
        strip=np.hstack(group);strip=cv2.copyMakeBorder(strip,16,0,0,0,cv2.BORDER_CONSTANT,value=(50,50,50))
        cv2.putText(strip,f"{j:03d} {item['id'][9:15]}  c{c} r{r} end{len(g)-1}",(3,12),0,.4,(255,255,255),1)
        panels.append(strip)
        if j%9==0:
            cv2.imwrite(str(private/f'group_{j//9:02d}.jpg'),np.vstack(panels),[1,86])
            panels=[]
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
