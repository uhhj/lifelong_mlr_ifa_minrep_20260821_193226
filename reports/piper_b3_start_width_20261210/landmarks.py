"""Compare landmarks in paired start images against the dense-start demonstration."""
import json
import sys
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np


def inspect(project):
    tools=project/"agilex_data_tools"
    folder=tools/"recordings/20261209_203552_2572636/episode0/camera/color"
    def demo(view):
        p=sorted((folder/view).glob("*.jpg"),key=lambda f:Decimal(f.stem))[35]
        return cv2.resize(cv2.imread(str(p)),(192,144),interpolation=cv2.INTER_AREA)
    demos=[demo("overhead"),demo("wrist")]
    def displacement(template_image,image,point,radius):
        x,y=point
        patch=template_image[y-radius:y+radius+1,x-radius:x+radius+1]
        left,top=max(0,x-radius-25),max(0,y-radius-25)
        area=image[top:y+radius+26,left:x+radius+26]
        result=cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,pos=cv2.minMaxLoc(result)
        return {"dxy":[left+pos[0]+radius-x,top+pos[1]+radius-y],"ncc":round(score,3)}
    out={}
    for stamp in ("142853","143122","143210","143319","143524","145609","145756","150037","150120","150224"):
        path,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        r=next(json.loads(s) for s in path.read_bytes().splitlines() if b'"sent":' in s)
        src=cv2.imread(str(path.with_suffix("")/r["images"]["model"]))
        views=np.split(src,2,axis=1)
        out[stamp]={k:[displacement(demos[v],views[v],xy,n) for n in (6,8,10)] for k,v,xy in
                    [("wrist_upper_handle",1,(72,84)),("wrist_block",1,(85,54)),("overhead_handle",0,(88,31)),("overhead_block",0,(114,33))]}
    return out


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]))))
