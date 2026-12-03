"""Inspect the overhead block at frozen replay indices; summaries contain no images."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import ndimage


def region(native, uv):
    # Crop around the independent episode-level block location. A visible
    # component can cover just a fragment when the gripper occludes the block.
    x,y=np.rint(uv).astype(int)
    patch=native[y-40:y+40,x-40:x+40]
    white=np.median(native[290:430:6,555:625:6],axis=(0,1)).clip(20)
    b,g,r=(patch.astype(float)/white).transpose(2,0,1)
    wood=(r-g>.020)&(r-g<.28)&(g-b>.065)&(g-b<.255)&(g>.40)&(g<1.16)
    cc,n=ndimage.label(ndimage.binary_opening(wood,structure=np.ones((2,2))))
    options=[]
    for i,(sy,sx) in enumerate(ndimage.find_objects(cc),1):
        yy,xx=np.nonzero(cc==i)
        if len(xx)<45 or abs(np.median(xx)-40)>16 or abs(np.median(yy)-40)>17:
            continue
        options.append((len(xx),sx.start,sy.start,sx.stop,sy.stop))
    return patch.copy(),max(options,default=None)


def sheet(frames, file):
    tiles=[]
    for key,patch,bb in frames:
        tile=cv2.resize(patch,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST)
        if bb:
            n,x,y,X,Y=bb
            cv2.rectangle(tile,(round(1.5*x)-1,round(1.5*y)-1),(round(1.5*X),round(1.5*Y)),(220,100,15),1)
        tile=cv2.copyMakeBorder(tile,0,20,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(tile,str(key),(3,134),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
        tiles.append(tile)
    cols=8
    tiles.extend([np.zeros_like(tiles[0])]*((-len(tiles))%cols))
    cv2.imwrite(str(file),np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]))


def collect(work, refs, dest):
    old=work/'offline_diagnostics/b1_vision_contrasts_20261124'
    sys.path.insert(0,str(old))
    from assess import reviewed
    pairs=json.loads((old/'geometry.json').read_bytes())['pairs']
    used={e for pair in pairs for e in pair}
    measured={}
    sheets={}
    def record(group,key,native,uv):
        patch,bb=region(native,uv)
        sheets.setdefault(group,[]).append((key,patch,bb))
        measured.setdefault(group,{})[str(key)]=bb
    labels=sorted([r for r in reviewed(work,old) if r['episode'] in used],key=lambda v:v['episode'])
    assert len(labels)==32
    for i,row in enumerate(labels):
        files=sorted((row['folder']/'episode0/camera/color/overhead').glob('*.jpg'),key=lambda v:Decimal(v.stem))[row['first']:]
        for group,frame in [('reference',row['frame']),('placement',row['close']-18)]:
            record(group,i,cv2.imread(str(files[frame])),row['uv'])
    archived_keys=json.loads(refs.read_bytes())
    field=archived_keys.get('field',archived_keys)
    for short,items in field.items():
        folder,=sorted(x for x in (work/'policy_runs').glob('20261202_'+short+'*_B1-pure*') if x.is_dir())
        logs=[json.loads(s) for s in (folder/'inputs.jsonl').read_bytes().splitlines()]
        for i,ref in enumerate(items):
            candidates=[c for c in logs if c['cameras']['wrist']['host_monotonic_ns']==ref['w'] and c['cameras']['wrist']['sequence']==ref['seq']]
            row=candidates[0]
            record(short,i,cv2.imread(str(folder/row['images']['scene']))[:,:640],ref['uv'])
    for g,ims in sheets.items(): sheet(ims,dest/(g+'.jpg'))
    (dest/'boxes.private.json').write_text(json.dumps(measured))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('work','field_keys','private_output'):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    collect(args.work,args.field_keys,args.private_output)
