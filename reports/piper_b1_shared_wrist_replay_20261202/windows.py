from pathlib import Path
import json
import sys
import cv2
import numpy as np
KEY='B1-ode74-relative-20261202'
IDS=('20261202_195144_3239719','20261202_195428_3240347','20261202_195620_3240574')
def rows(path):
    return [json.loads(l) for l in path.open()]
def session(work, sid):
    f=work/'policy_runs'/f'{sid}_{KEY}.jsonl'
    main=rows(f)
    capture=f.with_suffix('')
    index={r['stamp']:r for r in rows(capture/'inputs.jsonl')}
    sent=[r for r in main if r.get('mode')=='execute' and 'sent' in r]
    return main,capture,index,sent
def windows(index,sent):
    last=-8
    for j,r in enumerate(sent):
        if j+7<len(sent) and j-last>=8 and index[r['stamp']]['plan']['chunk_stamp']==r['stamp']:
            yield j
            last=j
if __name__=='__main__':
    work=Path(sys.argv[1])
    for ix, sid in enumerate(IDS):
        main,capture,index,sent=session(work,sid)
        tiles=[]
        for j in windows(index,sent):
            img=cv2.imread(str(capture/sent[j]['images']['scene']))[:,640:]
            tile=cv2.resize(img,(224,168),interpolation=cv2.INTER_AREA)
            tile=cv2.copyMakeBorder(tile,21,0,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(tile,f'{j}  z={sent[j]["tip_xyz_mm"][2]:.0f}',(5,15),0,.48,(255,255,255),1)
            tiles.append(tile)
        while len(tiles)%4:tiles.append(tiles[0]*0)
        cv2.imwrite(f'sheet{ix}.jpg',np.vstack([np.hstack(tiles[j:j+4]) for j in range(0,len(tiles),4)]))
