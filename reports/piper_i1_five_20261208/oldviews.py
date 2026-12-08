"""I1 v3 matched offline validation. Read only the local archived sessions and v3 experiment."""
import sys, json
import numpy as np, cv2
from pathlib import Path
from collections import Counter
run,station=map(Path,sys.argv[1:3])
files=list(map(Path,sys.argv[3:5]))
sys.path.insert(0,str(run/'code'))
import evaluate as ev
from evaluate_v3 import wrist_left
cache=run/'cache'
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]
def arr(k):return np.load(cache/(k+'.npy'),mmap_mode='r')
Q,T,I,TS,P=map(arr,['state','command','images','stamps_ns','prefix'])
meta=read(cache/'metadata.json')
camera=read(station/'wrist_camera.json')
def rgb(p):
 b=cv2.imread(str(p))
 return np.stack(np.split(b[:,:,::-1],2,axis=1)).transpose(0,3,1,2).copy()
import base64
d=station.parent/'recordings'/meta['episodes'][51]['episode_id']/'episode0/camera/color'
n=read(cache/'startup.json')[51]['start_source_row']
ref=np.hstack([cv2.imread(str(sorted((d/key).glob('*.jpg'))[n])) for key in ['overhead','wrist']])
pics=[ref]
for p in [next(files[0].parent.glob('20261207_184028*I1*.jsonl')),*files]:
 x=next(x for x in lines(p) if x.get('sent_ids'))
 pics.append(cv2.imread(str(p.with_suffix('')/x['images']['scene'])))
print(json.dumps([base64.b64encode(cv2.imencode('.jpg',im,[1,94])[1]).decode() for im in pics]))
