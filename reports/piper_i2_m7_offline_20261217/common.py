from pathlib import Path
import sys,json,hashlib,os,time
sys.path.insert(0,sys.argv[2])
from inputs import *
from scipy.spatial.transform import Rotation as R
D=Path(__file__).resolve().parent
N='I2-Drawer-J35-E03-M6-5-30-20261217'
def put(n,v):
    (D/n).write_text(json.dumps(v,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def digest(o):return hashlib.sha256(json.dumps(o,sort_keys=True).encode()).hexdigest()
def snapshot():
    p=rd(s/'profiles.json')[N]
    assert (p['duration'],p['gripper_close_mm'],p['field_m6']['cube_mm'],p['gripper_open_mm'],p['gripper_transport'])==(30,5,30,55,'pika_usb17')
    weights={}
    for item in [p['staged']['front'],p['staged']['post'],p]:
        weights[item['checkpoint']]=item['sha256']
    for k in ['aligned_a0','cube_m3','release_m4']:
        z=p[k]
        for file,h in (z['sha256'].items() if isinstance(z['sha256'],dict) else [('',z['sha256'])]):
            weights[str(Path(z['path'])/file)]=h
    weights[p['wrist_file']]=p['wrist_sha256']
    weights[p['field_m5']['bank']]=p['field_m5']['sha256']
    assert all(sha(s.parent/k)==v for k,v in weights.items())
    return dict(weights=digest(weights),station=digest({f.name:sha(f) for f in sorted(s.glob('*.py'))+[s/'profiles.json']}))
ref6=rd(i2/'field_m6_20261217'/'evidence.json')['runs']
F=[f for f in sorted(logs.glob('20261217_*'+N+'.jsonl')) if f.name[9:15] in '191634 191741 191910 192359 192500 192626 192759 192946 193053'.split()]
gap=cache('gap_after')
command=cache('command')
splits=['train','val','test']
def indices(m):
    a=cache(m['split'])
    left=m['second'][-1]
    i=a[(a>=left)&(a+8<m['stop'])]
    return i[~gap[i[:,None]+np.arange(-7,8)].any(1)]
