"""Offline B3 release study. Archived windows and original demonstrations only."""
import sys,json,hashlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np

def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(f):
    a=rows(f)
    b=[r for r in a if r.get('sent') and r.get('mode')=='execute']
    o={r["stamp"]:r for r in rows(f.with_suffix('')/'inputs.jsonl') if r["mode_at_query"]=='execute'}
    return a,b,[o[r['stamp']] for r in b]
def wall(e,r):
    return datetime.fromtimestamp((e['wall_ns']+r['mono_ns']-e['mono_ns'])/1e9,timezone(timedelta(hours=8))).strftime('%H:%M:%S')

import cv2
cv2.setNumThreads(1)
def vec(x):return np.round(x,3).tolist()
def r(x):return round(float(x),3)
def setup(station):
    global fk,mat
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    train=station.parents[1]/'offline_diagnostics/b3_drawer_staged_20261213'
    x,y=read(train/'index.json')['data']['axis']
    mat=np.array([[x,-y,0],[y,x,0],[0,0,1]])
    return mat
def xyz(q):return fk(np.asarray(q,dtype=float)[...,:6])[0]@mat

def select(station):
    logs=station.parent/'policy_runs'
    key='B3-Drawer-J35-Wrist-E03-5-20261214'
    def one(s,k):
        path,=logs.glob('20261214_'+s+'_*_'+k+'.jsonl')
        return path
    latest=[one(s,key)for s in ["192106","192223","192404","192526","192724","192854","193003","193200","193304","193354","193550"]]
    return latest

ROOT=Path(__file__).resolve().parent
KEY='B3-Drawer-J35-Wrist-E03-5-20261214'

def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def archive(f):
    from i1_schedule import seq_of,stamp_of
    a,b,c=get(f)
    cache={}
    for j,item in enumerate(c):
        pix=[]
        pairs=[]
        for frame in item['window']:
            name=frame['images']['model']
            if name not in cache:
                rgb=cv2.imread(str(f.with_suffix('')/name))[:,:,::-1]
                cache[name]=np.stack(np.split(rgb,2,axis=1))
            pix.append(cache[name])
            pairs.append(tuple(frame['cameras'][n] for n in ['external','wrist']))
        stamps=list(map(stamp_of,pairs))
        assert len(pairs)==8 and stamps[-1]==item['stamp']==b[j]['stamp']
        plan=item['plan']
        query=dict(q=item['q'],mode_at_query='execute',execution=1,
                   previous_sent=b[j-1]['sent'] if j else item['q'],
                   previous_stamp=b[j-1]['stamp'] if j else None,state_rows=plan['state_rows'])
        if plan.get('real_window_recovery'):
            query['real_window_recovery']=plan['real_window_recovery']
        yield j,item,b[j],(np.stack(pix),query,stamps,list(map(seq_of,pairs)))

def profile(station):
    p=read(station/'profiles.json')[KEY]
    assert p['gripper_close_mm']==5 and p['gripper_open_mm']==55 and p['gripper_transport']=='pika_usb17'
    return p

def hashes(station):
    return {p.relative_to(station).as_posix():digest(p)
            for p in sorted([station/'profiles.json',*station.glob('*.py'),
                *(station/'b3_retry15').glob('*.*'),*(station/'wrist_approach').glob('*.*')]) if p.is_file()}

def events(goals):
    return [[i+1,int(v)] for i,v in enumerate(goals) if i==0 or goals[i-1]!=v]
