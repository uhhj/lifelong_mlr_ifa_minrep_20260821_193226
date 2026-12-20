"""I2 offline study. Resolve all paths relative to this separate experiment."""
from pathlib import Path
import os,sys,hashlib,json,time,math,copy
import numpy as np
import torch
from torch.nn import functional as F
from torch import nn
OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'incremental_i2_original_20261217'
STATION=OUT.parents[1]/'piper_test_console_pika_b1_full_v1'
JAW=OUT.parent/'i2_e15_ready_20261218'
sys.path[:0]=[str(BASE),str(STATION)]
import adapt as inc
from i1_eef_ik import fk
from catalog import catalog,WORK
PROFILE=catalog()['I2-MLR-IFA-E15-A23-20261218']
FROZEN='e5e12353f5955ed934313591a03f01e77bf7deb15448c155fc868d3c8c5dfd75'
JAW_HASH='051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436'
U=np.array(inc.CFG['input']['action_units'],np.float64)
C=inc.I2
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return inc.sha(Path(p))
def save(name,r):
    p=OUT/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=1,default=lambda v:v.tolist())+'\n')
    os.replace(tmp,p)
def pt(name,obj):
    p=OUT/name
    tmp=p.with_suffix('.part')
    torch.save(obj,tmp);os.replace(tmp,p)
def load(file):return torch.load(file,weights_only=True,map_location='cpu',mmap=True)
def sig(array):return hashlib.sha256(np.asarray(array,dtype='<i8').tobytes()).hexdigest()
def numpy(a):return a.detach().cpu().numpy()
def setup():
    inc.seed(42)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.70)
    torch.backends.cuda.matmul.allow_tf32=False
    assert PROFILE['checkpoint'].endswith('epoch015.pt')
    assert PROFILE['sha256']==sha(BASE/'epoch015.pt')==FROZEN
    assert PROFILE['jaw_step']['model']=='A23'
    assert PROFILE['jaw_step']['sha256']==sha(WORK/PROFILE['jaw_step']['path'])==JAW_HASH
    assert PROFILE['gripper_transport']=='pika_usb17' and PROFILE['field_m6']['cube_mm']==30
    assert [PROFILE[z]for z in ('gripper_close_mm','gripper_open_mm','duration')]==[5,55,30]
def decoder():
    net=inc.Decoder()
    cp=load(BASE/'epoch015.pt')
    assert cp['updates']==6855 and cp['epoch']==15 and cp['parent']==inc.PARENT
    assert cp['prompt']==inc.PROMPT and np.array_equal(cp['action_units'],U)
    net.load_state_dict(cp['decoder'],strict=True)
    return net.cuda().requires_grad_(False).eval()
def unchanged():
    files={x.name:sha(x)for x in STATION.iterdir()if x.suffix in ('.py','.json')and x.is_file()}
    return files==read(OUT/'before.json') and sha(BASE/'epoch015.pt')==FROZEN and sha(JAW/'step_A23.pt')==JAW_HASH
def index(sp):
    assert sp in ('train','val','test')
    data=read(C/'metadata.json')
    assert data['camera_order']==['overhead','wrist']
    episodes=[e for e in data['episodes']if e['split']==sp]
    stats=read(BASE/'index.json')['splits']['I2'][sp]
    ids=np.load(BASE/'windows.npz')['I2_'+sp]
    assert len(episodes)==stats['episodes'] and sig(ids)==stats['windows_sha']
    assert len(ids)==stats['windows'] and ids.shape[1]==8
    q,u,valid,gap,stamp=[np.load(C/(k+'.npy'))for k in ('state','command','gripper_valid','gap_after','stamps_ns')]
    end=ids[:,-1]
    ok=(ids[:,0]<len(q))
    assert np.all(np.diff(ids[ok],axis=1)==1)
    assert not gap[ids[ok,:-1]].any() and np.all(np.diff(stamp[ids[ok]],axis=1)>0)
    assert int((~valid[end]).sum())==stats['masked']
    assert len(set(end))==len(end) and np.all(np.diff(end)>0)
    group=np.full(len(end),-1)
    marks=[]
    for j,ep in enumerate(episodes):
        a,b=ep['start'],ep['stop']
        ix=np.flatnonzero((end>=a)&(end<b))
        assert len(ix)>0 and np.all(group[ix]==-1)
        block=ids[ix]
        assert np.all(((block>=a)&(block<b))|(block>=len(q)))
        group[ix]=j
        r=np.flatnonzero(valid[a:b])+a
        edge=r[1:][np.diff(u[r,6]>=50)]
        assert len(edge)>=5 and (u[edge[:5],6]>=50).tolist()==[False,True,False,True,False]
        marks.append(edge[:5])
    assert group.min()==0
    mark=np.array(marks)[group]
    phase=(end[:,None]>=mark).sum(1)
    return dict(ids=ids,q=q[end],u=u[end],valid=valid[end],phase=phase,group=group,
        end=end,start=np.array([e['start']for e in episodes])[group],edge=mark)
def summary():
    setup()
    assert unchanged() and sha(BASE/'windows.npz')==read(BASE/'index.json')['index_sha']
    assert sha(inc.ROOT/'ep009.pt')==inc.PARENT
    orig=read(BASE/'protocol.json')
    assert all(sha(BASE/n)==h for n,h in orig['inputs'].items())
    assert orig['old_replay']==0 and orig['start_task']==3
    orig_ids=read(BASE/'train_ids.json')['I2']
    info=read(C/'metadata.json')['episodes']
    assert len(info)==len(set(e['episode_id']for e in info))==66
    result={}
    for sp,expected in [('train',50),('val',8),('test',8)]:
        d=index(sp)
        assert d['group'].max()+1==expected
        if sp=='train':
            assert np.flatnonzero(d['group']<10).tolist()==orig_ids and len(orig_ids)==4567
        result[sp]=dict(episodes=expected,windows=len(d['ids']),hash=sig(d['ids']),
            phase_counts=np.bincount(d['phase'],minlength=6),masked=int((~d['valid']).sum()))
    return dict(partitions=result,e15=FROZEN,e10=inc.PARENT,a23=JAW_HASH,a23_epoch=13,
        e15_training_demos=10,e15_windows=len(orig_ids),e15_optimizer_steps=6855,old_replay=0,
        gripper=[5,30,55],transport=PROFILE['gripper_transport'],duration=30,
        station_before=sha(OUT/'before.json'),unchanged=unchanged())
if __name__=='__main__':
    r=summary();save('split.json',r);print(r,flush=True)
