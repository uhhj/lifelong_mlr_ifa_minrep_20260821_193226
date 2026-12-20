"""Extra offline arm supervision. This module does not open any of the three audit logs.
No commands from the off-path examples are used as targets.
"""
from common import *
import cv2
from functools import lru_cache
from ready_predictor import E15
cv2.setNumThreads(1)
# Prefixes with observable handle approach followed by pull. Later phases retained
# separately as foils and as preservation examples, never as successful episodes.
ON=['140729','140850','141005','150612','150856','154455','154856','164728',
    '165020','191741','191910','192500','192626','192759','193053']
SHIFT={'130225':128,'222854':124,'222736':108}
# Independent positive and off-course references for model selection.
HOLD=['204039','204232','204436','204546','204811']
PROBE={'130717':126,'222614':100}
ROSTER=ON+list(SHIFT)+HOLD+list(PROBE)
assert len(set(ROSTER))==len(ROSTER) and '205040' not in ROSTER
def source(tag):
    assert tag in ROSTER
    return next((WORK/'policy_runs').glob('20261217_'+tag+'_*I2-*.jsonl'))
@lru_cache(maxsize=40)
def pic(p):
    v=cv2.imread(str(p))
    assert v.shape==(144,384,3)
    return np.stack(np.hsplit(cv2.cvtColor(v,cv2.COLOR_BGR2RGB),2))

@torch.inference_mode()
def extract(tag,net):
    file=source(tag)
    d=file.with_suffix('')
    held=tag in HOLD+list(PROBE)
    shift=tag in SHIFT or tag in PROBE
    rows=[json.loads(x)for x in file.open('rb')if b'"sent":' in x]
    if not shift:
        c=next(j for j,v in enumerate(rows) if v['sent'][6]==5)
        # Use natural return/push views for the longer records too.
        limit=len(rows)if tag in ['150612','154455','164728','191741','191910','192626','193053','204232','204811']else c+60
    else:
        limit=c=(SHIFT|PROBE)[tag]
    rows=rows[:limit]
    assert all(v['full']for v in rows)
    table={}
    for line in (d/'inputs.jsonl').open('rb'):
        if b'"mode_at_query": "execute"' not in line:continue
        v=json.loads(line)
        table[v['stamp']]=v
        if v['stamp']==rows[-1]['stamp']:break
    net.reset_history();net.clear_frames()
    feats=[];views=[];states=[];pose=[]
    for row in rows:
        val=table[row['stamp']]
        w=val['window']
        seq=[tuple(r['cameras'][k]['sequence']for k in ('external','wrist'))for r in w]
        assert len(w)==8 and (np.diff(seq,axis=0)==1).all()
        images=np.stack([pic(d/r['images']['model'])for r in w])
        obs=val['plan']['state_rows']
        assert all(t is not None for t in obs)
        pred=net.predict_window(images,dict(q=val['q'],state_rows=obs),val['history'],seq)
        assert net.trace['ready']
        feats.append(net.latent.clone())
        views.append(net.visual.half())
        states.append(np.array(obs,'f'))
        pose.append(row['q'])
    q=np.array(pose,'f')
    assert np.max(abs(np.stack(states)[:,-1]-q))<1.e-4
    xyz=fk(q[:,:6])[0]
    if not shift:
        assert xyz[c,2]<40 and xyz[c,1]>190 and xyz[c+55,1]<xyz[c,1]-44
    data=dict(z=torch.cat(feats).cpu(),v=torch.cat(views).cpu(),obs=torch.tensor(np.stack(states)),q=torch.from_numpy(q),
              stamps=torch.tensor([r['stamp'] for r in rows]),shift=shift,c=c,hold=held)
    if not shift:
        data['actual']=torch.tensor([r['sent']for r in rows],dtype=torch.float32)
    path='ref_'+tag+'.pt'
    pt(path,data)
    return dict(tag=tag,source=sha(file),export=sha(OUT/path),n=len(rows),approach=c,
                held=held,off_path=shift,z_at_c=None if shift else round(float(xyz[c,2]),2),
                pull_mm=None if shift else round(float(xyz[c,1]-xyz[c+55,1]),2))
def run():
    setup()
    path=OUT/'support.json'
    items=read(path)['items'] if path.exists() else []
    net=E15(PROFILE)
    for tag in ROSTER:
        if any(z['tag']==tag for z in items):continue
        row=extract(tag,net)
        items.append(row)
        save('support.json',dict(items=items,complete=len(items)==len(ROSTER),
            sha=FROZEN,peak_mib=torch.cuda.max_memory_reserved()/1048576))
        print(tag,row['n'],row['approach'],row['pull_mm'],flush=True)
    assert unchanged()
if __name__=='__main__':run()
