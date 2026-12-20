"""Offline-only logged observations, including exact histories and confirmed sends."""
from common import *
from functools import lru_cache
import cv2
from ready_predictor import I2Ready
cv2.setNumThreads(1)
FILE_ID=[["20261220_133503","1a65f6a99517355d55d98df42670663e5abc9b5ae7c0be6c9e65204726008b00"],["20261220_134807","5d93dd5b1ea32e437e347fdb77d4c8dc1eee74c9d4d778a9664a6b327e70b4f7"],["20261217_205040","2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3"]]
def logs():
    result=[]
    for label,h in FILE_ID:
        p=next((WORK/'policy_runs').glob(label+'_*I2*.jsonl'))
        assert sha(p)==h
        result.append(p)
    return result
paths=logs()
@lru_cache(maxsize=128)
def picture(p):
    x=cv2.imread(str(p))
    assert x.shape==(144,384,3)
    return np.stack(np.hsplit(cv2.cvtColor(x,cv2.COLOR_BGR2RGB),2))

class Log:
    def __init__(self,n):
        file=paths[n]
        self.folder=file.with_suffix('')
        self.rows=[json.loads(v)for v in file.open('rb') if b'"sent":' in v]
        self.q=np.array([v['q']for v in self.rows])
        self.x=fk(self.q[:,:6])[0]
        self.close=next(i for i,v in enumerate(self.rows)if v['sent'][6]==5)
        self.limit=len(self.rows)
        self.index={}
        for v in (self.folder/'inputs.jsonl').open('rb'):
            if b'"mode_at_query": "execute"' not in v: continue
            it=json.loads(v)
            self.index[it['stamp']]=it
            if it['stamp']==self.rows[self.limit-1]['stamp']:break
        assert all(z['stamp']in self.index for z in self.rows[:self.limit])

    def args(self,i):
        r=self.index[self.rows[i]['stamp']]
        w=r['window']
        pix=np.stack([picture(self.folder/x['images']['model'])for x in w])
        query=dict(q=r['q'],state_rows=r['plan']['state_rows'],execution=1,mode_at_query='execute')
        return pix,query,r['history'],[tuple(x['cameras'][a]['sequence']for a in ('external','wrist'))for x in w]


def timecodes(n,L):
    t=next(json.loads(l)['mono_ns']for l in paths[n].open('rb') if b'"event": "start"'in l)
    return np.array([(v['mono_ns']-t)*1.e-9 for v in L.rows])
def merged(name):
    old=load(BASE/'epoch015.pt')
    data=load(OUT/(name+'_best.pt'))
    assert data['base']==FROZEN and data['jaw']==JAW_HASH
    decoder=old['decoder'].copy()
    new={'policy_head.'+k:v for k,v in data['model'].items()}
    assert sorted(new)==sorted(v for v in decoder if v.startswith('policy_head.'))
    assert all(decoder[k].shape==v.shape for k,v in new.items())
    decoder.update(new)
    output={**old,'decoder':decoder,'specialization':dict(name=name,updates=data['updates'],base=FROZEN,jaw=JAW_HASH)}
    path=OUT/(name+'_offline.pt')
    if not path.exists():pt(path.name,output)
    cfg=copy.deepcopy(PROFILE)
    cfg['checkpoint']=str(path.relative_to(WORK))
    cfg['sha256']=sha(path)
    check=load(path)
    assert all(torch.equal(v,check['decoder'][k]) for k,v in decoder.items())
    return cfg
@torch.inference_mode()
def capture(n,L,model,cache=True):
    ts=timecodes(n,L)
    model.reset_history()
    pred=[];latent=[];stage=[];jaw=[];chosen=[];logits=[];agree=[0]*5
    for j,row in enumerate(L.rows):
        g=model.predict_window(*L.args(j))
        tr=model.trace
        assert tr['ready'] and not tr['missing_state_indices']
        pred.append(g)
        jaw.append(g[6])
        stage.append(tr['m6_stage'])
        logits.append(tr['jaw_logits'])
        latent.append(model.core.latent.clone())
        chosen.append(tr['component'])
        if n<2:
            old=L.index[row['stamp']]['plan']
            for k,x in enumerate([g[:6]!=row['p'][:6],g[6]!=row['p'][6],tr['m6_stage']!=old['m6_stage'],
                           tr['jaw_logits']!=old['jaw_logits'],tr['component']!=old['component']]):
                agree[k]+=int(x)
    data=dict(z=torch.cat(latent).cpu(),q=torch.tensor(L.q),input=torch.tensor([L.index[r['stamp']]['plan']['state_rows'][-1]for r in L.rows],dtype=torch.float32),
        p=torch.tensor(pred,dtype=torch.float64),sent=torch.tensor([v['sent']for v in L.rows],dtype=torch.float64),
        stage=torch.tensor(stage),chosen=torch.tensor(chosen),logits=torch.tensor(logits,dtype=torch.float64),
        t=torch.from_numpy(ts),hash=FILE_ID[n][1],changes=agree)
    if cache:
        if n<2:assert not any(agree),agree
        pt('observed_%d.pt'%n,data)
    return data
def events(data):
    def edges(x):
        ar=numpy(x)
        ids=np.r_[0,np.where(ar[1:]!=ar[:-1])[0]+1]
        return [[int(i),round(float(data['t'][i]),4),int(ar[i])]for i in ids]
    return dict(n=len(data['q']),actual=edges(data['sent'][:,6]),head=edges(data['p'][:,6]),stage=edges(data['stage']))
def run():
    setup()
    result=[]
    sel=read(OUT/'selection.json')
    assert sha(OUT/(sel['selected']+'_best.pt'))==sel['sha']
    model=I2Ready(PROFILE)
    for n in range(3):
        data=capture(n,Log(n),model)
        value=dict(**events(data),hash=FILE_ID[n][1],shard=sha(OUT/('observed_%d.pt'%n)),disagree=data['changes'] if n<2 else None)
        result.append(value)
        print(n,value,flush=True)
    assert unchanged()
    save('archive.json',dict(inputs=result,selection=sha(OUT/'selection.json'),peak_mib=torch.cuda.max_memory_reserved()/1048576))
if __name__=='__main__':run()
