"""Validation lock for the post-only change. No field trajectories are read here."""
from eval_staged import *
from pathlib import Path
O=Path(__file__).resolve().parent/'delay'

def select(net,e):
    if e==0:
        load_branch(net,'OBS',35)
        return T.file_hash(D/'OBS/ema_035.pt')
    path=O/f'ema_{e:03d}.pt'
    sha=T.file_hash(path)
    assert read(O/'history.json')[e-1]['sha']==sha
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['epoch']==e and ck['config']['train_only'] and ck['config']['label_source']==T.file_hash(D/'OBS/ema_035.pt')
    head=torch.nn.ModuleDict({'field':net.field,'gripper':net.gripper})
    assert all(torch.equal(x.detach().cpu(),ck['ema']['gripper.'+k]) for k,x in net.gripper.state_dict().items())
    head.load_state_dict(ck['ema'],strict=True)
    net.eval()
    return sha

def objective(s):
    # Same risk function plus weight for closed, adjacent outward motion at onset.
    return risk(s)+sum(w*(1-s[k][0]/s[k][1]) for k,w in [('init',3),('pair',3)])+s['lateral32']/50

def calc(ds,front,post,split,epochs):
    data=prep(episodes(ds,split),front,post)
    shifted=[]
    for ep in data:
        obs=ep['obs'].copy()
        m=ep['marker']
        mask=(ep['ids']>=m['hold'])&(ep['ids']<m['release'])
        obs[mask,6]=float((30-post.state_center[6])/post.state_scale[6])
        shifted.append(dict(ep,obs=obs))
    out=[]
    for e in epochs:
        while e>0 and (not (O/'history.json').exists() or len(read(O/'history.json'))<e):
            time.sleep(3)
        sha=select(post,e)
        normal=evaluate(data,ds,post,'P0hold',e)['summary']
        stress=evaluate(shifted,ds,post,'P0hold',e)['summary']
        if e:
            # Direction can include a post-stage chunk before the demonstrator closes.
            # audit_delay.py separately checks each frozen front prediction and jaw class.
            for k in ('close','release','hold','reopen','early'):
                assert normal[k]==out[0]['recorded'][k]
                assert stress[k]==out[0]['width30'][k]
        value=.5*(objective(normal)+objective(stress))
        row=dict(epoch=e,recorded=normal,width30=stress,objective=value,sha=sha)
        out.append(row)
        print(split,e,round(value,4),normal['pair'],normal['drift32'],stress['init'],flush=True)
        T.json_write(O/(split+'.json'),out)
    return out

def main():
    ds=tr.Dataset('J')
    front=model(ds,False)
    post=model(ds,True)
    load_branch(post,'OBS',35)
    cand=[0,1,2,3,4,5,6,8,10,12,15,20]
    val=calc(ds,front,post,'val',cand)
    chosen=min(val[1:],key=lambda r:(r['objective'],r['epoch']))
    lock=dict(epoch=chosen['epoch'],weight=chosen['sha'],baseline=val[0]['objective'],objective=chosen['objective'],
              selection='min validation among new checkpoints, recorded/width30 equal, earlier on tie',
              code=T.file_hash(Path(__file__)),val=T.file_hash(O/'val.json'))
    T.json_write(O/'locked.json',lock)
    test=calc(ds,front,post,'test',[0,chosen['epoch']])
    ref=read(D/'scores/test_OBS_035.json')['summary']
    for k in RATES:assert test[0]['recorded'][k]==ref[k]
    T.json_write(O/'scored.json',dict(lock=lock,observed=test,split_counts=[50,8,8]))
if __name__=='__main__':main()
