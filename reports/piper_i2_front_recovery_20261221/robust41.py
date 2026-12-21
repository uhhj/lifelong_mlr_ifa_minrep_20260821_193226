"""Evaluate observed grip opportunities, hybrid contexts and empty-close recovery separately."""
from branch41 import *
from proposal41 import heads
from jointview_predictor import Cursor
from side41 import paired_examples,normalset
from project41 import trace
GOOD=[1,3,4,10];MISS=[2,5,7,8,6,9,11,12]
def record(i):
    a=data('lite%d'%i);v=data('visual%d'%i)['pt']
    x=vector(*describe(a['h']),v)
    d=shift(x[:1],data('origin')['beta'])
    return a,x,d
def cross(net,sets):
    s=np.vstack([sets[q][2]for q in MISS])
    result=[];healthy={}
    for i in GOOD:
        a,x,_=sets[i]
        j=np.flatnonzero(a['u'][:,6]==5)[0]
        f=available(np.tile(x[j],(len(s),1)),s)
        y=net(torch.from_numpy(f)).argmax(1)
        result.append(int((y==0).sum()))
    for sp in ['val','test']:
        a,_,x=first(sp)
        k=np.array([np.flatnonzero((a['e']==i)&(a['code']==0)&a['mask'])[0] for i in range(8)])
        f=available(np.repeat(x[k],len(s),axis=0),np.tile(s,(8,1)))
        y=net(torch.from_numpy(f)).argmax(1)
        u=shift(x[a['j0']],data('origin')['beta'])[a['e']]
        v=net(torch.from_numpy(available(x[k],u[k]))).argmax(1)
        healthy[sp]=dict(aligned=int((y==0).sum()),n=len(y),original=int((v==0).sum()),original_n=len(k))
    return dict(per_contact=result,n=32,total=sum(result),demonstration=healthy)
def count(net,sets):
    out=[]
    for i in range(1,13):
        a,x,d=sets[i]
        p=net(torch.tensor(available(x,np.repeat(d,len(x),0)))).argmax(1).numpy()
        c=np.flatnonzero(a['u'][:,6]==5)
        k=c[0]+1 if i in GOOD else len(p)
        r=p[:k]
        out.append(dict(episode=i,transitions=int(np.sum(r[1:]!=r[:-1])),changed=int(r.sum()),
            uncorrected=int((p[c]==0).sum())if i in MISS else None))
    return out
def retain_empty(start,mode='conditional'):
    i=8
    a=data('lite8');z=data('base8');pt=data('visual8')['pt']
    tracks=data('tracks8')['points']
    spec=config();net=heads(spec);net['close']=loadnet(spec['closing'])
    if mode=='conditional':model=Conditional(cal1(),spec,net)
    else:model=Front(cal1(),spec,net)
    h=a['h'].astype('f').astype(float);c=Cursor();hits=[];uses=0;opens=0
    for k,row in enumerate(z['obs']):
        code=WIDTH.index(z['hand'][k]);part=int(z['part'][k])
        if k<start:
            if model.start is None:model.start=shift(vector(*describe(h[:1]),pt[:1]),model.beta)
            model.intent.opt=pt[k:k+1]
            phase,s,v,d=model.cursor.step(row[None],code,part)
            if phase!='base':code=2
        else:
            model.window=(tracks[k],None)
            goal,code,part,w,phase,d=model.step(row[None],h[k:k+1],pt[k:k+1],z['prior'][k],code,part)
            if w>0:hits.append(k)
            if code==2:opens+=1
        if phase in ('release','opening'):c.last=2
        elif c.route(code,part):uses+=1;model.cursor.done=True
    return dict(resume=start,alignment=len(hits),open=opens,pick=uses,n=len(pt)-start)
@torch.no_grad()
def compare():
    sets={i:record(i)for i in range(1,13)}
    spec=config();src=loadnet(spec['recovery']);alt=loadnet(spec['closing'])
    g=paired_examples('val',3981,7500)
    out={}
    for name,net in [('paired',src),('side',alt)]:
        arr=count(net,sets)
        cc=cross(net,sets)
        out[name]=dict(cross=cc,validation_offset=int((net(g).argmax(1)==0).sum()),validation_n=len(g),all_as_motion=sum(r['transitions']for r in arr),
           missed_fixes=sum(r['uncorrected']or 0 for r in arr),trace=arr)
    out['kept_history']=[retain_empty(j)for j in (205,220,225,229)]
    return out
if __name__=='__main__':
    torch.set_num_threads(2)
    ans=compare()
    save('robust',ans)
    for k in ['paired','side']:emit(k,ans[k]['cross'],ans[k]['all_as_motion'],ans[k]['missed_fixes'])
    emit(ans['kept_history'])
    emit('COMPLETE')
