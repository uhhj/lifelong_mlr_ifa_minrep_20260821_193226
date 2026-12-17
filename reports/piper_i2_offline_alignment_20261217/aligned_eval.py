from aligned import *
from engine import Engine, keys, stream
import hashlib
def record(mem,eng,key,params,tag):
    ix,q,v=inputs(key)
    decisions=mem.infer(q,v,params)
    eng.reset()
    rows=[]
    for k,(i,offsets,stack,st,plan) in enumerate(stream(key)):
        assert i==ix[k] and np.allclose(q[k],st[-1],atol=1e-5)
        d=decisions[k]
        front=eng.eval(stack.copy(),st,False)
        back=eng.eval(stack.copy(),st,True)
        pred,jaw=fuse(d,front,back)
        eng.consume(jaw[offsets])
        rows.append((pred,jaw,d['contact'],d['post'],d['phase'],d['delta'],d['closed']))
    rel,jaw,contact,post,stage,move,closed=map(np.asarray,zip(*rows))
    assert np.isfinite(rel).all() and set(np.unique(jaw))<={0,1,2,3}
    np.savez(root/f'{tag}_{key}.npz',ix=ix,rel=rel,jaw=jaw,contact=contact,post=post,stage=stage,move=move,closed=closed)

def err(key,tag):
    m=marks[int(key)]
    src=np.load(root/f'{tag}_{key}.npz')
    ix=src['ix']
    x,r=fk(state[ix,:6])
    delta=(src['rel'][:,:,:3]@r.transpose(0,2,1))
    target=fk(state[ix[:,None]+np.arange(1,9),:6])[0]-x[:,None]
    diff=delta-target
    dist=np.linalg.norm(diff,axis=2)
    actual=np.isin(src['jaw'],[1,2])
    expected=np.isin(phase(m,ix[:,None]+np.arange(8)),[1,2,4,5,7])
    c,h,r1=m['close'],m['hold'],m['release']
    c2,_,_,_,r2=m['second']
    push=m['push']
    def part(mask):
        def avg(ar,ok=mask):
            return float(ar[ok].mean()) if ok.any() else None
        move=mask&(np.linalg.norm(target[:,-1],axis=1)>5)
        dot=(target[:,-1]*delta[:,-1]).sum(1)
        return [avg(dist),avg(dist[:,-1]),avg(abs(diff[:,-1,2])),avg(dot>0,move),avg(expected==actual)]
    sections=[ix<c,(ix>=c-24)&(ix<c),(ix>=c)&(ix<h),(ix>=h)&(ix<r1),
              (ix>=r1)&(ix<c2),(ix>=c2)&(ix<r2),(ix>=r2)&(ix<push),ix>=push,ix>=0]
    preds=actual.ravel()
    indices=(ix[:,None]+np.arange(8)).ravel()
    def event(ref,left,right,desired):
        t=indices[1:][(np.diff(indices)==1)&(preds[:-1]!=preds[1:])&(preds[1:]==desired)]
        hit=t[(t>=left)&(t<right)]
        return int(hit[0]-ref) if len(hit) else None
    events=[event(c,m['start'],(c+r1)//2,1),event(r1,(c+r1)//2,(r1+c2)//2,0),
            event(c2,(r1+c2)//2,(c2+r2)//2,1),event(r2,(c2+r2)//2,(r2+push)//2,0),event(push,(r2+push)//2,m['stop'],1)]
    return dict(n=len(ix),parts=[part(t) for t in sections],events=events)

def aggregate(items):
    a=np.array([i['parts']for i in items],float)
    e=np.array([i['events']for i in items],float)
    return dict(n=int(sum(i['n'] for i in items)),parts=[[None if not np.isfinite(t) else round(t,4)for t in row] for row in np.nanmean(a,0)],
                events=[[int(np.isfinite(t).sum()),round(float(np.nanmean(abs(t))),3) if np.isfinite(t).any() else None] for t in e.T],
                times=[i['events']for i in items])
def summary(mode,tag):
    return aggregate([err(k,tag)for k in keys(mode)])
def score(data):
    # Validation-only objective in mm with costs for direction, intent and missed events.
    a=np.array(data['parts'],float)
    costs=a[:,1]+.55*a[:,2]+8*(1-a[:,3])+36*(1-a[:,4])
    timing=sum((8-n)*30+n*(err or 0)for n,err in data['events'])/40
    return float(costs@[.15,.19,.14,.12,.08,.08,.06,.06,.12]+.55*timing)
grid=[[1.6,.45,.65,.6],[1.3,.58,.71,.48],[2,.45,.66,.72]]
if __name__=='__main__':
    eng=Engine()
    mem=Memory()
    if sys.argv[2]=='select':
        tab={'old':summary('val','old')}
        for j,params in enumerate(grid):
            tag=f'a{j}'
            for k in keys('val'):
                record(mem,eng,k,params,tag)
            tab[tag]=summary('val',tag)
            print(tag,score(tab[tag]),tab[tag]['parts'][:2],tab[tag]['events'])
        best=min(list(tab)[1:],key=lambda k:score(tab[k]))
        save('aligned_selection.json',dict(best=best,params=grid[int(best[1:])],val=tab,
             scores={k:score(v)for k,v in tab.items()}))
    else:
        params=rd(root/'aligned_selection.json')['params']
        for mode in ['field','test']:
            for k in keys(mode):
                record(mem,eng,k,params,'aligned')
                print('complete',k)
        save('aligned_test.json',{tag:summary('test',tag) for tag in ('old','aligned')})
    print('done')
