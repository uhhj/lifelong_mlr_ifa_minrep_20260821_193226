"""Diagnostic partial interventions. No extrapolation to field success."""
from aligned import *

def diagnostic(k,params,mem):
    m=marks[k]
    ix=windows(m)
    sel=ix[(ix>=m['close']-24)&(ix<=m['close']+4)]
    assert len(sel)>0
    q=state[sel].astype(float)
    q[:,6]=55
    v=observed(m,sel)
    history=mem.infer(q,v,params)
    aux=np.array([d['aux']for d in history])
    present=np.any(aux>.5,1)
    first=sel[present]
    t=sel-m['close']
    true=(t[:,None]+np.arange(8)>=0)
    return [int(t.min()),int(t.max()),int(first[0]-m['close']) if first.size else None,
            round(float(((aux>.5)==true).mean()),4)]

def field_joints(k):
    f=files[k]
    ids,t,q,p,a,h=fields(f)
    results={}
    for label in ('old','aligned'):
        data=np.load(root/f'{label}_field{k}.npz')
        pose=data['rel']
        dq=np.array([np.rad2deg(solve(q[i,:6],v)-q[i,:6])for i,v in zip(ids,pose)])
        diff=np.abs(dq)
        i,j,u=np.unravel_index(diff.argmax(),diff.shape)
        results[label]=dict(peak=[int(ids[i]),int(j),int(u+1),round(float(diff.max()),3)],
            near_max=round(float(diff[(ids>=64)&(ids<=104)].max()),3),
            near_first=round(float(diff[(ids>=64)&(ids<=104),0].max()),3))
    return results

if __name__=='__main__':
    mem=Memory()
    params=rd(root/'aligned_selection.json')['params']
    results=[diagnostic(k,params,mem)for k,m in enumerate(marks) if m['split']=='test']
    save('stress.json',dict(aux55=results,joints=[field_joints(k)for k in range(2)]))
