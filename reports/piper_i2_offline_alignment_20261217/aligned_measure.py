from common import *
def arr(x):
    return np.asarray(x).round(3).tolist()
def field_case(k):
    f=files[k]
    ids,t,q,p,a,h=fields(f)
    old,new=[dict(np.load(root/f'{v}_field{k}.npz')) for v in ['old','aligned']]
    assert np.array_equal(ids,new['ix']) and np.array_equal(ids,old['ix'])
    x,r=fk(q[ids,:6])
    anchor=fk(state[[m['close'] for m in marks if m['split']=='train'],:6])[0]
    def nearest(y):
        return np.linalg.norm(y[:,None]-anchor,axis=-1).min(1)
    def proj(rel):
        return x[:,None]+rel[:,:,:3]@r.transpose(0,2,1)
    def consume(src):
        return np.concatenate([v[[u['plan']['offset'] for u in h[i:b]]] for i,b,v in zip(ids,np.r_[ids[1:],len(q)],src)])
    def targets(src):
        mm=np.where(np.isin(consume(src['jaw']),[1,2]),5,55)
        return [[int(i),round(float(t[i]),3),int(mm[i])] for i in np.flatnonzero(np.r_[True,np.diff(mm)!=0])]
    def joints(src):
        return consume([solve(q[i,:6],rel) for i,rel in zip(ids,src['rel'])])
    oldq=joints(old)
    newq=joints(new)
    assert np.isfinite(newq).all()
    er=float(np.max(np.abs(oldq-p[:,:6])))
    assert er<1e-5
    seq=targets(old)
    assert seq==[[j,round(float(t[j]),3),v['pika_target_mm']]for j,v in enumerate(a)if v['pika_write_sent']]
    ends=[proj(rel)[:,-1] for rel in [old['rel'],old['raw'],new['rel']]]
    z=np.column_stack([x[:,2]]+[v[:,2]for v in ends])
    dist=np.column_stack([nearest(v)for v in [x]+ends])
    # Same observed time range, before either run's late hypothetical closure.
    sel=(ids>=64)&(ids<=104)
    near=np.argmin(dist[ids<=128,0])
    step=np.r_[ids[1:],len(q)]-ids
    offsets=[h[j]['plan']['offset'] for j in range(len(q))]
    diag=[]
    for yq in [oldq,newq]:
        residual=np.abs(np.rad2deg(yq-q[:,:6]))
        diag.append(arr(np.percentile(np.max(residual,1),[50,90,100])))
    rows=[]
    for j,i in enumerate(ids):
        rows.append(dict(i=int(i),t=round(float(t[i]),3),width=round(float(q[i,6]),2),
                    xyz=arr(x[j]),z=arr(z[j]),dist=arr(dist[j]),
                    new=arr(ends[-1][j]),contact=arr(new['contact'][j]),post=arr(new['post'][j]),
                    phase=int(new['stage'][j].argmax()),close_steps=[int(np.isin(v['jaw'][j],[1,2]).sum())for v in (old,new)]))
    return dict(steps=len(q),chunks=len(ids),old_error_rad=er,switches=[seq,targets(new)],
                nearest=rows[near],approach=dict(n=int(sel.sum()),mean_mm=arr(dist[sel].mean(0)),
                nearer=(dist[sel,1:]<dist[sel,:1]).sum(0).tolist(),down=(z[sel,1:]<z[sel,:1]).sum(0).tolist()),
                joint_error_deg=diag,rows=rows)
if __name__=='__main__':
    save('aligned_field.json',[field_case(0),field_case(1)])
