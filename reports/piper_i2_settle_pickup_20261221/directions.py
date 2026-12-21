from audit import *
"""Robustness checks for direction estimates and the way the grasp is approached."""
def counts(p,u,q):
    d=np.linalg.norm(p-q,axis=-1)-np.linalg.norm(u-q,axis=-1)
    return [int((d>0).sum()),round(d.mean(),4)]
def evidence():
    b=dataset();E=entries()
    ids,poses=phasesdemo(b,E)
    ref=refstats()
    goal=ref[:,15:17]
    before=poses[:,6,:2]-goal
    at=poses[:,4,:2]-goal
    gain=np.linalg.norm(before,axis=-1)-np.linalg.norm(at,axis=-1)
    # Use the 2D top-camera cue aligned separately to each observed episode.
    tr=dict(trials=len(E),improved=int((gain>0).sum()),mm=span(gain),x_change=span(at[:,0]-before[:,0]),
       peak_z=span(poses[:,6,2]),close_x_at_low=span(poses[:,4,0]),x_bins=span(at[:,0]))
    results=[]
    shifts=np.array([[x,y]for x in np.arange(-10,11,2)for y in np.arange(-10,11,2) if x*x+y*y<=100])
    for i in [0,2,4,5]:
        f=Trial(i).inputs()
        j,k,l,h=phases(f)
        uv,n,g=firstgoal(f)
        results.append(dict(i=i+1,before=h,low_index=l,init_gap_mm=round(np.linalg.norm(f.xyz[h,:2]-g),2),low_gap_mm=round(np.linalg.norm(f.xyz[l,:2]-g),2),
           x_change_mm=round(f.xyz[l,0]-f.xyz[h,0],3),max_x_after_descent=round(f.xyz[h:l+1,0].max(),3)))
        for name,idx in [('before_low',np.arange(h,l)),('low',np.arange(l,min(l+20,(f.c+1 if f.c else f.n))))]:
            now=f.xq[idx,:2]
            wanted=f.xp[idx,:2]
            actual=fk(f.out[idx,:6])[0][:,:2]
            scene=np.array([toptile(f,z)for z in idx])
            valid=np.isfinite(scene).all(1)
            delta=np.array([counts(now,wanted,g+d)[0]for d in shifts])
            results[-1][name]=dict(n=len(now),pred=counts(now,wanted,g),sent=counts(now,actual,g),top_visible=int(valid.sum()),
                dynamic=counts(now[valid],wanted[valid],model_pos(scene[valid])),
                varied=[int(delta.min()),int(delta.max())],down_count=int(np.sum(f.xp[idx,2]<f.xq[idx,2])))
    return dict(demo=tr,trials=results,n_offsets=len(shifts))
def votes():
    y=[]
    for i in [0,2,4]:
        f=Trial(i).inputs()
        m=closemargin(f)
        k=f.oa+1+int(m[f.oa+1:f.c+1 if f.c else f.n].argmax())
        tail=np.bincount(f.scores[k+1:].argmax(1),minlength=3)
        y.append(dict(trial=i+1,window=k,margin_previous_current_next=m[k-1:k+2].round(3),later_winners=tail))
    return y
if __name__=='__main__':output(dict(direction=evidence(),votes=votes()))
