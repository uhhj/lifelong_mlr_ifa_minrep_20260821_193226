"""Same kinematics for approach and loaded motion. All thresholds below are for retrospective summaries."""
from common_steady import *
def get_train():
 root=s.parent/'offline_training'
 cache=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
 inc=root/'incremental_i2_original_20261217'
 meta=json.loads((cache/'metadata.json').read_bytes())['episodes']
 q=np.load(cache/'state.npy')
 u=np.load(cache/'command.npy')
 v=np.load(cache/'gripper_valid.npy').astype(bool)
 stamps=np.load(cache/'stamps_ns.npy')
 idx=np.load(inc/'windows.npz')['I2_train']
 spec=json.loads((inc/'index.json').read_bytes())['splits']['I2']['train']
 assert hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()==spec['windows_sha']
 X=fk(q[:,:6])[0]
 starts=[];ev=[];tr=[]
 for e in meta:
  if e['split']!='train':continue
  a,b=e['start'],e['stop']
  ids=np.flatnonzero(v[a:b])+a
  edges=ids[1:][np.diff(u[ids,6]>=50)]
  assert len(edges)>=5 and (u[edges[:5],6]>=50).tolist()==[False,True,False,True,False]
  starts.append(a);ev.append(edges[:5]);tr.append(e)
 assert len(tr)==spec['episodes']==50
 return q,X,np.array(starts),np.stack(ev),stamps

def pct(a):return rnd(np.percentile(a,[0,10,50,90,100],axis=0),3)
def mark(b,j):
 return dict(j=int(j),since_close=rnd(b.t[j],4),xyz=rnd(b.x[j]),jaw=rnd(b.q[j,6]),ma=int(b.amps[j]),phase=int(b.phase[j]))
def summarize():
 q,X,start,edges,tt=get_train()
 grid=X[edges[:,0]]
 ref=Trial(7)
 cg=load_at(ref)
 # Re-sample demonstration paths at the same depth during pull.
 dist=[170,150,130,110,100]
 training={}
 for y in dist:
    ids=[pathidx(a,z,y,X)for a,z in edges[:,:2]if X[a:z+1,1].min()<=y<=X[a:z+1,1].max()]
    training[str(y)]=dict(n=len(ids),position=pct(X[ids]))
 travel=X[edges[:,1]]-X[edges[:,0]]
 output=[]
 for i in range(8):
    b=Trial(i); c=b.c
    src=b.inputs()
    early=np.where((b.x[:c,1]>=65)&(b.x[:c,1]<=110))[0]
    phase=b.phase
    ch=[j for j,z in enumerate(b.a)if z['pika_write_sent']]
    k=load_at(b)
    fresh=np.array([np.all(np.diff([[z['cameras'][view]['sequence']for view in ('external','wrist')]for z in a['window']],axis=0)==1) and len(a['window'])==8 for a in src])
    lift=(b.pred-b.x)[:c,2]
    lastlow=np.minimum.accumulate(b.x[:c+1,2])
    rise=(b.x[:c+1,2]-lastlow)
    poses={}
    for y in (110,130,150,160,170,180,190):
        j=b.depth(y);l=ref.depth(y)
        if abs(b.x[j,1]-y)>3:continue
        poses[str(y)]=dict(j=j,delta=rnd(b.x[j]-ref.x[l]),angle=rnd(ang(b.r[j],ref.r[l])))
    ix=np.where((b.x[:c,1]>=130)&(b.x[:c,1]<=170))[0]
    refix=np.array([ref.depth(y)for y in b.x[ix,1]])
    signed=b.x[ix,0]-ref.x[refix,0]
    corrected=b.pred[ix,0]-ref.x[refix,0]
    mask=np.abs(signed)>5
    e=dict(n=b.n,stamp=TAGS[i],start_wall=wall(b.wall_ns),end_wall=wall(b.wall_ns+b.end['mono_ns']-b.start_ns),
        pose=poses,departure=mark(b,0),close=mark(b,c),close_sec=rnd((b.usb_ns-b.start_ns)*1.e-9,4),
        close_at_send=rnd(b.mx[c]),relative_m7_at_close=rnd(b.x[c]-ref.x[ref.c]),
        close_angle=rnd(ang(b.r[c],ref.r[ref.c])),closest=rnd(np.linalg.norm(grid-b.x[c],axis=-1).min()),
        pre_min=rnd(np.linalg.norm(grid[None]-b.x[:c+1,None],axis=-1).min()),
        early_j6_plus=int((b.u[early,5]>b.q[early,5]).sum()),early_n=len(early),
        early_j6_change=rnd(np.degrees(b.q[early[-1],5]-b.q[early[0],5])),
        lateral=dict(n=len(ix),mean_abs=rnd(abs(signed).mean()),err_over_5=int(mask.sum()),improve_over_5=int((mask&(abs(corrected)<abs(signed))).sum())),
        max_rise=rnd(rise.max()),predicted_lift5=int((lift>5).sum()),max_predicted_z=rnd(lift.max()),
        history_complete=int(fresh.sum()),ages_ms=pct(b.age),missing_states=sum(bool(a['plan'].get('missing_state_indices'))for a in src),
        writes=[[int(j),rnd(b.tm[j],4),int(b.u[j,6])]for j in ch if j<c+132],
        first_close_commands=int(sum(b.u[j,6]==5 for j in ch if b.tm[j]<=1.)),
        last=mark(b,-1),grip=None)
    if k is not None:
        stop=opened(b,k);j=min(stop,b.n-1)
        last=j
        def motion(l,h):
            dx=b.x[h]-b.x[l]
            v=b.r[h]-b.r[l]
            # Sensitivity to tool length. No physical contact point is inferred.
            diff=(b.pred-b.x)[l:h]
            shifted=(b.sent-b.mx)[l:h]
            q1=b.q[l,:6];q2=b.q[h,:6]
            return dict(n=h-l,delta=rnd(dx),turn=rnd(ang(b.r[l],b.r[h])),span_s=rnd(b.t[h]-b.t[l],4),
                dz_at_offsets=rnd([dx[2]+v[2,2]*dd for dd in (-40,0,40)]),
                pred_mean=rnd(diff.mean(0),3),dispatch_mean=rnd(shifted.mean(0),3),
                down2=int((diff[:,2]<-2).sum()),sent_lower=int((shifted[:,2]<0).sum()),
                next_step_change=rnd(np.abs(np.degrees(q2-q1))))
        at={};ad={}
        for y in dist:
            f=first_y(b,k,stop,y)
            if f==stop:continue
            at[y]=mark(b,f)
        if 170 in at and 100 in at:
            ad=motion(at[170]['j'],at[100]['j'])
        first_blank=next((h for h in range(k,j)if b.q[h,6]<6.0),None)
        first_load=int(np.flatnonzero((b.amps[k:j]<-800))[-1]+k)
        release=None
        if stop<b.n:
            info=next((h for h in range(stop,b.n)if b.q[h,6]>=50),None)
            release=dict(open=mark(b,stop),after=mark(b,min(stop+12,b.n-1)),
                at50=mark(b,info)if info is not None else None,delay_s=rnd(b.t[info]-b.tm[stop],3) if info is not None else None)
        e['grip']=dict(at=mark(b,k),relative_m7=rnd(b.x[k]-ref.x[cg]),angle_m7=rnd(ang(b.r[k],ref.r[cg])),
          stop=mark(b,j),release=release,held_motion=motion(k,j),at_depth=at,middle=ad,
          opening_detected=stop<b.n,final_load=mark(b,first_load),first_under6=mark(b,first_blank) if first_blank is not None else None,
          pickup_motion=rnd(b.x[k]-b.x[c]),high_load=int((b.amps[k:j]<-800).sum()),
          abs_current_median=rnd(np.median(abs(b.amps[k:j]))),stage7=int((phase[k:j]==7).sum()),
          earliestroute=[int(phase[c]),int(phase[k])])
    output.append(e)
 return dict(source_sha=SHA,input_sha=INPUT,train_close=pct(grid),train_pull_delta=pct(travel),
    train_at_depth=training,trial=output,fk=digest(s/'i1_eef_ik.py'))
if __name__=='__main__':show(summarize())
