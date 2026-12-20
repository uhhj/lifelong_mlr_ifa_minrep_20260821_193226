"""Cross-check three coordinate origins and the wrist's rotation in the loaded phases."""
from memory_replay import *
from scipy.spatial.transform import Rotation
def check(which):
    profiles=read(D/(which+'_comparison_private.json'))['profiles']
    memory=read(D/(which+'_memory.json'))['result']
    def stats_motion(a):
        x,y,z=a.T
        return dict(mean=rnd(a.mean(0)),abs=rnd(abs(a).mean(0)),side=count(abs(x)>2),down=count(z<-2),up=count(z>2))
    result={}
    for tag,key in [('steady','baseline'),('candidate',which)]:
        near=[];grip=[];slip=[];gaps=[];middle=[];faults=[]
        for i,r in enumerate(profiles):
            b=Recorded(i);ar=cache(key,i)
            q=np.array([v['q']for v in b.sent])
            m=np.array([v['measured_at_send']for v in b.sent])
            p=numpy(ar['p'])
            obs,rot=fk(q[:,:6]);intent,aim=fk(p[:,:6])
            live=fk(m[:,:6])[0]
            projected_goal,prev=projected(b,ar)
            proj=fk(projected_goal[:,:6])[0]
            seq,err=carried(b,ar)
            assert err==memory[tag]['episodes'][i]['fail']
            if err:
                j=len(seq)
                rec=b.sent[j]
                assert j==err['index']
                try:
                    dt=(rec['mono_ns']-b.sent[j-1]['mono_ns'])/1.e9
                    bounded_i1_target(p[j].tolist(),m[j].tolist(),seq[-1].tolist(),dt,b3_tracking=True,arm_only=True)
                except TargetGuardFault as exc:
                    faults.append(dict(trial=i+1,index=j,seconds=rnd((rec['mono_ns']-b.sent[0]['mono_ns'])/1.e9),
                       gaps=[dict(axis=v['axis'],gap_deg=rnd(v['gap']),tracking_deg=rnd(v['tracking_limit']))for v in exc.violations]))
                else:raise AssertionError('guard discrepancy')
            if i==5:continue
            a,h=r['windows']['gripped']
            k=np.arange(a,h)
            z=np.arange(*r['windows']['closing'])
            # Actual tip is unknown. A sphere of radius 40 mm bounds the
            # kinematic influence of orientation at any point in that sphere.
            angle=Rotation.from_matrix(aim@rot.transpose(0,2,1)).as_rotvec()
            rad=np.linalg.norm(angle,axis=1)
            maxdev=80*np.sin(.5*rad)
            def pack(g):
                return np.c_[intent[g]-obs[g],np.degrees(angle[g]),np.degrees(rad[g]),maxdev[g],
                   live[g]-obs[g],proj[g]-intent[g],proj[g]-live[g],proj[g]-obs[g]]
            grip.append(pack(k));near.append(pack(z))
            if i==3:slip.append(pack(np.arange(*r['windows']['slip'])))
            if i<2:middle.append(pack(np.arange(*r['windows']['middle'])))
            stamp=np.array([v['stamp']for v in b.sent])
            delta=np.array([v['mono_ns']for v in b.sent])-stamp
            gaps.append(delta[k]/1.e6)
        def pack_stats(a):
            v=np.vstack(a)
            raw=v[:,:3];arm=v[:,3:6];m=v[:,6];u=v[:,7]
            assert np.allclose(v[:,14:17],raw+v[:,11:14]-v[:,8:11])
            return dict(n=len(v),angle=rnd(m.mean()),p90=rnd(np.percentile(m,90)),peak=rnd(m.max()),
                world_angle_abs=rnd(abs(arm).mean(0)),sphere40=rnd(u.mean()),
                worst_down40=count(raw[:,2]-u<-2),worst_side40=count(abs(raw[:,0])+u>2),
                actual_lag=stats_motion(v[:,8:11]),mapping=stats_motion(v[:,11:14]),
                matched=stats_motion(v[:,14:17]),against_image=stats_motion(v[:,17:20]),
                percentiles=rnd(np.percentile(raw,[5,50,95],axis=0)),
                diagnostic={str(t):[count(raw[:,2]<-t),count(abs(raw[:,0])>t),count(raw[:,1]<-t)]for t in (1,2,3,4)})
        result[tag]=dict(hold=pack_stats(grip),middle=pack_stats(middle),settling=pack_stats(near),empty=pack_stats(slip),
                image_to_call_ms=rnd(np.percentile(np.concatenate(gaps),[10,50,90])),overlap_failure=faults)
    assert unchanged()
    save(which+'_orientation.json',result)
    print('PASS',which,result['candidate']['overlap_failure'])
if __name__=='__main__':
    init(False)
    for w in sys.argv[1:]:check(w)
