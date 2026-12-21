"""Read-only recomputation from saved targets; protocol artifacts remain independent."""
from field import *
def outcome(i,letter):
 name={'A':'A','B':'Full','C':'Visual'}[letter]+str(i)
 a=np.load(D/(name+'.npz'))
 r=c.read(D/(name+'.json'))
 b=trace(i)
 pred=a['p']
 assert c.hasharray(pred)==r['hash'] and len(pred)==len(b['raw'])
 z,f=dispatch(b,pred,True)
 assert f['ok'] and np.array_equal(z,a['sent'])
 diff=abs(pred[:,:6]-b['raw'][:,:6])
 if letter=='B':
    assert not r['jaw_diff'] and diff.max()<2e-6 and abs(z-b['sent']).max()<2e-6
 times=b['t']
 def measure(x):return fk(x[:,:6])[0]
 actual=measure(b['meas']);step=measure(z)-actual
 tail=times>times[-1]-5.
 changes=np.r_[0,1+np.flatnonzero(np.diff(pred[:,6]))]
 out=dict(n=int(len(times)),source=c.sha(c.priv(i)),hash=r['hash'],changes=[[int(j),round(float(times[j]),3),int(pred[j,6])]for j in changes],
       jaw_changes_vs_recorded=int(sum(pred[:,6]!=b['raw'][:,6])),max_delta_vs_recorded_rad=diff.max(),
       t_ms=np.percentile(a['ts'][4:],[50,95]),bounded=f['ok'])
 if i in (5,6):
    demos=c.data('demo_train')
    ref=np.median(demos['p'][demos['c']==0],0)
    delta=ref-actual
    def project(d,r):return np.sum(r*d,1)/np.linalg.norm(d,axis=1)
    distance=project(delta[:,:2],step[:,:2])[tail]
    out.update(n_tail=int(sum(tail)),tip_step_mm=np.median(step[tail],0),projection_xy_mm=np.median(distance),
        inward_fraction=float((distance>0).mean()),tail_xy_gap=np.median(delta[tail,:2],0),reference=ref)
 if i==4:
    grasp=times>=times[364]
    out.update(post_miss_z_mm=np.median(step[grasp,2]),open_post_miss=int(sum(pred[grasp,6]==55)),post_n=int(sum(grasp)))
 if i==3:
    out['goal_order']=pred[changes,6].astype(int)
    out['max_after_pick_vs_record_rad']=diff[459:].max()
 return out
def aggregate():
 x=c.read(D/'integrated.json')
 assert len(x)==21
 res={}
 for letter in 'ABC':
    v=[u for u in x if u['letter']==letter]
    assert sorted(u['source']for u in v)==list(range(1,8))
    hz=sum(u['count']for u in v)*1000/sum(u['count']*u['mean']for u in v)
    res[letter]=dict(count=sum(u['count']for u in v),hz=hz,by_episode=[u['Hz']for u in sorted(v,key=lambda u:u['source'])])
 return res
if __name__=='__main__':
    report={letter:[outcome(i,letter)for i in range(1,8)]for letter in 'ABC'}
    write('results',dict(groups=report,paired=aggregate()))
    print('PASS',[(k,sum(i['n']for i in v))for k,v in report.items()])
