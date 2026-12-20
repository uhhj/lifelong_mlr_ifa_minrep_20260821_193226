"""One-step audit with the already present pure mapping. No controller or interface is instantiated."""
from field import *
from archive import logs,timecodes,Log
from bus import bounded_target

def one(n,a,request):
    f=logs()[n]
    initial=next(json.loads(l)['initial']for l in f.open('rb') if b'"event": "start"' in l)
    records=[json.loads(x)for x in f.open('rb') if b'"sent":'in x]
    prev=[initial]+[r['sent']for r in records[:-1]]
    dt=np.diff(numpy(a['t']),prepend=0.)
    pulses=[];none=[];observed=[]
    q=numpy(a['q'][:,:6])
    for i,v in enumerate(records):
        current=v['measured_at_send']
        goal=[*request[i],float(a['p'][i,6])]
        out=bounded_target(goal,current,prev[i],float(dt[i]),arm_only=True,gripper_max_width_mm=100.,b3_tracking=True)
        reset=bounded_target(goal,current,current,float(dt[i]),arm_only=True,gripper_max_width_mm=100.,b3_tracking=True)
        pulses.append(out)
        none.append(reset)
        observed.append(current[:6])
    z=np.array(pulses)
    movement=fk(z)[0]
    at=fk(q)[0]
    seen=fk(np.array(observed))[0]
    last=fk(np.array(prev)[:,:6])[0]
    neutral=fk(np.array(none))[0]-seen
    def simple(a):
        return dict(n=len(a),avg=rnd(a.mean(0)),xneg=int((a[:,0]<0).sum()),
            down=int((a[:,2]<0).sum()),forward=int((a[:,1]>0).sum()),
            lift5=int((a[:,2]>5).sum()),xyz=int(((a[:,0]<0)&(a[:,1]>0)&(a[:,2]<0)).sum()))
    def metric(ix):
        return dict(command_step=simple((movement-last)[ix]),from_image=simple((movement-at)[ix]),
                    from_measured=simple((movement-seen)[ix]),neutral=simple(neutral[ix]))
    c=int(torch.where(a['sent'][:,6]==5)[0][0])
    i,j=[(92,103),(87,99),(86,97)][n]
    early=np.where((at[:i,1]>=65)&(at[:i,1]<=110))[0]
    mid=np.where(at[:i,1]>=130)[0]
    obs=dict(parity=rnd(abs(z-numpy(a['sent'][:,:6])).max(),9),
        early_j6_step_positive=int(((z-np.array(prev)[:,:6])[early,5]>0).sum()),
        early_j6_goal_positive=int(((z-q)[early,5]>0).sum()),
        early=metric(early),drift=metric(mid),turn=metric(np.arange(i,j)),
        pre=metric(np.arange(c)))
    return obs,z
if __name__=='__main__':
    setup();inc.seed(42)
    recs=field_data()
    name=read(OUT/'selection2.json')['selected']
    head=decoder().policy_head
    head.load_state_dict(load(OUT/(name+'_best.pt'))['model'])
    data=[]
    for n,d in enumerate(recs):
        old,p=one(n,d,numpy(d['p'][:,:6]))
        fresh,q=one(n,d,forecast(head,d))
        if n<2:assert old['parity']==0.,old['parity']
        diff=fk(q)[0]-fk(p)[0]
        i,j=[(92,103),(87,99),(86,97)][n]
        reduced=dict(n=j-i,xneg=int((diff[i:j,0]<0).sum()),zneg=int((diff[i:j,2]<0).sum()),avg=rnd(diff[i:j].mean(0)))
        data.append(dict(old=old,new=fresh,relative=reduced))
    save('dispatch.json',dict(code=sha(STATION/'bus.py'),cases=data,unchanged=unchanged()))
    print('paired audit complete')
