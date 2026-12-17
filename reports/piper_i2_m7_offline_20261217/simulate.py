"""Sensitivity only: update the arm kinematics, not pixels, contact, jaw or external physics."""
from paired7 import *
import runner
from bus import TargetGuardFault
@torch.inference_mode()
def simulate(net,k,name,gain):
    d=dict(np.load(D/f'field_{k}.npz'))
    u,w=post_info(d)
    t=d['t']
    if u==len(t):return dict(changed=False)
    q=d['q'].copy();p=d['sent'].copy();steps=d['starts'];angles=[]
    a=np.searchsorted(steps,u)
    begin=steps[a]
    variant=(name!='M6')
    if not variant:
        net.reset_history()
        pack=dict(np.load(D/f'frames{k}.npz'))
    flags=[];end=len(t);observed=[];ph=[]
    for h,(i,j)in enumerate(blocks(d)):
        if variant and i<begin:continue
        if not variant and pack['reset'][h]:net._discard_plan()
        ob=q[i].astype('f')
        rows=d['states'][h].copy()
        if i>begin:
            count=min(i-begin,8)
            rows[-count:,:6]=q[i-count+1:i+1,:6]
        if not variant:
            net.rows=rows.astype('f')
            chunk=net._rollout(pack['images'][h:h+1],ob,ob)
            weight=net.info['m5_weight']
            if i<begin:
                assert abs(chunk[d['offset'][i:j]]-d['raw'][i:j]).max()<1e-5
        else:
            m=memory(fk(q[u:i+1,:6])[0])[-1:]
            val,aux=expert(net,d['im'][h:h+1],repair(rows)[None],m,ob[None])
            ph.append([int(i),int(aux[0,:4].argmax())])
            weight=d['weight'][i]
        for l in range(i,j):
            off=d['offset'][l]
            if not variant:
                net.post.close_history.append(bool(net.original[off]))
                net.corrector.acknowledge(chunk[off,6])
                if i<begin:continue
                row=chunk[off].copy()
            else:
                row=d['raw'][l].copy()
                row[:6]+=w[i]*(val[0,off]-row[:6])
            row[6]=d['raw'][l,6]
            measured=q[l].copy()
            measured[6]=d['meas'][l,6]
            try:target=native(row,q[l],p[l-1],measured,d['dt'][l],weight)
            except TargetGuardFault:
                end=l;flags.append(int(l));break
            p[l,:6]=target
            angles.append(np.rad2deg(row[4]))
            if l+1<len(t):
                q[l+1,:6]=q[l,:6]+gain*(p[l,:6]-q[l,:6])
        if flags:break
    x=fk(q[u:end,:6])[0]
    rise=arc(x)
    result=dict(changed=True,n=len(x),guard=flags,travel=rise[0],before=rise[1],after=rise[2],raw5max=f(max(angles)),lift=f(x[:,2].max()),low_z=f(x[:,2].min()),peak_y=f(x[:,1].max()),
        max_step=f(np.max(abs(np.diff(p[u:end,:6],axis=0)))*180/np.pi),
        path=field(x[::30]))
    if ph:result['phases']=[a for j,a in enumerate(ph) if j==0 or ph[j-1][1]!=a[1]]
    return result
def main():
    results={}
    for name in ('meas','cmd','M6'):
        net=restored(name)if name!='M6' else runner.load_policy(runner.PROFILES[N])
        results[name]={}
        for gain in [.26,.4]:
            results[name][str(gain)]=li=[]
            for k in range(1,10):
                try:
                    r=simulate(net,k,name,gain)
                except ValueError as e:
                    print(k,'failure',repr(e),flush=True)
                    r={'failure':str(e)}
                li.append(r)
                print(name,gain,k,r.get('travel'),r.get('guard'),flush=True)
                put('sensitivity_v2.json',results)
        del net
if __name__=='__main__':main()
