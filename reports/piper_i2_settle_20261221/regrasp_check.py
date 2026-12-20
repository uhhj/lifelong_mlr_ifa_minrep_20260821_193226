"""Gripper-response sensitivity on unchanged wrist/top views and six measured joints.
This is a conditional replay, not a model of object contact or of re-grasp success.
"""
from ease_fit import calibrated
from revised_field import *
from motion_core import Experts
def curve():
    b=field(4);u=arr(b['recorded'])[:,6];s=arr(b['send_ns']);ts=arr(b['stamp']);gap=arr(b['q'])[:,6]
    j=first(u==55,140,260);assert j==210
    use=(ts>s[j])&(ts<s[j]+1550000000)
    zz=gap[use];progress=(zz-zz[0])/(55.-zz[0])
    order=np.r_[0.,(ts[use]-s[j])*1.e-9]
    step=np.r_[0.,progress]
    return order,step
@torch.inference_mode()
def trials(m,e,b,old,i):
    n=len(b['t']);ts=arr(b['send_ns']);hist=arr(b['h'])
    o=arr(b['x'][:,-56:]).reshape(-1,8,7)
    w=arr(b['q'][:,6]);ms=arr(b['meas'][:,6])
    edge=regions(i,b)['low'][0]
    dc=arr(old['model']['code'])
    j=first(dc==2,edge,n)
    t,y=curve();meta=[];seq=[];imposed=[]
    for rate in [.7,1.,1.3]:
        idx=np.arange(j,min(n,j+50));dt=(hist[idx]-ts[j])*1.e-9
        # Falling extension follows the original record. Only replay a measured
        # opening increment after a new open command, anchored to each lost gap.
        trend=np.interp(dt/rate,t,y)
        orig=o[idx,:,6].astype(float)*1e3
        scale=orig+(55.-orig)*trend
        active=dt>0
        h=o[idx].copy()
        h[:,:,6][active]=scale[active]*.001
        meta.append(dict(kind='open',scale=rate,at=j));seq.append(idx);imposed.append(h)
    # Alternative successful hold. Preserve the measured descent until reaching the contact value.
    for load in [9.32,11.7,13.8]:
        idx=np.arange(edge,min(n,edge+22));h=o[idx].copy()
        h[:,:,6]=np.maximum(h[:,:,6],load*.001)
        meta.append(dict(kind='hold',level=load,at=edge));seq.append(idx);imposed.append(h)
    ii=np.concatenate(seq);u=np.concatenate(imposed)
    inp=b.copy();inp['stage']=b['f']
    st,su,x,f=e.renew(inp,ii,u,to(b['visual'][ii]))
    split=np.repeat(np.arange(len(seq)),list(map(len,seq)))
    source=dict(x=x,f=f,t=b['t'][ii],ep=torch.from_numpy(split))
    gv=measure(arr(x),bands(arr(b['wrist'][ii])))
    j0=[a[0]for a in seq]
    init=tuple(old['model'][k][j0]for k in ['before','flags'])
    if init[1].shape[1]>2:
        # Continue with the actual local memory from the start of each probe.
        from slice_sequence import restored
        z=restored(m,source,gv,init)
    else:z=chrono(m,source,gv,init)
    cmd=joint(arr(z['active']),arr(z['prob']),arr(z['delta']),arr(x),st,su)
    mov=pos(cmd)-pos(u[:,-1,:6])
    for r,row in enumerate(meta):
        sub=split==r;code=arr(z['code'])[sub];wd=u[sub,-1,6]*1.e3
        delta=mov[sub];idx=seq[r]
        if row['kind']=='open':
            assert code[0]==2
            close=first(code!=2,1,len(code))
            l=len(code) if close is None else close
            row.update(n=len(code),first_new=close,mm=float(WIDTH[code[close]])if close else None,
                obs_at_retry=round(float(wd[close]),3)if close else None,
                dt_ms=round(float((ts[idx[close]]-ts[j])*1.e-6),3) if close else None,
                peak_before=round(float(wd[:l+1].max()),3),max_gap=round(float(wd.max()),3),
                cue=stats(delta[:l]),tail=stats(delta[max(l-5,0):l]))
        else:
            row.update(n=len(code),open=int((code==2).sum()),cube=int((code==1).sum()),
                positive=int(((code==0)&(delta[:,1]< -2.)).sum()),cue=stats(delta),peak_empty=float(z['weight'][sub].max()))
    return meta
def run(m=None,prefix='ease_'):
    seed(411);m=calibrated()if m is None else m;e=Experts()
    out=[]
    for i in range(4):
        rows=trials(m,e,field(i),decisions(i,prefix),i)
        out.append(rows);log(i,[(r['scale'],r['mm'],r['obs_at_retry'],r['dt_ms'])for r in rows[:3]],[(r['level'],r['open'],r['positive'])for r in rows[3:]])
    save(('' if prefix=='ease_'else prefix)+'response_stress.json',out);audit();log('PASS')
if __name__=='__main__':
    if 'held'in sys.argv:
        from held import Held
        seed();run(Held().eval(),'held_')
    elif 'separate'in sys.argv:
        from separate import Separate
        seed();run(Separate().eval(),'separate_')
    elif 'settle'in sys.argv:
        from settle import Settle
        seed();run(Settle().eval(),'settle_')
    elif 'split' in sys.argv:
        from split_context import SplitContext
        seed();run(SplitContext().eval(),'split_')
    elif 'seat'in sys.argv:
        from seating import Seating
        seed();run(Seating().eval(),'seat_')
    else:run()
