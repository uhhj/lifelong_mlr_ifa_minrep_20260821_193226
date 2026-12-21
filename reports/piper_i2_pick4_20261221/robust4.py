"""Sensor perturbations of the new readout, not physical trials and not new demonstration labels."""
from stream4 import *
def probed(m,d,sl):
    r=infer(m,d);c=r['code'][sl]
    v=np.flatnonzero(c==1)
    return int(sl[v[0]])if len(v)else None
def wrong_patch(m,d,a):
    entries=[]
    for idx in phase_episodes(d['ep']):
        scope=idx[(a['offset'][idx]>=-12)&(a['offset'][idx]<=20)]
        x=d['x'][scope]
        base=run_logits(m,x,np.zeros(len(x)))[:,13]>0
        pi=np.flatnonzero(base)
        if not len(pi):continue
        pos=pi[0]
        det=x[pos].copy()
        ls=[]
        for u in (-42,-30,-18,0,18,30,42):
            for v in (-24,0,24):
                p=det.copy()
                for j in (17,23):p[j:j+2]+=[u,v]
                ls.append(p)
        z=run_logits(m,np.stack(ls),np.zeros(len(ls)))[:,13]
        lab=(z>0).reshape(7,3)
        entries.append([int(a['offset'][scope[pos]]),lab[:,1].astype(int).tolist(),int(lab[:,[0,2]].sum())])
    return dict(first_grips=len(entries),horizontal=np.sum([t[1]for t in entries],0).tolist(),vertical_and_diagonal=sum(t[2]for t in entries),trials=len(entries)*14)
def perturbations():
    seed(218,False);m=final_model()
    result={}
    for name in ('val','test'):
        d,a=bank(name);data=cues(d)
        result[name]=wrong_patch(m,data,a)
    records={i:d for i,d,b in samples()}
    i=5
    s=records[i];miss=records[2]
    copies={}
    for v in ['none','wrist_left','wrist_right','mismatch','missing']:
        x=s['x'].copy()
        k=np.arange(340,418)
        if v in ('wrist_left','wrist_right'):
            for j in [17,23]:x[k,j]+=(-40. if v=='wrist_left' else 40.)
        if v=='mismatch':x[k,17:35]=miss['x'][np.arange(430,508),17:35]
        if v=='missing':x[k,17:25]=[106.,117.,0.,0.,0.,0.,106.,117.];x[k,25:35]=0.
        copies[v]=probed(m,dict(s,x=x),k)
    result['m7_shift_first']=copies
    # Force the same grip decision, then alter only the measured load vector after settling.
    load_table=[]
    for origin,d,forced in [('record3',miss,455),('m7',s,365)]:
        for mm in [29.9,30.0,30.3,30.6,31.,31.5,32.,32.5,33.,34.,35.]:
            x=d['x'].copy()
            qs=np.arange(len(x))[:,None]-np.arange(7,-1,-1)
            u=x[:,35:43].copy()
            age=qs-forced
            # Two synthetic width trajectories after the same trigger. Target is not used as an inference rule.
            press=mm+(55.-mm)*np.clip(1.-age/13.,0.,1.)
            use=(age>0)&(age<100)
            u[use]=press[use]
            x[:,35:43]=u
            alt=dict(d,x=x)
            r=infer(m,alt,forced=forced)
            k=forced+np.arange(1,46)
            ropen=k[r['code'][k]==2]
            load_table.append(dict(origin=origin,synthetic=mm,opened=int(ropen[0]-forced)if len(ropen)else None,
              repeat=int(sum((r['code'][k[1:]]==1)&(r['code'][k[:-1]]==2)))))
    result['load_table']=load_table
    for name in ('val','test'):
        z,a=bank(name);z=cues(z);ii=(a['offset']>=10)&(a['offset']<45)&a['clean']
        feat=z['x'][ii];elapsed=a['elapsed'][ii];risks={}
        for k in [0,1,2,3,4,5,6,7,8]:
            p=feat.copy()
            if k:p[:,43-k:43]=30.
            risks[k]=int(np.sum(run_logits(m,p,elapsed)[:,14]>0))
        result[name]['history_probe']=dict(n=len(feat),reopen=risks)
    for i in [0,2,4,5]:
        d=records[i];base=d['x']
        start,stop,_=SPANS[i]
        k=np.arange(start,stop)
        g=base[0,12:14] if i!=5 else pose(array(rawdata(5)['meas'])[:,:6])[360,:2]
        e=base[k];rows={}
        for mode in ('fixed','neutral_top','neutral_wrist','neutral_latent','top_left','top_right'):
            x=e.copy()
            if mode=='neutral_top':
                x[:,12:14]=[232.,-32.];x[:,14:16]=x[:,12:14];x[:,16]=0.
            if mode=='neutral_wrist':
                x[:,17:25]=[106.,117.,0.,0.,0.,0.,106.,117.];x[:,25:35]=0.
            if mode=='neutral_latent':x[:,52:88]=0.
            if mode in ('top_left','top_right'):
                x[:,[13,15]]+=35 if mode=='top_left'else -35
            delta=run_logits(m,x,np.zeros(len(x)))[:,:6]
            u=pose(decode(d['q'][k],delta))
            gain=radius(e[:,:2]-g)-radius(u[:,:2]-g)
            rows[mode]=dict(n=len(k),toward=sum(gain>0),mean_dy=round(float((u[:,1]-e[:,1]).mean()),3),gain=round(float(gain.mean()),3))
        result['trial_'+str(i+1)]=rows
    log(result['m7_shift_first'],result['test'])
    log([(v['origin'],v['synthetic'],v['opened'],v['repeat'])for v in load_table])
    save('robustness',result)
if __name__=='__main__':perturbations()
