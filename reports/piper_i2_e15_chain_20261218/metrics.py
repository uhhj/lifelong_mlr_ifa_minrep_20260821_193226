"""Args: console source, binary head directory, previous combo experiment.
Run inside the private chain experiment directory."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
s,hd,co=map(Path,sys.argv[1:])
sys.path.insert(0,str(s))
from i2_m6_motion import split_goal
read=lambda p:json.loads(p.read_bytes())
check=read(co/'check.json')
for p,k in [(co/'phases_private.npz','phase_hash'),(hd/'field_private.npz','widths')]:
    assert hashlib.sha256(p.read_bytes()).hexdigest()==check[k]
phase=np.load(co/'phases_private.npz')
z=np.load(hd/'field_private.npz')
prob=np.load('field_private.npz')
def decode(mode,w,a,p,stage,prev=55):
    out=[]
    assert len(w)==len(a)==len(p)==len(stage)
    assert np.allclose(p.sum(-1),1)
    assert p.shape==((len(w),3,3) if mode in ('new','chain') else (len(w),3))
    for x,b,h,k in zip(w,a,p.argmax(-1),stage):
        if mode in ('new','chain'):h=h[{5:0,30:1,55:2}[prev]]
        if mode in ('three','new','chain'):
            if h==0:prev=split_goal(5,prev,int(k),30)
            elif h==2:prev=55
        else:
            use_base=mode=='base' or (mode=='combo' and prev==55)
            opened=x>=50 if use_base else b>=.5
            prev=split_goal(55 if opened else 5,prev,int(k),30)
        out.append(prev)
    assert set(out)<={5,30,55}
    return np.array(out)
def n(v):return int(np.count_nonzero(v))
def sec(t,j,k):return round(float(t[j]-t[k]),3)
def first(x):return int(x.argmax())if x.any()else None
def spans(op):return [[int(i),int(j-1)] for i,j in np.flatnonzero(np.diff(np.r_[False,op,False])).reshape(-1,2)]
def inspect(goals,prev,t,j,rise):
    op=goals==55
    start=op&~np.r_[prev==55,op[:-1]]
    close=~op&np.r_[prev==55,op[:-1]]
    once=first(op)
    after=first(close & (np.arange(len(op))>once))if once is not None else None
    return dict(n=len(op),opens=n(op),five=n(goals==5),thirty=n(goals==30),
        five_after=n((goals==5)&(np.cumsum(op)>0)),thirty_after=n((goals==30)&(np.cumsum(op)>0)),signal=n(start[:rise]),before=n(op[:rise]),
        first=once,delay=sec(t,j+once,j)if once!=None else None,
        immediate=bool(once!=None and after==once+1),
        reclose=after is not None,after=sec(t,j+after,j+once)if after!=None else None,
        longest=max([v-u+1 for u,v in spans(op)]+[0]),switches=n(start)+n(close),
        early_spans=spans(op[:rise]),before_next=n(close[:rise]))
def analyze(mode,i):
    w=z[f'base{i}'];a=z[f'full{i}'];t=z[f't{i}'];q=z[f'q{i}'];cmd=z[f'g{i}']
    for key in ('t','q','g','base'):assert np.array_equal(z[f'{key}{i}'],prob[f'{key}{i}'])
    key=mode if mode in ('new','chain') else 'three'
    p=prob[f'{key}{i}']
    goals=decode(mode,w,a,p,phase[str(i)])
    op=goals==55
    if mode=='combo':
        assert np.array_equal(op,np.where(np.r_[True,op[:-1]],w>=50,a>=.5))
    k=int(np.flatnonzero(cmd==5)[0])
    start=first(~op)
    result=dict(total=len(t),pre=k,early=n(~op[:k]),switch=n(np.diff(op[:k])),
        first=sec(t,start,k)if start!=None else None,first_index=start)
    if i<3:
        if i<2:result['contact']=n(op[k+18:k+48])
        return result
    u,v,x,y,b=map(int,(np.flatnonzero(np.diff(cmd))+1)[:5])
    for tag,c,ready,j,next_close,target in [('handle',u,u+18,v,x,5),('cube',x,x+15,y,b,30)]:
        prev=goals[j-1]
        wf=z[f'base_fixed{i}_{j}'];af=z[f'full_fixed{i}'][j:j+45]
        pf=prob[f'{key}_fixed{i}'][j:j+45]
        fixed=decode(mode,wf,af,pf,phase[f'{i}_{j}'],prev)
        hold=op[ready:j];limit=min(45,next_close-j)
        rises=[]
        for threshold in (.25,.5,1.,2.):
            at=first(q[j:j+limit]-q[j]>=threshold)
            rises.append(at if at!=None else limit)
        rise=rises[2]
        f=inspect(fixed[:limit],prev,t,j,rise)
        r=inspect(goals[j:j+limit],prev,t,j,rise)
        fs=inspect(fixed,prev,t,j,rise)
        reference=inspect(goals[j:next_close],prev,t,j,rise)
        left=np.flatnonzero(goals[max(c-15,0):ready]==target)
        mark=(max(c-15,0)+int(left[0])) if len(left) else None
        reopen=bool(mark is not None and mark+1<len(goals) and op[mark+1])
        rec=dict(first_target_offset=mark-c if mark is not None else None,
            next_frame_opens=reopen,
            missed=not np.any(goals[c:ready]==target),
            lost=n(hold&(goals[ready-1:j-1]==target)),
            on_target=n(goals[c:ready]==target),
            early_grip=n(~op[max(0,c-15):c]),
            hold=len(hold),wrong_target=n((goals[ready:j]!=target)&~hold),early=n(hold),
            attempted=n(goals[c:ready]==target),held_target=n(goals[ready:j]==target),prior_close=first(goals[c:ready]==target),
            core=n(hold[:60] if tag=='handle'else hold),advance=sec(t,ready+first(hold),j)if hold.any()else None,
            rise=rise,prev=int(prev),fixed=f,real=r,fixed45=fs,until_next=reference,
            clean=bool(not hold.any() and f['signal']>0),stable=bool(not hold.any() and f['signal']>0 and not f['reclose']),
            sensitivity=[n(((fixed==55)&np.r_[prev!=55,fixed[:-1]!=55])[:idx])for idx in rises])
        rec['valid_stable']=bool(rec['held_target']==len(hold) and not rec['missed'] and rec['stable'])
        if mode=='three':
            rec['classes']=[np.bincount(x.argmax(1),minlength=3).tolist()for x in
                (p[c:ready],p[ready:j],p[j:j+limit],pf[:rise],pf[:limit])]
        result[tag]=rec
    return result

report={}
prior=read(Path('../i2_e15_ternary_20261218/comparison.json'))
for mode in ['base','three','new','chain']:
    rows=[analyze(mode,i)for i in range(8)]
    if mode not in ('three','new','chain'):
        for cur,old in zip(rows,read(co/(mode+'.json'))):
            for key in cur:
                if key not in ['handle','cube']:assert cur[key]==old[key]
                else:
                    for k in set(cur[key]) & set(old[key]):assert cur[key][k]==old[key][k]
    for r in rows:
        for key in ['handle','cube']:
            if key not in r:continue
            part=r[key]
            for k in ['fixed45','sensitivity','prior_close','core','on_target']:part.pop(k)
            for k in ['fixed','real','until_next']:
                part[k]={v:part[k][v] for v in ('n','opens','signal','delay','reclose','immediate','longest','switches')}
    if mode not in ('new','chain'):assert rows==prior[mode]
    # Use the same reference markers to expose early closure, rapid
    # reversals, and late releases even if the first grasp was missed.
    for i,r in enumerate(rows):
        g=z[f'g{i}'];w=z[f'base{i}'];a=z[f'full{i}']
        key=mode if mode in ('new','chain') else 'three'
        p=prob[f'{key}{i}']
        st=phase[str(i)]
        goals=decode(mode,w,a,p,st)
        r['changes']=[[int(n),int(goals[n])] for n in np.flatnonzero(np.diff(np.r_[55,goals]))]
        if i<3:continue
        u,v,x,y,b=map(int,(np.flatnonzero(np.diff(g))+1)[:5])
        for tag,c,ready,j,end,target in [('handle',u,u+18,v,x,5),('cube',x,x+15,y,b,30)]:
            row=r[tag]
            bad=np.flatnonzero(goals[ready:j]!=target)
            row['first_bad_offset']=int(bad[0]+ready-j) if len(bad)else None
            row['last_30_early']=n(goals[c-30:c]!=55)
            row['grip_switches']=n(np.diff(goals[c:ready]))
            row['grip_reversals']=n((goals[c:ready-1]==target)&(goals[c+1:ready]==55))
            row['opened_from_target']=bool(row['prev']==target and row['real']['opens'])
            row['qualified']=bool(not row['missed'] and row['held_target']==row['hold'] and row['fixed']['signal'])
            # Stress test a missed close at +6 with recorded sensor inputs,
            # and a missed open at +6 with frozen width. Never reset main run.
            if mode in ('new','three','chain'):
                lo=c+6;sl=slice(lo,ready)
                fork=decode(mode,w[sl],a[sl],p[sl],st[sl],55)
                row['retry_close']=first(fork==target)
                pf=prob[f'{key}_fixed{i}'][j:j+45]
                sf=phase[f'{i}_{j}']
                wf=z[f'base_fixed{i}_{j}'];af=z[f'full_fixed{i}'][j:j+45]
                retry=decode(mode,wf[6:18],af[6:18],pf[6:18],sf[6:18],target)
                row['retry_open']=first(retry==55)
    if mode!='chain':
        assert rows==read(Path('../i2_e15_recovery_20261218/comparison.json'))[mode]
    report[mode]=rows
    print(mode,sum(r['early']for r in rows),sum(r['switch']for r in rows))
Path('comparison.json').write_text(json.dumps(report,allow_nan=False)+'\n')
