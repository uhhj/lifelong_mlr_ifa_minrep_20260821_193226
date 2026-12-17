"""Decode the original open-loop logs with fixed per-model signals.
Args: original console directory, E15 jaw job. Run in the phase.py output directory."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
s,hd=map(Path,sys.argv[1:])
sys.path.insert(0,str(s))
from i2_m6_motion import split_goal
read=lambda p:json.loads(p.read_bytes())
check=read(Path('check.json'))
for p,k in [(Path('phases_private.npz'),'phase_hash'),(hd/'field_private.npz','widths')]:
    assert hashlib.sha256(p.read_bytes()).hexdigest()==check[k]
phase=np.load('phases_private.npz')
z=np.load(hd/'field_private.npz')
def decode(mode,w,a,stage,prev=55,prior_width=55.):
    out=[]
    assert len(w)==len(a)==len(stage)
    for x,p,k in zip(w,a,stage):
        take_base=mode=='base' or (mode=='combo' and prev==55)
        opened=x>=50 if take_base else p>=.5
        if mode=='edge' and prev==55:
            opened=not (prior_width>=50 and x<50)
        prior_width=x
        prev=split_goal(55 if opened else 5,prev,int(k),30)
        out.append(prev)
    goals=np.array(out)
    assert set(out)<={5,30,55}
    return goals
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
    goals=decode(mode,w,a,phase[str(i)])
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
        fixed=decode(mode,wf,af,phase[f'{i}_{j}'],prev,w[j-1])
        if mode=='edge':
            assert np.array_equal(fixed==55,np.where(np.r_[prev==55,fixed[:-1]==55],~((np.r_[w[j-1],wf[:-1]]>=50)&(wf<50)),af>=.5))
        if mode=='combo':
            assert np.array_equal(fixed==55,np.where(np.r_[prev==55,fixed[:-1]==55],wf>=50,af>=.5))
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
            next_frame_opens=reopen,initial_trace=[[int(l-c),round(float(w[l]),3),round(float(a[l]),4),int(goals[l])]for l in range(mark,mark+2)] if mark is not None else [],
            hold=len(hold),wrong_target=n((goals[ready:j]!=target)&~hold),early=n(hold),
            attempted=n(goals[c:ready]==target),held_target=n(goals[ready:j]==target),prior_close=first(goals[c:ready]==target),
            core=n(hold[:60] if tag=='handle'else hold),advance=sec(t,ready+first(hold),j)if hold.any()else None,
            rise=rise,prev=int(prev),fixed=f,real=r,fixed45=fs,until_next=reference,
            clean=bool(not hold.any() and f['signal']>0),stable=bool(not hold.any() and f['signal']>0 and not f['reclose']),
            sensitivity=[n(((fixed==55)&np.r_[prev!=55,fixed[:-1]!=55])[:idx])for idx in rises])
        if i==3 and mode in ('combo','edge'):
            st=first(fixed==55)
            rec['example']=[[sec(t,j+h,j),round(float(wf[h]),3),round(float(af[h]),4),int(fixed[h])]for h in range(st,min(st+5,limit))] if st!=None else []
        result[tag]=rec
    return result

for mode in ['base','full','combo','edge']:
    rows=[analyze(mode,i)for i in range(8)]
    if mode in ('base','full'):
        for i,(cur,old)in enumerate(zip(rows,read(hd/(mode+'.json')))):
            assert (cur['early'],cur['switch'],cur['first'])==(old['early'],old['switch'],old['first_close'])
            if i<2:assert cur['contact']==old['contact']
            if i<3:continue
            for k in ('handle','cube'):
                r=cur[k];prev=old[k]
                assert r['early']==prev['early'] and r['fixed45']['signal']==prev['before_new']
                assert r['fixed45']['longest']==prev['fixed_longest']
                assert r['fixed45']['delay']==prev['fixed_delay']
    Path(mode+'.json').write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(mode,sum(r['early']for r in rows),sum(r['switch']for r in rows))
