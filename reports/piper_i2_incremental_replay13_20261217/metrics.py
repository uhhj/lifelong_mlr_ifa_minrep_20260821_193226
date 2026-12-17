"""Summary measurements for replay.py using fixed recorded indices and measured states."""
import json,sys
from pathlib import Path
import numpy as np
z=np.load('local_results.npz')
episodes=[(z[f'x{i}'],z[f'q{i}'],z[f'cmd{i}'],z[f't{i}'])for i in range(4)]
first=[int(np.flatnonzero(g==5)[0])for _,_,g,_ in episodes]
assert first==[104,129,126,126]
def runlen(mask):
    return int(np.diff(np.flatnonzero(np.r_[True,~mask,True])).max()-1)
def ns(x):return int(np.sum(x))
def r(x):return float(np.round(x,3))
def data(e,i):
    k=f'e{e}_{i}'
    return z[k],z[k+'w'],z[k+'g']
def pull(v,g):
    side=np.linalg.norm(v[:,[0,2]],axis=1)
    out=-v[:,1]
    good=(out>side)&(g==5)
    return dict(n=len(v),out=ns(out>0),hold=ns(g==5),held_out=ns((out>0)&(g==5)),
        axial=ns(good),longest=runlen(good),mean_out=r(out.mean()),
        mean_side=r(side.mean()),mean_xz=np.mean(abs(v[:,[0,2]]),axis=0).round(2).tolist())
def edge(g,t,k,a,b,goal):
    ix=np.flatnonzero((g[a:b]==goal)&(g[a-1:b-1]!=goal))+a
    return [int(j-k)for j in ix]
def direction(x,v,a,b):
    ref=x[a+6:b+6]-x[a:b]
    dot=(v[a:b]*ref).sum(1)
    cos=dot/np.maximum(1.e-9,np.linalg.norm(v[a:b],axis=1)*np.linalg.norm(ref,axis=1))
    return [ns(dot>0),b-a,r(cos.mean())]
def summary(e):
    cases=[];p=[]
    for i,(x,q,cmd,t) in enumerate(episodes):
        v,w,g=data(e,i)
        k=first[i]
        approach=v[60:k]
        a=dict(approach=ns(approach[:,1]>0),n=len(approach),
            early=ns(g[:k]!=55),first_close=next((int(j)for j in np.flatnonzero(g!=55)),None),
            approach_open=ns((approach[:,1]>0)&(g[60:k]==55)),first5=edge(g,t,k,1,min(k+18,len(v)),5))
        if i!=2:
            select=slice(k+18,k+48)
            a['pull']=pull(v[select],g[select])
            if i<2:p.append((v[select],g[select]))
        if i==3:
            m=dict(approach=direction(x,v,0,k),pull=pull(v[144:204],g[144:204]),
                first5=edge(g,t,k,1,150,5),open_handle=edge(g,t,210,175,251,55),
                grip_cube=edge(g,t,360,260,390,30),release=edge(g,t,474,420,511,55),
                close_push=edge(g,t,527,500,565,5),
                handle_closed=ns(g[126:210]==5),cube_hold=ns(g[375:474]==30),
                cube_approach=direction(x,v,255,360),carry=direction(x,v,375,474),
                open=ns(g[490:525]==55),return_dir=direction(x,v,490,560),
                push=ns(v[555:615,1]>0),push_closed=ns((v[555:615,1]>0)&(g[555:615]==5)),
                push_axial=ns((v[555:615,1]>np.linalg.norm(v[555:615][:,[0,2]],axis=1))&(g[555:615]==5)),
                push_direction=direction(x,v,555,615),
                push_mm=r(v[555:615,1].mean()),push_hold=ns(g[555:615]==5),
                changes=[[int(j),int(g[j])] for j in np.flatnonzero(np.diff(g))+1])
        cases.append(a)
    total=pull(np.vstack([a for a,b in p]),np.concatenate([b for a,b in p]))
    total['longest']=max(k['pull']['longest']for k in cases[:2])
    return dict(cases=cases,approach=sum(a['approach']for a in cases),
        approach_open=sum(a['approach_open']for a in cases),
        field=total,
        reference=m)
stats={e:summary(e)for e in [1,2,3,5,7,10,15,20,30,40,50,70,100]if f'e{e}_3' in z}
print(json.dumps(stats,allow_nan=False))
