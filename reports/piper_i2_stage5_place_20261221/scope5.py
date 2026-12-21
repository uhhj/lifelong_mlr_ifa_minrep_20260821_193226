"""Check geometry, truncated response histories, and the effect of an opening already in progress."""
from release5 import *
from challenge5 import curves,collect,integrate
from replay5 import displacement,band
from stream5 import prior_table
def episode_checks(sp,m):
    b=bank(sp);rows=[]
    ref=get('center')['fit'];mean=np.array(ref['bias'])
    for e,u,x,ix in variant(sp):
        v=blended(u,x,m)
        h,o,k,t,l,c,r,end=b['landmarks'][e]
        j=b['j'][ix];mask=b['valid'][ix]
        p=v['smoothed'];q=u['q'];g=x['goal'][0]
        a=next(i for i in range(x['pick']+1,len(j))if p[i,6]==55)
        d=pose(p[:,:6])-pose(q[:,:6])
        old=pose(u['p'][:,:6])-pose(q[:,:6])
        wait=mask&(j>=j[a])&(j<c)
        response=(wait&(d[:,2]>2.))
        sustained=int(sum(response[:-2]&response[1:-1]&response[2:]&(j[2:]==j[:-2]+2)))
        event=next((j[b0]-c for b0 in range(a,len(j)-2) if (d[b0:b0+3,2]>2.).all()and j[b0+2]==j[b0]+2 and mask[b0:b0+3].all()),None)
        b0=next((j[f]-c for f in range(a,len(j)-2)if (old[f:f+3,2]>2.).all() and j[f+2]==j[f]+2 and mask[f:f+3].all()),None)
        d1=b['reference'][e]-g
        d0=b['reference'][e]-mean
        rows.append(dict(group='short'if g[1]>mean[1]else 'long',e=e,actual_opening=b['ctx'][e,3],anchor_change=g[1]-mean[1],
            model_yerr=abs(d1[1]),constant_yerr=abs(d0[1]),xy=np.linalg.norm(d1[:2]),constant_xy=np.linalg.norm(d0[:2]),
            wait_n=int(sum(wait)),early3=sustained,first3=event,old_first3=b0,opened=bool(j[a]<c),kept=bool((p[wait,6]==55).all()),
            earlier=int(j[a]-l),prior=bool(q[a,6]<np.median(q[(j>=t-12)&(j<=t-4),6])+1.),
            grasp_delay=(u['t'][x['pick']]-u['t'][x['hand']])))
    return rows
def per(rows):
    return dict(n=len(rows),**{k:float(np.mean([e[k]for e in rows]))for k in ('model_yerr','constant_yerr','xy','constant_xy','grasp_delay')},
           early=sum(e['early3']for e in rows),active=sum(e['prior']for e in rows),kept=sum(e['kept']for e in rows),
           lift=sum(e['first3'] is not None and e['first3']>=0 for e in rows))
def aperture(m):
    a=get('center')
    rows={sp:episode_checks(sp,m)for sp in ('val','test')}
    x=rows['test']+rows['val']
    summary={sp:per(y)for sp,y in rows.items()}
    for key in ['short','long']:summary[key]=per([s for s in x if s['group']==key])
    return dict(rows=rows,summary=summary,loo=a['board'][0]['mae'],constant=next(z['mae']for z in a['board']if z['mode']=='global'),
       corr=a['arm_corr'])
def hypothetical(i,m):
    b=cached(i);x=field_data(b)
    a=get('transport')['cases'][i];f=a['at'];r=a['end']
    # Intervene on the preceding action only, continue using ALL real measurements.
    j=np.arange(f+1,len(b['q']));feat=feature(x)
    dt,c,p=autoreg(prior_table(m,feat),j,last=1)
    mat=get('history_val')['best']['spec']['coef']
    prev=np.r_[1,c[:-1]]
    direct=motion(m,x['q'][j],mat,x['goal'][j],x['base'][j],x['jaw'][j],prev,x['vis'][j],p)
    d=np.linalg.norm(direct[:,:3],axis=1)
    def interval(mask):
        z=j[mask][np.flatnonzero(c[mask]!=1)]
        return dict(n=sum(mask),hold=sum(c[mask]==1),pre_lift=sum(direct[mask,2]>2.),departure=sum(p[mask].argmax(1)==2),
           delta_med=np.median(d[mask]),delta_max=d[mask].max(),first_other=int(z[0])if len(z)else None)
    return dict(open_prefix=interval(j<r),remain=interval(j>=r),forced=f)
def proxy_metadata(m):
    c=curves();s=get('release_sim');p=s['scenarios']
    meta=[]
    for a in c:
        t,w=a['series'];limit=t[-1]-a['duration']
        meta.append(dict(name=a['name'],source=a['source'],time=a['duration'],end=t[-1],width=w[-1],gap=limit,
            fully_observed=bool(limit>=17/30.),ref=a['reference']))
    yes=[k['name']for k in meta if k['fully_observed']]
    totals={}
    for off,x in p.items():
        rec=x['donor']['rows'];bad=x['stuck']['rows']
        groups={}
        for i in [0,1,2,'all']:
            cases=[a for a in rec if i=='all'or a['e']==i]
            stall=[a for a in bad if i=='all'or a['e']==i]
            complete=[a for a in cases if a['preset']in yes]
            count=lambda cases:sum(bool(a['up']!=None and a['up']>=7. and a['up_budget'])for a in cases)
            groups[str(i)]=dict(n=len(cases),qualified=count(cases),complete=len(complete),complete_ok=count(complete),
               closed_before=sum(t['reclose']for t in cases),max_wait_dx=max(t['wait_xy']for t in cases),
               min_wait_dz=min(t['down']for t in cases),max_wait_dz=max(t['prelift']for t in cases),
               stuck=len(stall),stuck_dx=max(t['wait_xy']for t in stall),stuck_move=sum(t['reclose']for t in stall),
               stuck_dz=max(max(abs(t['prelift']),abs(t['down']))for t in stall),
               min_remaining=30.-max(t['up_s']for t in cases),xy=np.median([t['xy']for t in cases]),z=np.median([t['z']for t in cases]),
               command_s=np.percentile([t['total']for t in cases],[0,50,100]),xy_clear=np.median([t['xy_clear']for t in cases]),
               actual=s['scenarios'][off]['donor']['total']['fault'])
        totals[off]=groups
    return dict(coverage=meta,groups=totals)
def first():
    init();net=restore()
    g=aperture(net);k=[hypothetical(i,net)for i in range(2)];h=proxy_metadata(net)
    emit(g['summary']);emit(k);emit(h['groups']['lift']['all'])
    out('scope',dict(geometry=g,forced=k,proxy=h,unchanged=state()))
if __name__=='__main__':first()
