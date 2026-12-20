"""Counterfactual references for separating prior motion from model prediction.
Nothing here is an execution path. The zero-Z and current-pose references use
the audit annotations and are never used as the model output or for training.
"""
from origin import *
from references import objective_shift
from field import *
def turn(a,goal):return dict(a,p=torch.tensor(np.c_[goal,numpy(a['p'])[:,6]]))
def brief(a):
    s=indicators(a)
    return {k:s[k]for k in ['n','down','up','out','straight','push','side','absolute','mean','min','max']}
def run(name):
    begin(False)
    w,_=kernel(samples('train'))
    profiles=val('aligned_series_private')['profiles']
    combined=[];individual=[]
    for i,profile0 in enumerate(profiles):
        rec=Recorded(i)
        b=Trace(rec.sent,profile0['windows']['gripped'])
        q=b.q
        a=cached('aligned',i)
        ref=load(DEST/f'{name}_{i}_private.pt')
        neutral=turn(a,q)
        arr={}
        for label,d in [('neutral',neutral),('aligned',a),('candidate',ref)]:
            arr[label]={}
            for k in ['gripped','slip']:
                if k not in profile0['windows']:continue
                window=profile0['windows'][k]
                z=forecast(b,d,w,6,'paired',window)
                assert z['ok'].all()
                arr[label][k]=z['measured']
                arr[label][k+'_command']=z['command']
            if label=='neutral':continue
            # Retain the predicted rotation and horizontal components.
            p=numpy(d['p'])[:,:6]
            m=geom(q,p);m[:,2]=0.
            flat=objective_shift(q,p-q,m)
            z=forecast(b,turn(d,flat),w,6,'paired',b.segment)
            assert z['ok'].all()
            arr[label]['flat']=z['measured']
            # Same relative predictions, fixed past command, start with zero velocity.
            rest=cold(b,d,w,b.segment,6)
            assert rest['ok'].all()
            arr[label]['cold']=rest['measured']
        opening=profile0['windows'].get('opening20')
        detail={}
        if opening:
            ids=np.arange(opening[0]-8,opening[0])
            detail['camera_to_send']=brief(displacement(q,b.m)[ids])
            detail['camera_to_previous']=brief(displacement(q,np.roll(b.u,1,0))[ids])
            for label,d in [('neutral',neutral),('aligned',a),('candidate',ref),('send_reference',turn(a,b.m))]:
                cmd,prev=projected(rec,d)
                r=displacement(b.m,cmd[:,:6])[ids]
                raw=displacement(q,numpy(d['p'])[:,:6])[ids]
                shift=displacement(q,b.m)[ids]
                constrained=displacement(numpy(d['p'])[:,:6],cmd[:,:6])[ids]
                err=np.max(abs(r-(raw-shift+constrained)))
                assert err<1.e-7
                k=np.argmax(abs(r[:,0]))
                detail[label]=dict(peak=round(float(r[k,0]),5),at=int(ids[k]),mean_abs=float(abs(r[:,0]).mean()),
                    terms=rnd([raw[k,0],-shift[k,0],constrained[k,0]],5),error=err)
        # Deepest observed feedback sample-to-sample drop in the hold,
        # with same-time request changes and a fitted-response sensitivity.
        ix=b.windows(6,b.segment)
        j0,j1=b.segment
        diff=displacement(b.m[j0:j1-1],b.m[j0+1:j1])
        k=int(j0+1+diff[:,2].argmin())
        jr=j0+np.argmin(arr['candidate']['gripped'][:,2])
        check=dict(end_index=k,ms=float(b.t[k]-b.t[k-1])/1.e6,
                   recorded_step=rnd(displacement(b.m[k-1:k],b.m[k:k+1])[0],5),
                   logged_command_step=rnd(displacement(b.u[k-1:k],b.u[k:k+1])[0],5),
                   feedback_joint_change=np.round(np.degrees(b.m[k]-b.m[k-1]),5),
                   sent_joint_change=np.round(np.degrees(b.u[k]-b.u[k-1]),5),
                   camera_vs_send=rnd(displacement(q[k:k+1],b.m[k:k+1])[0],5),
                   worst_window=int(jr),window_end=int(jr+6))
        j=int(jr-j0)
        check['comparison']={}
        for label,d in [('aligned',a),('candidate',ref),('neutral',neutral)]:
            row={}
            for method in ['paired','anchored']:
                f=forecast(b,d,w,6,method,b.segment)
                assert f['ok'].all()
                row[method]=dict(end=rnd(f['measured'][j],5),command=rnd(f['command'][j],5))
            check['comparison'][label]=row
        combined.append(arr)
        individual.append(dict(trial=i+1,pre=detail,feedback=check,metrics={k:{s:brief(x)for s,x in d.items()}for k,d in arr.items()}))
    results={}
    for label,m in combined[0].items():
        results[label]={k:brief(np.vstack([t[label][k]for t in combined[:5]]))for k in m}
    assert verify()
    write(name+'_causes',dict(all=results,runs=individual,source=sha(Path(__file__)),station_ok=True,at=clock()))
    print('PASS REFERENCES',name,[(k,r['gripped']['down'])for k,r in results.items()],individual[3]['pre']['candidate'])
if __name__=='__main__':run(sys.argv[1])
