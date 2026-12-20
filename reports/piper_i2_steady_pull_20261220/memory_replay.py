"""Replay the original command map with carried command history, observations fixed."""
from audit_pull import *
from bus import TargetGuardFault
from reduce_pull import metrics
def carried(rec,ar):
    last=rec.initial['initial']
    u=None
    last_ns=rec.initial['mono_ns']
    sent=[]
    for j,row in enumerate(rec.sent):
        goal=numpy(ar['p'][j]).tolist()
        m=row['measured_at_send'];dt=(row['mono_ns']-last_ns)/1.e9
        w=float(ar['m5'][j])
        try:part=bounded_i1_target(goal,m,last,dt,b3_tracking=True,arm_only=True)
        except (TargetGuardFault,ValueError) as e:
            return np.array(sent),dict(index=j,reason=type(e).__name__)
        arm=coordinated(last,blend_target(goal,last,part,w),row['q'],goal,w)
        u=split_goal(binary(P,goal[6],m[6]),u,int(ar['phase'][j]),P['field_m6']['cube_mm'])
        last=arm+[u];sent.append(last);last_ns=row['mono_ns']
    return np.array(sent),None
def delta(q,p,length):
    a,r=fk(q[:,:6]);b,s=fk(p[:,:6])
    return (b-a)+(s[:,:,2]-r[:,:,2])*length
def combine(parts):
    # No run length can cross a trial boundary.
    ans=metrics(np.vstack(parts))
    units=[metrics(p)for p in parts]
    for key in ('chain_down','chain_ok'):ans[key]=max(a[key]for a in units)
    return ans
BOOK={'hold':[(i,'gripped')for i in range(5)],
      'closing':[(i,'closing')for i in range(5)],'middle':[(0,'middle'),(1,'middle')],
      'sides':[(2,'gripped'),(4,'gripped')],'opening':[(0,'opening50')],
      'empty':[(3,'slip')],'late_open':[(3,'opening50')],'reference':[(5,'gripped')]}
def compare(which):
    info=read(D/(which+'_comparison_private.json'))
    profiles=info['profiles'];rep=read(D/(which+'_reproduction.json'))['replay']
    out={};crv=[]
    for name,k in [('steady','baseline'),('candidate',which)]:
        trials=[];series=[];maps=[]
        for i,r in enumerate(profiles):
            assert sha(D/('private_'+k+'_%d.pt'%i))==rep[k][i]['hash']
            rec=Recorded(i);ar=cache(k,i)
            q=np.array([a['q']for a in rec.sent])
            p=numpy(ar['p'])
            m=np.array([a['measured_at_send']for a in rec.sent])
            base=np.array([a['sent']for a in rec.sent])
            direct,s=projected(rec,ar)
            seq,error=carried(rec,ar)
            size=len(seq)
            if i<5 and k=='baseline':
                assert error is None and abs(seq-base).max()<1.e-10
            assert np.array_equal(seq[:,6],direct[:size,6])
            bundle={'raw':(q,p),'matched':(m,direct),'carried':(m[:size],seq)}
            a={key:{str(tip):delta(x,y,tip) for tip in (-40,0,40)}for key,(x,y) in bundle.items()}
            maps.append(a)
            # Cross-check against the separately evaluated fixed-history replay.
            for key,desc in [('raw','raw'),('matched','dispatch')]:
                for section,(l,h) in r['windows'].items():
                    assert stats(a[key]['0'][l:h])==r['both'][name]['sections'][section][desc]
            cal={}
            for section,(l,h)in r['windows'].items():
                if h<=size:cal[section]=metrics(a['carried']['0'][l:h])
            trials.append(dict(n=size,fail=error,individual=cal))
            series.append(rnd(a['carried']['0'],5))
        domain={}
        for key,indices in BOOK.items():
            domain[key]={}
            for mode in ['raw','matched','carried']:
                profiles3={}
                for tip in ['-40','0','40']:
                    blocks=[]
                    for j,lab in indices:
                        l,h=profiles[j]['windows'][lab]
                        v=maps[j][mode][tip]
                        if h>len(v):break
                        blocks.append(v[l:h])
                    if len(blocks)==len(indices):profiles3[tip]=combine(blocks)
                domain[key][mode]=profiles3
        out[name]=dict(episodes=trials,groups=domain)
        crv.append(series)
        print(which,name,[(a['n'],a['fail'])for a in trials],flush=True)
    assert unchanged()
    save(which+'_carried_private.json',crv)
    save(which+'_memory.json',dict(result=out,station_ok=True,model=info['weight'],at=clock()))
def run():
    init(False)
    for w in sys.argv[1:]:compare(w)
    print('PASS',flush=True)
if __name__=='__main__':run()
