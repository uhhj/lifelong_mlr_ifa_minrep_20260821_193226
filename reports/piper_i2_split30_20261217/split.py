"""Offline I2 jaw-only comparison. Run in a fresh directory with the frozen M6 path as argv[3]."""
import sys,json,hashlib,struct
from pathlib import Path
root=Path(sys.argv[3]).resolve()
sys.path.insert(0,str(root))
from timing import F,calc,get,rd,angle,ang,POSITION,OpenObserver,brief,np,schedule,radius,R90
from freeze6 import check

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def assign(goals,h):
    # Remap the close edge according to the existing M3 cube reach classes.
    # During the same close, preserve the selected physical target through transport.
    chosen=55
    out=[]; events=[]
    for i,g in enumerate(goals):
        if g==55:chosen=55
        elif chosen==55:
            phase=h[i]['plan']['cube_phase']
            stage=int(np.argmax(phase))
            chosen=30 if stage in (3,4) else 5
            events.append([i,stage,brief(sum(phase[3:5])),chosen])
        out.append(chosen)
    return np.array(out),events

def writes(a,goal):
    ob=OpenObserver()
    changes=[]
    for i,(row,w) in enumerate(zip(a,goal)):
        b=row['gripper_at_image']
        event=ob.update(row['send_started_ns']*1e-9,w,b['stamp_ns'],b['width_mm'],b['current_ma'],b['status'])
        if event:
            op,value,tail=struct.unpack('<Bf2s',POSITION[int(w)])
            assert op==23 and tail==b'\r\n' and value==ang[int(w)]
            changes.append([i,int(w),event[0]])
    return changes

def forecast(w,dur,opened,target,extra):
    rad=angle(w)
    delay=dur*max(0.,rad-ang[target])/(ang[55]-rad)
    return [brief(delay),brief(opened+delay),brief(opened+delay+extra),brief(23-opened-delay-extra)]

def build():
    orig=rd(root/'evidence.json')
    before=check()
    assert dict(station=digest(before['sources']),weights=digest(before['weights']))==orig['unchanged']
    data=rd(root/'load.json')
    handles=[r for r in data['data'] if r[1]=='I2' and 12<r[5]<15 and r[6]<-900 and r[10]>1 and r[3:5]==[5,55]]
    tails=[]
    for row in handles:
        file,=F[0].parent.glob('2026'+row[0]+'*I2*.jsonl')
        aa=[v for v in map(json.loads,file.open()) if v.get('mode')=='execute' and v.get('event')=='prediction']
        j=row[2]
        dt=next((v['send_started_ns']-aa[j]['send_started_ns'])*1e-9 for v in aa[j:] if 50<=v['q'][6]<60)
        tails.append([brief(dt),brief(row[14]),brief(dt-row[14])])
    extra=np.median(np.array(tails)[:,2])
    result=dict(r90=brief(R90),scenario='I2 M5 and frozen M6 timing / USB 0x17 / offline only',duration=23,
        ref=orig['unchanged'],angles={k:ang[k]for k in [5,30,55]},handle_to50=tails,extra=brief(extra),runs=[])
    for k,f in enumerate(F):
        t,q,p,x,c,g,a,h=calc(f)
        ref=orig['episodes'][k]
        assert ref['hash']==hashlib.sha256(f.read_bytes()).hexdigest()
        z=np.load(root/f'run{k+1}.npz')
        assert len(t)==ref['n'] and np.array_equal(p,z['p']) and np.array_equal(q,z['q'])
        assert np.array_equal(z['orig'],np.array([v['sent']for v in a]))
        assert np.array_equal(p[:,6],[v['pika_target_mm']for v in a])
        run=dict(sha=ref['hash'],n=len(t),replans=ref['queries'])
        for label,y in [('recorded',p[:,6]),('current',schedule(t,x,q,c,p,h))]:
            old=writes(a,y)
            new,events=assign(y,h)
            simulated=writes(a,new)
            assert [e[0]for e in old]==orig['timing']['runs'][k][label]['writes']
            assert [e[0]for e in old]==[e[0]for e in simulated]
            assert np.array_equal(y==55,new==55)
            if label=='recorded':
                assert [e[0]for e in old]==g.tolist()
                assert all(a[i]['pika_17_dispatch']['sent_mm']==goal for i,goal,_ in old)
            item=dict(events=events,writes=simulated,changed=int(sum(y!=new)))
            for i,stage,score,w in events:
                if w==5:continue
                j=i+int(np.flatnonzero(new[i:]==55)[0])
                assert 'times' not in item
                width=float(np.median(q[j-2:j+1,6]))
                d=t[j]-t[i]
                item.update(times=[i,j,brief(t[i]),brief(t[j]),brief(d)],width=brief(width),rad=brief(angle(width)),
                    original=forecast(width,d,t[j],5,extra),split=forecast(width,d,t[j],30,extra),
                    # Use the full recorded grip motion as a sensitivity variant.
                    full=brief(t[j]+np.sum(np.maximum(0.,angle(q[i:j,6])-ang[30])*np.diff(t[i:j+1]))/(ang[55]-angle(width))+extra),
                    slower=brief(t[j]+1.2*forecast(width,d,t[j],30,extra)[0]+max(r[2]for r in tails)),
                    at_width={n:forecast(n,d,t[j],30,extra)[2]for n in (34,36,38,40,42,44)})
                # Location uses the unchanged recorded path. It ceases to be
                # counterfactual feedback as soon as a jaw response differs.
                item['locations']=[]
                for stamp in [t[j],item['split'][1],item['split'][2],item['slower']]:
                    m=int(np.searchsorted(t,stamp))
                    item['locations'].append([brief(t[m]),np.round(x[m],2).tolist(),brief(radius(x[m]))])
                assert abs(item['original'][1]-orig['timing']['runs'][k][label]['onset'][1])<1e-4
            run[label]=item
        result['runs'].append(run)
    assert before==check()
    return result

if __name__=='__main__':
    data=build()
    Path('evidence.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    print('verified')
