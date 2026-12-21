"""Alternating same-load benchmark on consecutive, unique archived camera pairs, including state query transport."""
from combined import *
from overlap import make,Prefix
from wire import *
def real(i):
    # Each frame and its feedback must have appeared together in an archived eight-frame window.
    # Use overlapping real rows; never interpolate camera images.
    frames={}
    for j,r,pl,(pix,q,st,seq),*etc in rows(i):
        for p,t,k,z,meta in zip(pix,st,seq,q['state_rows'],pl['state_feedback_ns']):
            frames.setdefault(t,(p.copy(),k,z,meta))
        if len(frames)>132:break
    order=sorted(frames)
    out=[]
    for j in range(7,len(order)):
        h=order[j-7:j+1]
        samples=[frames[t]for t in h]
        p,k,z,f=map(list,zip(*samples))
        if not np.all(np.diff(k,axis=0)==1) or max(np.diff(h))>50000000:continue
        q=dict(q=z[-1],state_rows=z,feedback_ns=f[-1],state_feedback_ns=f,mode_at_query='execute',execution=1)
        out.append((np.stack(p),q,h,k))
    return out
def measure(model,source):
    model.reset_history()
    dt=[];points=[]
    a,b=socket.socketpair(type=socket.SOCK_SEQPACKET)
    with a,b:
        for pixels,q,h,k in source:
            start=time.perf_counter()
            a.sendall(json.dumps(q).encode())
            query=recv_packet(b)
            pred=model.predict_window(pixels,query,h,k)
            b.sendall(json.dumps(dict(p=pred,stamp=h[-1])).encode())
            points.append(recv_packet(a)['p'])
            dt.append((time.perf_counter()-start)*1000)
    d=dt[8:]
    return dict(count=len(d),median=np.median(d),p95=np.percentile(d,95),mean=np.mean(d),Hz=1000./np.mean(d),checksum=c.hasharray(np.asarray(points)))
if __name__=='__main__':
 init()
 orig=hp.SettleHeld
 a=Quiet(dict(profiles[c.ID],duration=60))
 b=make();cmodel=Assist(b)
 result=[]
 # Verify overlap on the approach, against already computed raw predictions.
 for letter,model in [('B',b),('C',cmodel)]:
    b.model.mix.propose=cmodel.alignment if letter=='C' else cmodel.propose
    b.model.stream.step=cmodel.regrasp if letter=='C' else cmodel.pick_step
    for i in (5,3,4):
        model.reset_history()
        ref=np.load(D/(('Full' if letter=='B' else 'R')+str(i)+'.npz'))['p']
        for j,(pix,q,h,seq,r,pl) in enumerate(buffered(i)):
            if j>=75:break
            y=model.predict_window(pix,q,h,seq)
            assert np.max(np.abs(ref[j]-y))<2e-6
 print('overlap_verified 450',flush=True)
 for i,order in [(1,'ABC'),(5,'CBA'),(3,'BCA'),(6,'ACB'),(2,'CAB'),(7,'BAC'),(4,'ABC')]:
    raw=real(i)
    for letter in order:
        hp.SettleHeld=orig if letter=='A' else Prefix
        b.model.mix.propose=cmodel.alignment if letter=='C' else cmodel.propose
        b.model.stream.step=cmodel.regrasp if letter=='C' else cmodel.pick_step
        m=dict(A=a,B=b,C=cmodel)[letter]
        r=measure(m,raw)
        print(i,letter,r['count'],round(r['Hz'],2),flush=True)
        result.append(dict(letter=letter,source=i,**r))
 write('matched',result)
