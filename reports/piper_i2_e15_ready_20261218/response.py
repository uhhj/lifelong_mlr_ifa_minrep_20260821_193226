"""Causal jaw-response sensitivity, with images and arm observations fixed. Never sends commands."""
from optimize import *
import archived
from replay_heads import MM,first,time_ms
from push_select import press

class Curves:
    def __init__(self,db):
        g=array(db['cmd']);w=array(db['width']);t=array(db['times']).astype(float)
        changes=archived.boundaries(g)
        assert g[changes[:5]].tolist()==[5,55,30,55,5]
        self.data=[]
        for idx,k in enumerate(changes[:5]):
            end=changes[idx+1]if idx<4 else min(len(t),k+60)
            # Only the first motion of the final closing is represented.
            if idx==4 and len(changes)>5:
                end=changes[5]
            gap=w[k:end]
            dest=float(np.median(gap[-min(4,len(gap)):])) if idx<4 else 5.
            assert abs(dest-gap[0])>10.
            raw=(gap.astype(float)-gap[0])/(dest-gap[0])
            dt=t[k:end]-t[k]
            self.data.append((dt,np.clip(raw,0.,1.),dest))
    def width(self,order,elapsed,start):
        dt,v,end=self.data[order]
        return start+(end-start)*np.interp(elapsed,dt,v,right=1.)

class Response:
    def __init__(self,table):
        self.table=table
        self.prev=55;self.wood=False;self.changes=[]
    def evaluate(self,times):
        out=np.full(len(times),55.)
        for at,kind,current in self.changes:
            after=times>=at
            if after.any():
                out[after]=self.table.width(kind,times[after]-at,current)
        return out
    def observe(self,k,now,width,new):
        if new==self.prev:return
        if new==30:
            self.wood=True
            order=2
        elif new==5:order=4 if self.wood else 0
        else:order=3 if self.prev==30 else 1
        self.changes.append((now,order,width))
        self.prev=new

def outcome(g,cmd,ts):
    e=archived.boundaries(cmd)
    phase=[]
    for obj in (0,1):
        c,h,b=e[obj*2:obj*2+3]
        w=(18,15)[obj];target=(5,30)[obj]
        early=int((g[(0 if not obj else c-30):c]!=55).sum())
        take=first(g[c:c+w]==target)
        drop=first(g[h:min(h+45,b-6)]==55)
        hold=bool(take!=None and (g[c+take:h]==target).all())
        stable=bool(drop!=None and (g[h+drop:b-6]==55).all())
        phase.append(dict(early=early,contact=take,release=drop,hold=hold,stable=stable,
                   contact_ms=time_ms(ts,c+take,c) if take!=None else None,
                   release_ms=time_ms(ts,h+drop,h) if drop!=None else None,
                   complete=bool(not early and hold and stable)))
    return dict(changes=int(np.count_nonzero(np.diff(g))),parts=phase,
        both=all(x['complete']for x in phase),press=press(g,e,np.arange(len(g))))

class Replay:
    def __init__(self,n,net,jaw,ctx):
        self.n=n;self.net=net;self.jaw=jaw
        self.state=old.blank(n)
        self.mu=torch.as_tensor(ctx[2].norm['center'],device='cuda',dtype=torch.float32)
        self.scale=torch.as_tensor(ctx[2].norm['scale'],device='cuda',dtype=torch.float32)
        self.centers=torch.arange(5,76,10,device='cuda',dtype=torch.float32)
        self.q=torch.zeros(n,8,7,device='cuda')
        self.fake=torch.zeros(n,8,device='cuda')
        self.token=torch.zeros(1,8,4,512,device='cuda')
        self.native=torch.zeros(1,4158,device='cuda')
        self.stage=torch.zeros(1,149,device='cuda')
        self.time=torch.zeros(1,device='cuda')
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.jit.optimized_execution(False):
            with torch.cuda.stream(stream):
                for _ in range(4):self.call()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.next_state,self.error=self.call()
        self.graph.replay()
        torch.cuda.synchronize()
    def call(self):
        q=self.q.clone()
        q[1:,:,6]=self.fake[1:]
        f=src.features(self.net,self.token.expand(self.n,-1,-1,-1),q,False)
        st=self.stage.expand(self.n,-1).clone()
        u=q[:,:,6]
        w=u[:,-1:]
        gap=torch.cat([(w-35)/20,(w-u[:,:1])/18,(w-u[:,-4:-3])/12,
                       torch.exp(-.5*((w-self.centers[None,:])/6)**2)],-1)
        st[:,10:21]=(gap-self.mu[10:21])/self.scale[10:21]
        st[:,25:26]=(torch.abs(w-35)/18-self.mu[25])/self.scale[25]
        error=torch.stack([(st[0]-self.stage[0]).abs().max(),
            (f[0]-self.native[0,-2616:]).abs().max()])
        x=torch.cat([self.native[:,:1542].expand(self.n,-1),f],-1)
        out,_,_=self.jaw(x,st,self.time.expand(self.n),self.state)
        return out,error
    def reset(self):
        self.state.copy_(old.blank(self.n))
    def decide(self,rows,synthetic,token,db,j):
        self.q.copy_(torch.as_tensor(rows).float())
        self.fake[1:].copy_(torch.from_numpy(np.asarray(synthetic,dtype='f')))
        self.token.copy_(token)
        self.native.copy_(db['x'][0,j:j+1])
        self.stage.copy_(db['stage'][0,j:j+1])
        self.time.copy_(db['times'][j:j+1])
        self.graph.replay()
        self.state.copy_(self.next_state)
        return MM[array(self.state[:,0]).astype(int)],array(self.error)

@torch.inference_mode()
def run(s,paths):
    src.ch.setup();audit(s)
    ctx=init_stage(s)
    sys.path.insert(0,str(archived.PREV))
    from replay import CacheCore
    from mock_run import configuration,loadcase
    name=read(ROOT/'push_selection.json')['name']
    profile=configuration(name)
    m=CacheCore(profile)
    sensor=src.ch.original()
    jaw=torch.jit.load(str(ROOT/('step_'+name+'.pt')),map_location='cuda').eval()
    rep=Replay(5,sensor,jaw,ctx)
    tables={i:Curves(database(i,True))for i in range(3,8)}
    expected=np.load(ROOT/('private_'+name+'.npz'))
    index=read(A4DIR/'field_index.json')['logs']
    result=[]
    print('warming complete',flush=True)
    for i,p in enumerate(paths):
        if i<3:continue
        assert sha(p)==index[i]['log'] and sha(p.with_suffix('')/'inputs.jsonl')==index[i]['inputs']
        a,get=loadcase(p);db=database(i,True)
        donors=[r for r in tables if r!=i]
        responses=[Response(tables[r])for r in donors]
        assert len(donors)==4
        rep.reset();actions=[];err=[];arms=[]
        for j in range(len(a)):
            pix,query,times,ids=get(j,0)
            y=m.predict_window(pix,query,times,ids);arms.append(y[:6])
            ts=(np.array(times,dtype=np.int64)-a[0]['stamp'])/1.e9
            assert ts[-1]==(a[j]['stamp']-a[0]['stamp'])/1e9
            sim=np.stack([r.evaluate(ts)for r in responses])
            obs=np.asarray(query['state_rows'],np.float32)
            step,diff=rep.decide(obs,sim,m.frozen.view(1,8,4,512),db,j)
            actions.append(step);err.append(diff)
            for r,v,c in zip(responses,sim,step[1:]):
                r.observe(j,ts[-1],v[-1],int(c))
        raw=np.stack(actions).T
        reference=expected['causal'+str(i)]
        maxerr=np.max(err,axis=0).tolist()
        diffs=int((raw[0]!=reference).sum())
        assert digest(np.array(arms))==index[i]['arm_sha']
        cmd=array(db['cmd']);ts=array(db['times']).astype(float)
        cases=[dict(donor=k,changed=int((row!=reference).sum()),**outcome(row,cmd,ts))for k,row in zip(donors,raw[1:])]
        record=dict(i=i,errors=maxerr,command_mismatches=diffs,baseline=outcome(raw[0],cmd,ts),cross=cases)
        print(i,maxerr,diffs,[(r['both'],r['changes'],r['press']['offset'])for r in cases],flush=True)
        result.append(record)
        assert diffs==0
    save('response',dict(key=name,decision=sha(ROOT/'push_selection.json'),source=sha(Path(__file__)),items=result))
    audit(s)
    print('done')
if __name__=='__main__':run(Path(sys.argv[1]),list(map(Path,sys.argv[3:])))
