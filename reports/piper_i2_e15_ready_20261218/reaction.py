"""Decompose the six-frame recovery metric without changing any earlier score."""
from check_fixed import *
from rollout import score
class Delays(DemoEval):
    @torch.no_grad()
    def run(self,r,matched=False,record=False):
        m=r.m
        m.eval()
        ix=self.ix
        z=encode_seq(m,self.x[0,ix],self.w[0,ix])
        states,phase=r.decode(z,self.w[0,ix],self.f[0,ix],self.t[ix],
            route=self.rt[ix]if matched else None)
        decision=array(states[:,1:,0]).astype(int)
        flat=np.concatenate([a[:n]for a,n in zip(decision,self.lens)])
        # Independent fault probes. The prefix is never replaced with future observations.
        ix2=self.ix2
        prior=states[self.b,self.j].clone()
        before=states[self.b,self.j-1]
        previous=self.ix[self.b,self.j-1]
        prior=advance(before,self.prior.float(),self.t[previous],self.w[0,previous,0])
        zz=encode_seq(m,self.x[1,ix2],self.w[1,ix2],z[self.b,self.j-1])
        out,_=r.decode(zz,self.w[1,ix2],self.f[1,ix2],self.t[ix2],
            prior,self.rt[ix2]if matched else None,self.force)
        rescue=array(out[:,1:,0]).astype(int)
        ref=score(flat,self.d,rescue,self.cases,True)
        rows=[]
        for seq,c,item in zip(rescue,self.cases,ref['correction']):
            v=c['valid'];dt=c['dt'];lag=c['lag']
            yes=seq[:len(v)]==c['goal']
            match=np.flatnonzero(v&(dt>=lag)&yes)
            delay=int(dt[match[0]]-lag)if len(match)else None
            kept=bool(delay!=None and yes[v&(dt>=lag+delay)].all())
            assert bool(item[1])==(kept and delay<6)
            rows.append([int(c['b']),c['ordinal'],lag,delay,int(kept),int(item[2])])
        events=[]
        for episode,(k,e,o)in enumerate(self.d['es']):
            mask=self.d['ok'][k];j=self.d['j'][k][mask]
            go=MM[flat[k][mask]]
            changes=np.flatnonzero(go!=np.r_[55,go[:-1]])
            disp=[[int(j[a]-e[4]),int(go[a])] for a in changes if j[a]>=e[3]]
            events.append(dict(episode=episode,changes=disp,reference_offsets=[int(b-e[4])for b in e[3:]]))
        return dict(rows=rows,events=events),ref
@torch.inference_mode()
def study(s):
    src.ch.setup();audit(s);check()
    ctx=init_stage(s);teacher=a4.reload(ctx).requires_grad_(False)
    name=read(ROOT/'push_selection.json')['name']
    result={}
    for key in ['val','test','reserve']:
        if key=='reserve':db,d=read_reserve()
        else:db,d=a4.split(key,True)
        result[key]={}
        for q in ['A2',name]:
            if q=='A2':m=a4.baseline(ctx);data=dict(db,x=db['x'][...,-2616:])
            else:m=model(ctx,name);data=convert(teacher,db)
            table,ref=Delays(data,d).run(Runner(m))
            origin='check_'if q=='A2'else 'confirm_'
            assert ref==read(ROOT/(origin+key+'.json'))['results'][q]['causal']
            result[key][q]=table
            for lag in [0,6]:
                rows=[e for e in table['rows']if e[2]==lag]
                print(key,q,lag,[sum(u[3]!=None and u[3]<n and u[4]for u in rows)for n in (6,12,18)],len(rows),flush=True)
    save('reaction',dict(name=name,source=sha(Path(__file__)),splits=result))
    audit(s)
    print('done')
if __name__=='__main__':study(Path(sys.argv[1]))
