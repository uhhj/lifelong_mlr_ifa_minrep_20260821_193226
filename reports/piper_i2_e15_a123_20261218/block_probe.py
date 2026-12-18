"""Fixed-input analysis of the first premature closing after block release.
Re-evaluate at the same step, without altering the decoded prefix or the checkpoint.
"""
from replay_heads import *

def margin(logits):
    return round(float(logits[0]-logits[1:].max()),5)
def local(m,z,c,prev):
    a=m.logits(z,prev,c)
    assert prev.item()==2
    rec=dict(margin=margin(a),closed=int(a.argmax())==0)
    if m.name=='A0':return rec
    # A1--A3 have identical event layouts. Remove only timing, direction and width-at-event.
    # Keep the previous target, observed width/velocity and M3 probabilities intact.
    neutral=c.clone()
    neutral[3:8]=0
    neutral[9:11]=0
    rec['without_event']=margin(m.logits(z,prev,neutral))
    # Reuse the learned head with the stage vector replaced by equal probabilities.
    neutral=c.clone()
    neutral[-9:]=1/9
    rec['uniform_stage']=margin(m.logits(z,prev,neutral))
    if m.name=='A3':
        zz=z.clone();zz[192:]=0
        rec['without_gru']=margin(m.logits(zz,prev,c))
    return rec

@torch.inference_mode()
def run(s):
    ch.setup()
    sign=audit_run(s);ctx=init_stage(s)
    path=ROOT/'paths_private.npz'
    assert sha(path)==read(ROOT/'replay.json')['paths']
    paths=np.load(path)
    mdata=read(ROOT/'field_index.json')
    out={}
    for name in ['A0']+ORDER:
        u=Runner(selected_model(name,ctx))
        items=[]
        for i in range(3,8):
            cache=ROOT/f'field_{i}.pt'
            assert sha(cache)==mdata['logs'][i]['private_hash']
            db={k:v.cuda() for k,v in load(cache).items()}
            z,h,g,p=decode_main(u,db,True)
            assert np.array_equal(g,paths[name+'_matched'+str(i)])
            e=archived.boundaries(array(db['cmd']))
            t=array(db['times']).astype(float)
            j,b=map(int,e[3:5])
            release=int(j+first(g[j:b]==55))
            offending=np.flatnonzero((g!=55)&np.r_[True,g[:-1]==55])
            early=offending[(offending>release)&(offending<min(b-6,j+45))]
            valid=[k for k in offending if b-8<=k<b+16 and (g[k:k+8]==5).all()]
            assert len(early)
            def assess(k):
                k=int(k)
                st=h[:,k]
                pa=u.m.phase(db['stage'][0,k:k+1],st)
                w=observations(db['x'][0,k:k+1])
                c=u.m.context(st,db['times'][k:k+1],w,pa)
                got=local(u.m,z[0,k],c[0],st[0,0])
                assert got['closed']
                return dict(to_next_ms=time_ms(t,b,k),after_release_ms=time_ms(t,k,release),
                    route=int(db['route'][0,k]),own_stage=int(pa.argmax()),
                    mm=int(g[k]),**got)
            items.append(dict(i=i,first=assess(early[0]),next=assess(valid[0])if valid else None))
        out[name]=items
        print(name,[x['first']['mm']for x in items],flush=True)
    assert audit_run(s)==sign
    dump('block_probe',out)
    print('done')
if __name__=='__main__':run(Path(sys.argv[1]))
