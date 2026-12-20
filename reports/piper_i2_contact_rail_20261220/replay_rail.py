"""Native ten-row policy head, same jaw and state sequence. No hardware calls."""
from rebuild_modes import *
from memory_replay import book,projected,ref_offsets,carried,combine,BOOK,delta,metrics,stats as old_stats,norm,longest

def checkpoint(name):
    p=OUT/(name+'_best.pt')
    a=val(name+'_done')
    assert sha(p)==a['weight'] and a['baseline']==DIGEST and a['jaw']==JAW_HASH
    w=load(p)
    assert w['name']==name and w['mode']==a['config']['mode'] and w['step']==a['best']['step']
    return w

def readout(head,z,a):
    rows=[head.forward_fn(x.expand(10,-1).contiguous()) for x in z.cuda().split(1)]
    mu,_,l=[torch.cat([m[:1] for m in part]) for part in zip(*rows)]
    k=l.argmax(-1)
    q=numpy(a['q'])[:,:6].astype(float)
    p=q+numpy(mu[torch.arange(len(k),device=k.device),k,:6])*U[:6]
    assert np.isfinite(p).all()
    new=dict(a,p=a['p'].clone(),component=k.cpu(),z=z)
    new['p'][:,:6]=torch.from_numpy(p)
    return new

def features(i,mode,b):
    if mode in MODES:return b['groups'][mode]
    return wider(i)[mode]

def movement(rec,data,r,key):
    q=np.array([a['q']for a in rec.sent])
    p=numpy(data['p'])
    m=np.array([a['measured_at_send']for a in rec.sent])
    direct,_=projected(rec,data)
    seq,fault=carried(rec,data)
    assert np.array_equal(seq[:,6],direct[:len(seq),6])
    stack={'raw':(q,p),'matched':(m,direct),'carried':(m[:len(seq)],seq)}
    d={label:delta(*xy,0)for label,xy in stack.items()}
    for label,desc in [('raw','raw'),('matched','dispatch')]:
        for tag,(l,h)in r['windows'].items():
            assert old_stats(d[label][l:h])==r['both'][key]['sections'][tag][desc]
    return dict(covered=len(seq),fault=fault),d
def aggregate(data,profiles):
    out={}
    for group,x in BOOK.items():
        out[group]={}
        for tag in ['raw','matched','carried']:
            g=[]
            for i,seg in x:
                a,b=profiles[i]['windows'][seg]
                d=data[i][tag]
                assert b<=len(d),(i,tag,seg,b,len(d))
                g.append(d[a:b])
            y=combine(g)
            y['pull_chain']=max(int(longest(h[:,1]<-2))for h in g)
            y['rise_chain']=max(int(longest(h[:,2]>2))for h in g)
            out[group][tag]=y
    return out

def cached(name,i):
    key='run_'+name+'_'+str(i)
    p=OUT/(key+'.pt')
    assert val(name+'_replay')['outputs'][i]['cache']==sha(p)
    return load(p)
@torch.inference_mode()
def replay(names):
    prep()
    head=model().policy_head
    base=copy.deepcopy(head)
    ref=ref_offsets(Recorded(5))
    archive=[Recorded(i)for i in range(6)]
    for name in names:
        weights=checkpoint(name)
        head.load_state_dict(weights['model'],strict=True)
        mode=weights['mode']
        profiles=[];outputs=[];curves=[];loops=[]
        groups={'rail':[],'candidate':[]}
        for i,rec in enumerate(archive):
            b=frozen(i)
            old=previous_cache('centered',i)
            check=readout(base,b['groups']['original'],old)
            assert torch.equal(check['p'],old['p']) and torch.equal(check['component'],old['component'])
            z=features(i,mode,b)
            a=readout(head,z,old)
            assert torch.equal(a['p'][:,6],old['p'][:,6]) and torch.equal(a['logits'],old['logits'])
            key='run_'+name+'_'+str(i)
            savept(key,a)
            nets={'steady':previous_cache('baseline',i),'rail':old,'candidate':a}
            r,c=book(rec,i,nets,ref)
            ver={}
            for side in groups:
                ver[side],d=movement(rec,nets[side],r,side)
                groups[side].append(d)
            box=r['windows']
            l,h=box['approach']
            v=[groups[k][-1]['raw'][l:h] for k in groups]
            diff=norm(v[1]-v[0])
            r['approach_drift']=rnd(diff.mean())
            r['approach_p95']=rnd(np.percentile(diff,95))
            r['forward']=[int((y[:,1]>0).sum())for y in v]
            r['lift5']=[int((y[:,2]>5).sum())for y in v]
            r['both'].pop('steady')
            curves.append(np.array(c)[:,[0,*range(11,33)]].tolist())
            loops.append([rnd(groups[k][-1]['carried'],5)for k in groups])
            profiles.append(r)
            outputs.append(dict(trial=i,n=len(z),source=SOURCES[i][1],status=ver,
                  cache=sha(OUT/(key+'.pt')),same_jaw=True,baseline_exact=True))
        summary={k:aggregate(d,profiles)for k,d in groups.items()}
        save(name+'_series_private',dict(profiles=profiles,curves=curves,loops=loops))
        assert clean()
        save(name+'_replay',dict(outputs=outputs,groups=summary,weight=val(name+'_done')['weight'],
            mode=mode,step=weights['step'],station_ok=clean(),source=sha(Path(__file__)),at=clock()))
        for k in ['hold','empty','reference']:
            x=summary['candidate'][k]
            print(name,k,[[a[m]for m in ['down','side','up','out2','straight','mean']]for a in x.values()],flush=True)
    print('PASS REPLAY',flush=True)
if __name__=='__main__':replay(sys.argv[1:])
