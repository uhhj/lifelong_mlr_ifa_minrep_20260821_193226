"""Read the unused 6 demos only after the candidate and its checkpoint are fixed."""
from optimize import *
from decimal import Decimal
import cv2
def expand(ranges):
    return np.array([i for a,b in ranges for i in range(a,b+1)],int)
def raw_demo(root,c,a):
    eid=c['id'];directory=root/eid
    assert a['episode']==eid and a['decision']=='accepted'
    left,right=a['training_rows_inclusive']
    assert c['source_rows_inclusive']==[left,right]
    assert sha(directory/'episode_summary.json')==a['source_hashes']['summary_sha256']
    alignment=directory/'alignment.jsonl'
    assert sha(alignment)==a['source_hashes']['alignment_sha256']
    samples=[json.loads(x) for x in alignment.read_bytes().splitlines()if x]
    assert len(samples)==a['raw_pairs']
    view=['overhead','wrist']
    t=np.array([x['sample_monotonic_ns']for x in samples],np.int64)
    seq=np.array([[x['cameras'][k]['sequence']for k in view] for x in samples])
    diff=np.diff(seq,axis=0)
    assert (diff>0).all()and (np.diff(t)>0).all()
    gap=(np.diff(t)>50_000_000)|(diff!=1).any(1)
    masks=a['mask']['ranges']
    assert np.array_equal(np.flatnonzero(gap),expand(masks['gap_after']))
    quiet=set(expand(masks['quiet']))
    ordinary=np.array([i for i in range(left+7,right-6)if i not in quiet and not gap[i-7:i+7].any()])
    assert np.array_equal(ordinary,expand(c['valid_8x8_anchors']))
    start=left
    if c['optional_startup_anchor']is not None:
        assert c['optional_startup_anchor']==left and left>=7 and not gap[left-7:left+7].any()
        anchors=np.r_[left,ordinary];start=left-7
    else:anchors=ordinary
    ix=anchors[:,None]-np.arange(7,-1,-1)[None]-start
    assert ix.min()>=0 and (np.diff(ix,axis=1)==1).all()
    q=np.array([r['feedback']['joints_rad']+[r['feedback']['gripper_mm']]for r in samples[start:right+1]],np.float32)
    cmd=np.array([r['target']['gripper_mm']for r in samples[left:right+1]])
    assert np.isfinite(q).all() and np.isfinite(cmd).all()
    good=np.ones(len(cmd),bool)
    for k in ('gripper_negative','gripper_terminal'):good[expand(c[k])-left]=False
    assert np.array_equal(np.flatnonzero(cmd<0)+left,expand(c['gripper_negative']))
    ids=np.flatnonzero(good)
    edges=ids[1:][np.diff(cmd[ids]>=50)]
    assert len(edges)>=5 and (cmd[edges[:5]]>=50).tolist()==[False,True,False,True,False]
    original=edges.copy()
    for j in (1,3):
        at=edges[j]
        w=ids[(ids>=max(edges[j-1]+1,at-12))&(ids<=at)]
        if len(w)>=2:
            low=cmd[w].min()
            prior=w[(cmd[w]<=low+5)&(w<at)]
            if len(prior):edges[j]=w[w>prior[-1]][0]
    assert (np.diff(edges)>0).all()
    cam=directory/'episode0'/'camera'/'color'
    names=sorted((cam/'overhead').glob('*.jpg'),key=lambda p:Decimal(p.stem))
    assert len(names)==len(samples) and all(abs(int(Decimal(p.stem)*10**9)-int(u))<=500 for p,u in zip(names,t))
    assert {p.name for p in names}=={p.name for p in (cam/'wrist').glob('*.jpg')}
    images=np.empty((len(q),2,3,144,192),np.uint8)
    for j,path in enumerate(names[start:right+1]):
        for v,k in enumerate(view):
            frame=cv2.imread(str(cam/k/path.name))
            assert frame.shape==(480,640,3)
            images[j,v]=cv2.resize(frame,(192,144),interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1)
    info=dict(id_hash=hashlib.sha256(eid.encode()).hexdigest(),events=len(edges),rows=right-left+1,
              windows=len(ix),valid=int(good[anchors-left].sum()),prefix=int(start<left),
              anchor_sha=digest(ix),images=digest(images),source=a['source_hashes']['alignment_sha256'])
    return ix,q,images,t[anchors],edges+left-start,original+left-start,good[anchors-left],info
def build_data(root):
    train=read(CACHE/'selection.json')
    used={v['id'] for cases in train['splits'].values()for v in cases}
    other=train['reserve_ids']
    assert len(used)==66 and not used.intersection(other)and len(set(other))==len(other)==6
    specs=CACHE.parent/'audit'
    audits={v['episode']:v for v in read(specs/'episode_audit.json')}
    choices={v['id']:v for v in read(specs/'train_candidates.json')}
    es=[];states=[];times=[];images=[];valid=[];anchors=[];records=[]
    start=0;off=0
    for j,eid in enumerate(other):
        indices,q,photos,stamps,e,oldedge,ok,metadata=raw_demo(root,choices[eid],audits[eid])
        es.append((np.arange(start,start+len(indices)),e+off,oldedge+off))
        anchors.append(indices+off);states.append(q);images.append(photos)
        times.append((stamps-stamps[0])/1e9)
        valid.append(ok);records.append(metadata)
        start+=len(indices);off+=len(q)
        print('reserve',j,len(indices),int(ok.sum()),flush=True)
    idx=np.concatenate(anchors)
    j=idx[:,-1];goal=np.full(len(j),-1);prior=goal.copy();last=goal.copy()
    dt=goal.copy();ref=goal.copy();next_d=goal.copy()
    for k,e,o in es:
        seq=np.array([2]+[2 if h%2 else (1 if h==2 else 0)for h in range(len(e))])
        step=np.searchsorted(e,j[k],side='right')
        goal[k]=seq[step];prior[k]=seq[np.maximum(step-1,0)]
        last[k]=np.r_[2,goal[k[:-1]]]
        ref[k]=np.r_[-10000,e][step]
        dt[k]=j[k]-ref[k]
        next_d[k]=np.r_[e,10**8][step]-j[k]
    assert np.all(goal>=0)
    d=dict(idx=idx,q=np.concatenate(states),j=j,goal=goal,prior=prior,last=last,ok=np.concatenate(valid),es=es,
           dt=dt,ref=ref,next_d=next_d)
    return d,np.concatenate(images),np.concatenate(times).astype('f'),records
@torch.inference_mode()
def compute(s):
    assert (ROOT/'selection.json').is_file()
    src.ch.setup();audit(s)
    ctx=init_stage(s)
    d,images,t,items=build_data(s.parent/'recordings')
    net=src.ch.original()
    import encode
    idx=d['idx'];q=d['q'][idx].astype('f')
    used,rev=np.unique(idx,return_inverse=True)
    rev=rev.reshape(idx.shape)
    chunks=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        lang=net.text(input_ids=net.ids,attention_mask=net.attention).pooler_output[3:4]
        scale=net.film_scale(lang);shift=net.film_shift(lang)
        for start in range(0,len(used),96):
            selected=images[used[start:start+96]]
            pixels=encode.prep(net,torch.from_numpy(selected).cuda().flatten(0,1))
            vis=net.image_proj(net.vision(pixel_values=pixels).pooler_output)
            chunks.append((vis*(1+scale)+shift).view(-1,2,512))
        tokens=torch.cat([lang[:,None].expand(len(used),1,-1),torch.cat(chunks),
               torch.zeros_like(chunks[0][:1,:1]).expand(len(used),1,-1)],1).float()
    first=[images[idx[k[0]],0]for k,e,_ in d['es']]
    stage=src.make_stages(ctx,first,images[d['j'],1],q,d['es'])
    alt,ids=src.stale_rows(d)
    x=src.reencode(net,tokens,rev,q)
    z=x.clone();z[ids]=src.reencode(net,tokens,rev[ids],alt[ids])
    assert np.array_equal(alt[:,:,:6],q[:,:,:6])
    assert torch.equal(x[:,512:-56],z[:,512:-56])
    raw=dict(x=torch.stack([x,z]),stage=torch.stack([stage(q),stage(alt)]),times=torch.from_numpy(t),
             valid=torch.from_numpy(d['ok']),target=torch.from_numpy(d['goal']))
    tiles=np.concatenate([tile(images[a:a+128,1])for a in range(0,len(images),128)])
    pix=side(tiles[d['j']],tiles[idx[:,:3]])
    db=pack(raw,torch.from_numpy(pix))
    data={k:torch.as_tensor(v)for k,v in d.items() if k!='es'}
    data['es']=[tuple(torch.as_tensor(p)for p in triple) for triple in d['es']]
    h=private('reserve',dict(db=db,d=data))
    save('reserve_index',dict(selection=sha(ROOT/'selection.json'),source=sha(Path(__file__)),cache_hash=h,
          episodes=items,examples=len(t),valid=int(d['ok'].sum()),mask=digest(d['ok']),label=digest(d['goal'])))
    audit(s)
    print('done')
def read_reserve():
    m=read(ROOT/'reserve_index.json')
    assert m['selection']==sha(ROOT/'selection.json')and m['cache_hash']==sha(ROOT/'reserve.pt')
    packed=load(ROOT/'reserve.pt')
    d={k:v.numpy() for k,v in packed['d'].items()if k!='es'}
    d['es']=[tuple(v.numpy()for v in tri)for tri in packed['d']['es']]
    assert digest(d['ok'])==m['mask']and digest(d['goal'])==m['label']
    return {k:v.cuda()for k,v in packed['db'].items()},d
if __name__=='__main__':compute(Path(sys.argv[1]))
