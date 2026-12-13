"""Matched field replay. One J35 approach record and three off-path records."""
from eval_staged import *
import cv2
from datetime import datetime
cv2.setNumThreads(1)
NAMES=['191340_616905','211628_715670','211754_716807','211919_717948']
LOGS=['fac31889e9d883b7a3dc6e168af46f5696f4c45cf6da66103af98ec306630b4f',
      '94f7032f5b58115c532b540a865218607890891b6e0ebf3808a21564bb22166a',
      '24230d33a94f9f95291fedaa66493f6354ebfaf1f3406f271c54c0cbd80caba5',
      '38c0c34c2e77f5e091705a3524af4997beb6f3479337a8c935ee0ab267f8266a']
INPUTS=['6915c2f108ef56264de528dab187b629aca30dd4a5c8b0724c04bb94c7ccacef',
        '082737198352568d8a31a8f2163ad79ab49ab5e9c8febacb0c18d03a22f5c8a2',
        'c1fdb92e1ec63e6459e75a09c885d56eb0e683253aec61a6e3e59d7752492611',
        'bcefefb856e131fbaa94d005dd8ce2a83ed26be489a4de6ef5f494ae07e0d6bc']

def read_lines(p):return [json.loads(q) for q in p.read_bytes().splitlines() if q.strip()]
def field_data(ds):
    out=[]
    root=ROOT.parents[1]/'agilex_data_tools/policy_runs'
    for j,stamp in enumerate(NAMES):
        path,=root.glob(f'20261213_{stamp}_B3-Drawer-*-20261213.jsonl')
        folder=path.with_suffix('')
        assert T.file_hash(path)==LOGS[j] and T.file_hash(folder/'inputs.jsonl')==INPUTS[j]
        events=read_lines(path)
        start=next(r['mono_ns'] for r in events if r['event']=='start')
        clock=datetime.fromtimestamp((events[0]['wall_ns']+start-events[0]['mono_ns'])*1e-9).strftime('%H:%M:%S')
        s=[r for r in events if r.get('sent') and r.get('mode')=='execute']
        saved={r['stamp']:r for r in read_lines(folder/'inputs.jsonl') if r['mode_at_query']=='execute'}
        assert len(s)==[185,145,125,126][j]
        stamps=[(v['mono_ns']-start)*1e-9 for v in s]
        hist={}
        plans=[]
        for i,r in enumerate(s):
            inp=saved[r['stamp']]
            p=inp['plan']
            assert len(inp['window'])==8 and p['recomputed']==(i%8==0) and p['offset']==i%8
            assert p['ready'] and not p['missing_state_indices']
            plans.append(p)
            if i%8:continue
            rgb=[]
            for f in inp['window']:
                im=cv2.imread(str(folder/f['images']['model']))
                assert im.shape==(144,384,3)
                rgb.append(np.stack(np.split(im[:,:,::-1],2,axis=1)).transpose(0,3,1,2))
            hist[i]=np.stack(rgb)
        ids=np.arange(0,len(s),8)
        q=np.array([v['q'] for v in s])
        obs=tr.normalize(np.array([p['state_rows'] for p in plans]),'current_width',
                         ds.metadata['state_center'],ds.metadata['state_scale'],None,geom)
        out.append(dict(ids=ids,images=lambda i,hist=hist:hist[i],obs=obs[ids],q=q[ids],
                     times=stamps,clock=clock,labels=[r['jaw_intent'] for r in plans],
                     ref=np.array([r['p'] for r in s]),n=len(s),hash=LOGS[j]))
    return out

def field_eval(data,ds,net,g,epoch):
    if g in GROUPS:load_branch(net,g,epoch)
    mode='front' if g=='J35' else ('p0' if g=='P10' else 'staged')
    lv=predict_lanes(data,net,mode,field=True)
    axis=direction(ds)[0]
    Pmat=np.array([[axis[0],-axis[1],0],[axis[1],axis[0],0],[0,0,1]])
    results=[]
    for j,l in enumerate(lv):
        e=l['e']
        rel=np.array([r[1] for r in l['blocks']])
        jaw=np.array([r[2] for r in l['blocks']])
        post=np.array([r[3] for r in l['blocks']])
        q=e['q'][:,:6]
        pos,ori=geom.fk(q)
        goals,R=geom.compose(q[:,None],rel)
        d=(goals-pos[:,None])@Pmat
        n=e['n']
        cls=jaw.reshape(-1)[:n]
        close=np.isin(cls,[1,2])
        ids=e['ids']
        block=np.flatnonzero(post)
        k=int(block[0]) if len(block) else len(ids)
        if mode=='staged':
            assert np.array_equal(rel[:k],e['front'][:k])
            assert np.array_equal(jaw[:k],e['jaw'][:k])
            assert not post[:k].any() and post[k:].all()
        hit=np.isin(jaw,[1,2]).all(1)&(d[:,-1,0]>5)
        def region(start):
            sel=(ids>=start)&(ids+8<=n)
            h=hit[sel]
            return dict(chunks=int(sel.sum()),hits=int(h.sum()),pairs=int((h[1:]&h[:-1]).sum()),
                    longest=max([b-a for a,b in common.spans(h,np.zeros(len(h),bool),1)]+[0]),
                    median_out=median(d[sel,-1,0]),abs_side=median(abs(d[sel,-1,1])),
                    median_up=median(d[sel,-1,2]),turn=median(geom.rotation_deg(R[sel,-1],ori[sel])) if sel.any() else None)
        switches=np.flatnonzero(close)
        first=int(switches[0]) if len(switches) else None
        tail=common.spans(close,np.zeros(n,bool),1)
        err=None
        if (g=='J35' and j==0) or (g=='P10' and j>0):
            assert ''.join("OCHR"[v] for v in cls)==''.join(r[0] for r in e['labels'])
            err=float(np.linalg.norm(geom.fk(e['ref'][:,:6])[0]-goals.reshape(-1,3)[:n],axis=-1).max())
            assert err<.001
        trans=None
        if 0<k<len(ids):
            trans=dict(index=int(ids[k]),at=round(float(e['times'][ids[k]]),4),
                 jump_mm=round(float(np.linalg.norm(goals[k,0]-goals[k-1,-1])),4),
                 turn_deg=round(float(geom.rotation_deg(R[k,0],R[k-1,-1])),4),
                 d8_first4=d[k:k+4,-1].round(3).tolist())
        results.append(dict(clock=e['clock'],log=e['hash'],steps=n,side6=round(float(d[:6,-1,1].mean()),4),
                outward6=round(float(d[:6,-1,0].mean()),4),first=first,at=None if first is None else round(e['times'][first],4),
                reopen=int((close[:-1]&~close[1:]).sum()),closed_tail=int(n-tail[-1][0]) if len(tail) and tail[-1][1]==n else 0,
                transfer=trans,post_blocks=int(post.sum()),pre_blocks=k,verify_mm=err,
                after=region(first if first is not None else n),late=region(145) if j==0 else None,
                compared=region(93) if j==0 else None,
                onset=[dict(at=round(e['times'][i],4),d8=round(float(d[u,-1,0]),3),closed=bool(np.isin(jaw[u],[1,2]).all()))
                       for u,i in enumerate(ids) if j==0 and i>=93 and i+8<=n]))
    return results
