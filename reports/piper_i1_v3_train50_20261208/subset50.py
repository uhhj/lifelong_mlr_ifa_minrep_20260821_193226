"""Create a non-destructive, cache-relative selection. Run beside choose50 and measure50."""
import sys,hashlib,json,math
from pathlib import Path
import numpy as np
from choose50 import choose
def read(p):return json.loads(p.read_bytes())
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()
def ranges(ids):
    x=sorted(ids)
    return [[i,j] for i,j in zip([t for t in x if t-1 not in ids],[t for t in x if t+1 not in ids])]
def normalize(x,ok=None):
    low,high=np.percentile(x.astype(float),[1,99],axis=0)
    if ok is not None:low[6],high[6]=np.percentile(x[ok,6].astype(float),[1,99])
    return ((low+high)/2).tolist(),np.maximum((high-low)/2,[.01]*6+[1.]).tolist()
def verify_source(run):
    pre=read(run/'preflight.json')
    assert pre['index_verified']
    for k,v in pre['cache_sha256'].items():
        assert sha(run/'cache'/k)==v,k
    return pre['cache_sha256']
def create(run,out,rows):
    source=verify_source(run)
    base=run/'cache'
    m=read(base/'metadata.json'); st=read(base/'startup.json')
    arr=lambda n:np.load(base/(n+'.npy'),allow_pickle=False,mmap_mode='r')
    eps=m['episodes'];owner=np.full(m['frames'],-1,dtype=int)
    for j,e in enumerate(eps):
        assert e['episode_id']==st[j]['episode_id'] and e['split']==st[j]['split']
        assert e['start']==(eps[j-1]['stop'] if j else 0)
        owner[e['start']:e['stop']]=j
    assert owner.min()==0 and len(eps)==77
    assert [e['episode_id'] for e in eps if e['split']=='train']==[r['id'] for r in rows]
    skip=choose(rows);gap=arr('gap_after')
    flags=arr('gripper_valid')
    hit={h[0] for r in rows for h in r['hits']}; rare={i for r in rows for i in r['rare']}
    def pools(jj,split):
        ids=arr(split)
        assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==m['index_sha256'][split]
        ii=ids[np.isin(owner[ids],jj)]
        assert np.array_equal(owner[ii-7],owner[ii+7]) and not gap[ii[:,None]+np.arange(-7,7)].any()
        first={eps[j]['start']:j for j in jj if st[j]['status']=='eligible'}
        for i,j in first.items():
            n=min(3,st[j]['max_continuous_blocks_capped_at_5'])
            assert n and not gap[i:i+8*n-1].any() and owner[i+8*n-1]==j
        s=set(map(int,ii))
        middle=np.array([i for i in sorted(s) if i+8 in s and i+16 in s and not gap[i-7:i+23].any()],dtype=np.int64)
        assert np.array_equal(owner[middle-7],owner[middle+23])
        mask=np.isin(owner,jj)
        counts=dict(episodes=len(jj),frames=int(mask.sum()),ordinary=len(ii),startup=len(first),single=len(ii)+len(first),middle=len(middle),gripper_flagged=int((~flags[mask]).sum()))
        if split=='train':
            assert hit<=s and rare<=s
            counts.update(correction_episodes=len(set(owner[list(hit)])),correction_windows=len(hit),rare_windows=len(rare))
        return counts,ii,first,middle,mask
    report=dict(format='I1 v3 subset; indices in original v3 cache coordinates',source=source,excluded=list(skip.values()),splits={})
    report['before']=pools(list(range(61)),'train')[0]
    for split in ('train','val','test'):
        jj=[j for j,e in enumerate(eps) if e['split']==split and j not in skip]
        cnt,ii,first,middle,mask=pools(jj,split)
        assert len(jj)==(50 if split=='train' else 8)
        if split!='train':assert np.array_equal(ii,arr(split))
        else:
            norm={}
            for name in ('state','command'):
                norm[name+'_center'],norm[name+'_scale']=normalize(arr(name)[mask],flags[mask] if name=='command' else None)
            write(out/'normalization.json',norm)
            np.save(out/'train_middle.npy',middle,allow_pickle=False)
            np.save(out/'train_frames.npy',np.flatnonzero(mask),allow_pickle=False)
            np.save(out/'correction_windows.npy',sorted(hit),allow_pickle=False)
        np.save(out/(split+'.npy'),ii,allow_pickle=False)
        np.save(out/(split+'_first.npy'),np.array(sorted(first),dtype=np.int64),allow_pickle=False)
        if split!='train':assert sha(out/(split+'.npy'))==source[split+'.npy']
        ids=[eps[j]['episode_id'] for j in jj]
        (out/(split+'.txt')).write_text('\n'.join(ids)+'\n')
        report['splits'][split]=dict(counts=cnt,rows=jj,ids=ids)
    detail=[]
    for r in rows:
        h=r['hits'];j=r['row'];lo=eps[j]['start']
        detail.append(dict(row=j,id=r['id'],selected=j not in skip,ordinary=r['windows'],first=r['first'],
            matched=len(h),left=sum(v[1]<0 for v in h),right=sum(v[1]>0 for v in h),rare=len(r['rare']),extreme=len(r['left']),
            ranges_in_trimmed_episode=ranges({v[0]-lo for v in h})))
    write(out/'coverage.json',detail)
    write(out/'selection.json',report)
    return report
if __name__=='__main__':
    from measure50 import measure,meta
    rows=[measure(j,e) for j,e in enumerate(meta['episodes']) if e['split']=='train']
    dest=Path(__file__).parent
    report=create(Path(sys.argv[1]),dest,rows)
    print(json.dumps({s:v['counts'] for s,v in report['splits'].items()}))
