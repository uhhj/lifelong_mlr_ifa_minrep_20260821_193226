"""Width-only sensitivity check on the successful trace, with images and joints unchanged."""
from replay import *
@torch.inference_mode()
def test():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.50)
    a,h,root=loadcase(cases[-1])
    prof=next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1)
    c=CacheCore(prof)
    manifest=read(Path('manifest.json'))
    specs=[(126,153,False),(210,255,True),(360,390,False),(474,519,True),(527,555,False)]
    @lru_cache(maxsize=40)
    def image(name):
        im=cv2.imread(str(root/name))
        return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
    tests=[]
    for k,b,opening in specs:
        base=h[k]['q'][6]
        t=h[k]['stamp']
        for j in range(k,b):
            obs=h[j]
            data=np.stack([image(f['images']['model'])for f in obs['window']])
            stamps=obs['history']
            state=np.array(obs['plan']['state_rows'],float)
            state[np.array(stamps)>=t,6]=base
            tests.append((k,j,opening,dict(q=state[-1].tolist(),state_rows=state.tolist()),stamps,data))
    frozen=[]
    res={}
    for e in epochs:
        ck=train/f'epoch{e:03d}.pt'
        assert sha(ck)==manifest['epochs'][str(e)]['hash']
        dec=torch.load(ck,weights_only=True,map_location='cpu',mmap=True)['decoder']
        for key,module in [('temporal_transformer',c.net.temporal_transformer),('policy_head',c.net.policy_head.head)]:
            module.load_state_dict({k.split('.',1)[1]:v for k,v in dec.items()if k.startswith(key+'.')},strict=True)
        if e==2:decoder_graph(c)
        out={}
        for i,(k,j,opening,q,stamps,data) in enumerate(tests):
            if e!=1:c.frozen.copy_(frozen[i])
            pred=c.predict_window(data,q,stamps,[(n,n)for n in range(8)])
            if e==1:frozen.append(c.frozen.clone())
            out.setdefault(k,[]).append(float(pred[6]))
        summary={}
        for k,b,opening in specs:
            widths=np.array(out[k])
            hit=(widths>=50)==opening
            summary[k]=dict(baseline=round(h[k]['q'][6],2),n=b-k,match=int(hit.sum()),
              first=int(np.argmax(hit)) if hit.any()else None,
              peak=round(float(widths.max() if opening else widths.min()),3))
        res[e]=summary
        print(e,[v['match']for v in summary.values()],flush=True)
    save('width_test.json',res)
if __name__=='__main__':test()
