"""Whole-record head-only ablations. These perturbations are diagnostics only."""
from interventions import *
conditions=['original','change_mean','change_l3','both_l3','wrist_l3','overhead_l3']

def decode_branch(probs,stage,prev):
    ans=[]
    for table,k in zip(probs.argmax(-1),stage):
        label=table[{55:2,5:0,30:1}[prev]]
        if label==0:prev=split_goal(5,prev,int(k),30)
        elif label==2:prev=55
        ans.append(prev)
    return np.array(ans)
def probe(head,net,tokens,q):
    versions={k:[] for k in conditions}
    for n in range(0,len(q),128):
        sel=slice(n,n+128)
        x=features(net,tokens[sel],q[sel],False)
        vis=tokens[sel,:,1:3].flatten(2).float()
        assert x.shape[1]==2616 and torch.equal(x[:,512:1536],vis[:,-1])
        assert torch.allclose(x[:,1536:2560],vis[:,-1]-vis[:,:3].mean(1))
        mean3=vis[:,-3:].mean(1);change=mean3-vis[:,:3].mean(1)
        for name in conditions:
            a=x.clone()
            if name=='change_mean':
                a[:,1536:2560]=head[1][1536:2560]
            if name in ['change_l3','both_l3']:a[:,1536:2560]=change
            if name=='both_l3':a[:,512:1536]=mean3
            if name=='wrist_l3':
                a[:,1024:1536]=mean3[:,512:]
                a[:,2048:2560]=change[:,512:]
            if name=='overhead_l3':
                a[:,512:1024]=mean3[:,:512]
                a[:,1536:2048]=change[:,:512]
            versions[name].append(branches(head,a))
    return {k:np.concatenate(v)for k,v in versions.items()}
def metrics(i,p,fp,is_original):
    cmd=field[f'g{i}']
    g=decode(p,phase[str(i)])
    ref=reference['chain'][i]
    if is_original:
        assert np.array_equal(g,goals(ref))
        assert abs(p-field[f'chain{i}']).max()<1e-5
        if i>=3:assert abs(fp-field[f'chain_fixed{i}']).max()<1e-5
    c=int(boundaries(cmd)[0])
    result=dict(early=int(sum(g[:c]!=55)),switch=int(np.count_nonzero(np.diff(g[:c]))))
    if i>=3:
        for name,(c,j,b) in profile(boundaries(cmd)).items():
            tag='handle'if name=='handle'else 'cube'
            goal=5 if name=='handle'else 30
            ready=c+(18 if goal==5 else 15)
            held=int(sum(g[ready:j]==goal))
            missed=not np.any(g[c:ready]==goal)
            lost=int(np.sum((g[ready:j]==55)&(g[ready-1:j-1]==goal)))
            limit=min(b-j,45)
            fb=decode_branch(fp[j:j+limit],phase[f'{i}_{j}'][:limit],g[j-1])
            signal=np.count_nonzero(((fb==55)&(np.r_[g[j-1],fb[:-1]]!=55))[:ref[tag]['rise']])
            active=bool(not missed and held==j-ready and signal)
            def collapse(seq):
                first=np.flatnonzero(seq==55)
                return bool(len(first)and (seq[first[0]:]!=55).any())
            rclose=collapse(g[j:j+limit])
            # Inject the same single wrong previous target as in the earlier report.
            retry_open=decode_branch(fp[j+6:j+18],phase[f'{i}_{j}'][6:18],goal)
            retry_close=decode_branch(p[c+6:ready],phase[str(i)][c+6:ready],55)
            result[tag]=dict(held=held,missed=missed,lost=lost,active=active,
                reclose=bool(active and rclose),stable=bool(active and not collapse(fb)),
                retry_close=bool((retry_close==goal).any()),retry_open=bool((retry_open==55).any()),
                no_early=bool((g[c-30:c]==55).all()))
            if is_original:
                v=ref[tag]
                assert (held,missed,lost,active,rclose)==(v['held_target'],v['missed'],v['lost'],v['qualified'],v['real']['reclose'])
    return result

@torch.inference_mode()
def main():
    setup();audit();check();cv2.setNumThreads(1)
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1))
    cp=INC/'epoch015.pt'
    prof.update(epoch=15,updates=6855,checkpoint=str(cp.relative_to(station.parent)),sha256=sha(cp))
    core=CacheCore(prof);net=original();head=selected()
    records={k:[]for k in conditions}
    for i,a,h in get_logs(list(map(Path,sys.argv[2:]))):
        folder=Path(sys.argv[2+i]).with_suffix('')
        @lru_cache(maxsize=40)
        def rgb(name):
            im=cv2.imread(str(folder/name))
            return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
        buf=[]
        for n,obs in enumerate(h):
            pixels=np.stack([rgb(frame['images']['model'])for frame in obs['window']])
            query=dict(q=obs['q'],state_rows=obs['plan']['state_rows'])
            pred=core.predict_window(pixels,query,obs['history'],list(range(8)))
            assert abs(pred[6]-field[f'base{i}'][n])<1e-5
            buf.append(core.frozen[0].view(8,4,512).clone())
        x=torch.stack(buf)
        q=torch.tensor(np.array([obs['plan']['state_rows'] for obs in h]),device='cuda',dtype=torch.float32)
        allp=probe(head,net,x,q)
        if i>=3:
            fixed=q.clone()
            for j in boundaries(field[f'g{i}'])[1:4:2]:
                for u in range(j,j+45):
                    mask=torch.tensor(np.array(h[u]['history'])>=h[j]['stamp'],device='cuda')
                    fixed[u,mask,6]=q[j,-1,6]
            allf=probe(head,net,x,fixed)
        for k in conditions:
            r=metrics(i,allp[k],allf[k]if i>=3 else None,k=='original')
            records[k].append(r)
        print(i,flush=True)
    check();dump('ablation.json',records);print('done')
if __name__=='__main__':main()
