"""Vary width response and wrist appearance independently on recorded observations."""
from field import *
import runner,copy
@torch.inference_mode()
def replay(k,net,aux,params):
    start=rd(here/'field_m4.json')[k]['M4']['first']
    src=episode(k)
    oldfront=np.load(here/f'front{k}.npy')
    net.reset_history()
    variants=[(0,False),(12,False),(26,False),(36,False),(26,True)]
    result=[]
    for delay,swap in variants:
        net.reset_history()
        pack={n:z.copy() for n,z in src.items()}
        alt=oldfront.copy()
        for i,(step,frames,st,q,hit,ref,t) in enumerate(series(k)):
            if step>start+75: break
            ids=np.arange(step-7,step+1)
            u=np.clip((ids-start-delay)/10.,0,1)
            st=st.copy()
            st[:,6]=st[:,6]*(1-u)+55*u
            q=q.copy()
            q[6]=st[-1,6]
            if swap and step>=start-16:
                w=frames[:,1].transpose(0,2,3,1)
                w=[cv2.warpAffine(pic,np.float32([[1,0,12],[0,1,-8]]),(192,144),
                    borderMode=cv2.BORDER_REFLECT_101)for pic in w]
                frames[:,1]=np.array(w).transpose(0,3,1,2)
            net.rows=st
            # Use a fresh M3 history under the perturbed state, not the archived intents.
            pred=net._rollout(frames[None],q,q)
            net.post.close_history.extend((pred[hit,6]==5).tolist())
            pack['pred'][i]=pred
            pack['score'][i]=net.info['close_score']
            pack['q'][i]=q
            pack['st'][i]=st
            pack['screen'][i]=frames[-1,1]
        out=infer(aux,pack)
        pr=mix(pack,out,alt,params)
        selected=(pack['ix']>=start-16)&(pack['ix']<=start+60)
        # Alternative handle motion has negligible weight here.
        assert pr['free'][selected].max()<1e-6
        entry=dict(delay=delay,shift=swap)
        for name,branch in [('M3',baseline(pack)),('M4',pr)]:
            opened=~branch['closed'][pack['used']]
            idx=np.arange(start,start+delay+10)
            hits=np.flatnonzero(opened[start-16:start+50])+start-16
            entry[name]=dict(first=int(hits[0]) if hits.size else None,open=int(opened[idx].sum()),n=len(idx),
                longest=int(max([len(s)for s in ''.join('1'if f else '0' for f in opened[start-16:start+60]).split('0')])))
        result.append(entry)
    return result
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.23)
    net=runner.load_policy(runner.PROFILES[key])
    aux=load_head()
    pars=rd(here/'m4_selection.json')['params']
    answer={k:replay(k,net,aux,pars)for k in fieldkeys[::2]}
    dump('stress.json',answer)
    print('done',flush=True)
