"""Compare one-hit scoring with persistent recovery on held-out demonstrations."""
from archived import CHAIN,validate
import archived
import sys
sys.path.insert(0,str(CHAIN))
from chain_utils import *
def measure(d,probs,ids,lagged,model,sp):
    f=lagged.argmax(2)
    p=probs.argmax(2)
    out=roll(p,d)
    scores=score_chain(probs,d,ids,lagged)
    ref=read(CHAIN/'holdout.json')[model] if sp=='test'else read(CHAIN/'selection.json')['best' if model=='chain' else 'baseline']
    assert ref['counts']==scores['counts'] and ref['chain']==scores['chain']
    # Use the same faulty preceding target and onset as the archived metric.
    # Continue with the predicted previous target after the first correct event.
    results=[]
    for episode,(k,edges,o) in enumerate(d['es']):
        for ordinal,t in enumerate(edges):
            group=d['ref'][ids]==t;dt=d['dt'][ids]
            for lag in (0,6):
                stream=np.flatnonzero(group&(dt>=lag)&d['ok'][ids])
                x=stream[dt[stream]<lag+6]
                if not len(x):continue
                i=ids[x[0]];prior=int(d['prior'][i]);goal=int(d['goal'][i])
                action=2 if goal==2 else 0
                where=np.flatnonzero(f[x,prior]==action)
                hit=len(where)>0
                correct_all=[];r=prior
                for h in stream:
                    cls=f[h,r]
                    if cls==0 and r==2:
                        r=goal if goal!=2 else prior
                    elif cls==2:r=2
                    correct_all.append(r==goal)
                status=np.array(correct_all)
                assert hit==bool(status[:len(x)].any())
                enough=bool(len(stream)==18-lag and np.all(np.diff(dt[stream])==1))
                good=bool(hit and status[where[0]:].all())
                results.append(dict(episode=episode,ordinal=ordinal,lag=lag,hit=hit,complete=enough,
                    held=good,steady_last3=bool(hit and len(stream)>=3 and status[-3:].all())))
    assert [sum(o['hit']for o in results),len(results)]==scores['counts']['recovery']
    def summary(rows):
        return [len(rows),sum(x['hit']for x in rows),sum(x['held']for x in rows),sum(x['steady_last3']for x in rows)]
    summary_result=dict(overall=summary(results),complete=summary([o for o in results if o['complete']]),
        by_event=[summary([o for o in results if o['ordinal']==j])for j in range(5)])
    # Give both models oracle previous targets only for diagnosis.
    oracle=d['last'].copy()
    pred=p[np.arange(len(p)),oracle]
    intent=np.where((d['goal']==2)==(oracle==2),1,np.where(d['goal']==2,2,0))
    forced=np.where(pred==0,False,np.where(pred==2,True,oracle==2))
    usable=d['ok'];op=d['goal']==2
    summary_result.update(roll_errors=int(np.sum(((out==2)!=op)&usable)),
        teacher_errors=int(np.sum((forced!=op)&usable)),valid=int(usable.sum()),
        intent_confusion=np.bincount(3*intent[usable]+pred[usable],minlength=9).reshape(3,3).tolist())
    valid_segments=[]
    for k,e,_ in d['es']:
        a=out[k];z=d['j'][k];ok=d['ok'][k]
        for v in [0,2]:
            c,j,b=e[v:v+3]
            obj=v//2
            # Partition continuous full actions into step failures.
            prior=ok&(z>=c-30)&(z<c)
            first=np.flatnonzero(ok&(z>=c)&(z<c+12)&(a==obj))
            give=np.flatnonzero(ok&(z>=j)&(z<j+12)&(a==2))
            sample=dict(early=bool(np.any(a[prior]!=2)),miss=not len(first),no_open=not len(give),
                 hold_bad=None,reverse=None)
            if len(first)and len(give):
                sample['hold_bad']=bool(np.any(a[ok&(z>=z[first[0]])&(z<z[give[0]])]!=obj))
                sample['reverse']=bool(np.any(a[ok&(z>=z[give[0]])&(z<min(b-6,j+45))]!=2))
            valid_segments.append(sample)
    for tag,items in [('handle',valid_segments[::2]),('block',valid_segments[1::2])]:
        summary_result[tag]={k:[sum(bool(a[k])for a in items),sum(a[k]!=None for a in items)]for k in items[0]}
    return summary_result
@torch.inference_mode()
def main():
    setup();validate()
    audit();head=selected();old=locked_head()
    net=original()
    import encode
    idx,q,y,near,ok,es=targets('test')
    assert len(es)==8 and len(idx)==3321
    used,rev=np.unique(idx,return_inverse=True)
    im=np.load(CACHE/'images.npy',mmap_mode='r')
    pref=np.load(CACHE/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    n=len(im)
    vv=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        lang=net.text(input_ids=net.ids,attention_mask=net.attention).pooler_output[3:4]
        scale=net.film_scale(lang);shift=net.film_shift(lang)
        for start in range(0,len(used),96):
            a=used[start:start+96]
            images=np.concatenate([im[a[a<n]],pref[a[a>=n]-n]],axis=0)
            pixels=encode.prep(net,torch.from_numpy(images).cuda().flatten(0,1))
            vis=net.image_proj(net.vision(pixel_values=pixels).pooler_output)
            vv.append((vis*(1+scale)+shift).view(-1,2,512))
        tokens=torch.cat([lang[:,None].expand(len(used),1,-1),torch.cat(vv),torch.zeros_like(vv[0][:1,:1]).expand(len(used),1,-1)],1).float()
    rev=rev.reshape(idx.shape)
    guesses=[];older=[]
    for i in range(0,len(idx),128):
        sl=slice(i,i+128)
        x=features(net,tokens[rev[sl]],torch.tensor(q[idx[sl]],device='cuda'),False)
        guesses.append(branches(head,x))
        older.append(branches(old,x))
    d=details('test')
    ids,x=stale(net,d,tokens,rev)
    test={};validation={}
    val,raw,vi,vf=source('val')
    for key,h,g in [('chain',head,guesses),('parent',old,older)]:
        test[key]=measure(d,np.concatenate(g),ids,branches(h,x.cuda()),key,'test')
        validation[key]=measure(val,branches(h,raw),vi,branches(h,vf),key,'val')
    archived.dump('recovery_review.json',dict(test=test,validation=validation))
    validate()
    print('done')
if __name__=='__main__':main()
