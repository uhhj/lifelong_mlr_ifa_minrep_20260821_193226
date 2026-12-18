"""How much does the previous target affect the final open/closed choice?"""
from archived import *
sys.path.insert(0,str(CHAIN))
from chain_utils import audit,setup,selected,locked_head,branches,source,torch

def summary(v):
    raw=v.argmax(-1)
    opened=np.where(raw==0,False,np.where(raw==2,True,np.array([False,False,True])))
    n=len(v)
    hist=np.bincount((opened* [4,2,1]).sum(1).astype(int),minlength=8)
    assert sum(hist)==n
    return dict(n=n,binary_table=hist.tolist(),invariant=int(hist[0]+hist[-1]),
        absolute_close_signature=int(np.all(raw==[1,1,0],1).sum()),
        absolute_open_signature=int(np.all(raw==[2,2,1],1).sum()),
        hold_all=int(np.all(raw==[1,1,1],1).sum()),
        same_class=int(np.all(raw==raw[:,:1],1).sum()))

def masks(i,rows,cmd):
    events=boundaries(cmd)
    pre=np.arange(len(cmd))<events[0]
    out={'approach':pre}
    if i>=3:
        for name,(c,j,b) in profile(events).items():
            key='handle' if name=='handle'else 'cube'
            rise=rows[i][key]['rise']
            out[name+'_lag']=(np.arange(len(cmd))>=j)&(np.arange(len(cmd))<j+rise)
            out[name+'_after']=(np.arange(len(cmd))>=j+rise)&(np.arange(len(cmd))<min(b,j+45))
    return out
def field():
    z=np.load(CHAIN/'field_private.npz')
    table=read(CHAIN/'comparison.json')
    result={}
    for mode in ['new','chain']:
        obj={}
        for i,r in enumerate(table[mode]):
            cmd=z[f'g{i}']
            v=z[f'{mode}{i}']
            history=goals(r)
            raw=v.argmax(-1)
            prior=np.r_[55,history[:-1]]
            code=np.where(prior==5,0,np.where(prior==30,1,2))
            h=raw[np.arange(len(v)),code]
            assert np.array_equal((h==2)|((h==1)&(prior==55)),history==55)
            choices=masks(i,table[mode],cmd)
            choices['all']=np.ones(len(cmd),bool)
            for k,sel in choices.items():
                obj.setdefault(k,[]).append(v[sel])
        result[mode]={k:summary(np.concatenate(rows))for k,rows in obj.items()}
    return result
@torch.inference_mode()
def main():
    validate();setup();audit()
    x={'field':field()}
    for sp in ['train','val']:
        d,features,ids,stale=source(sp)
        x[sp]={}
        for name,head in [('chain',selected()),('new',locked_head())]:
            allp=branches(head,features);frozen=branches(head,stale)
            x[sp][name]=dict(all=summary(allp[d['ok']]),
                 steady=summary(allp[d['ok']&(d['last']==d['goal'])]),
                 frozen_after_open=summary(frozen[(d['goal'][ids]==2)&d['ok'][ids]]))
    dump('history.json',x)
    print('done')
if __name__=='__main__':main()
