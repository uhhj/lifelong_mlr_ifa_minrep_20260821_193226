"""Recompute joint-only distributional fit independently of the unused analog jaw."""
from windows import *
@torch.inference_mode()
def audit():
    setup()
    result={}
    sel=read(OUT/'selection2.json')
    net=decoder()
    for split in ('val','test'):
        if split=='val':
            feats,ix,labels,mask,tags,_=inc.data('val')
        else:
            test=load(OUT/'heldout_inputs.pt')
            feats=test['feature'].cuda()
            ix=test['index'].cuda()
            labels=test['actions'].cuda()
            mask=test['mask'].cuda()
            tags=torch.full((len(ix),),3,dtype=torch.long,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=torch.cat([net.temporal_transformer(feats[ids].flatten(1,2))[:,-4].float()for ids in ix.split(128)])
        both={}
        for tag in ['original','selected']:
            h=copy.deepcopy(net.policy_head)
            if tag=='selected':h.load_state_dict(load(OUT/(sel['selected']+'_best.pt'))['model'])
            mu,sd,l=[torch.cat(x)for x in zip(*(h.forward_fn(b)for b in z.split(128)))]
            six=inc.nll((mu,sd,l),labels,torch.zeros_like(mask))
            seven=inc.nll((mu,sd,l),labels,mask)
            assert torch.isfinite(six).all() and torch.isfinite(seven).all()
            by={}
            for i,name in enumerate(inc.TASK_NAMES):
                ok=tags==i
                if not ok.any():continue
                def stat(t):
                    f=t[ok]
                    return dict(mean=f.mean().item(),median=f.median().item(),p95=f.quantile(.95).item())
                by[name]=dict(n=int(ok.sum()),six=stat(six),seven=stat(seven))
                if split=='val':
                    key='old'if tag=='original'else 'new'
                    assert abs(seven[ok].mean().item()-read(OUT/'transfer.json')[key]['previous'][name]['nll'])<.001
            both[tag]=by
        result[split]=both
        print(split,both,flush=True)
    save('distribution.json',result)
if __name__=='__main__':audit()
