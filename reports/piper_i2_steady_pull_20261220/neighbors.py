"""Nearest natural observations for failure analysis. Do not fit on query episodes."""
from audit_pull import *
from features import *
@torch.inference_mode()
def neighbors():
    init()
    bank=source('train')
    d=concatenate(bank)
    xsel=np.where(d['valid']&d['ok'])[0]
    past=F.normalize(d['z'][xsel].cuda(),dim=-1)
    old=read(D/'selected_comparison_private.json')['profiles']
    stats={}
    for j in range(6):
        a=cache('baseline',j)
        similarity=F.normalize(a['z'].cuda(),dim=-1)@past.T
        score,ix=similarity.topk(5,1)
        idx=xsel[numpy(ix)]
        phases=d['stage'][idx]
        one={}
        for k,(l,h) in old[j]['windows'].items():
            if k not in ('gripped','opening20','opening50','slip','closing'):continue
            for position,p,q in [('all',l,h),('first',l,min(l+10,h)),('last',max(l,h-10),h)]:
                votes=phases[p:q]
                best=idx[p:q,0]
                top=d['group'][best]
                top_src=int(np.bincount(top).argmax())
                one[k+'_'+position]=dict(n=q-p,closest=np.bincount(votes[:,0],minlength=6),
                     votes=np.bincount(votes.ravel(),minlength=6),
                     cosine=rnd(score[p:q,0].mean().item()),source=top_src,frequency=int((top==top_src).sum()),
                     width=rnd(np.median(d['q'][best,6])),
                     time_index=rnd(np.median(d['rel'][best,0])),
                     nearest_y=rnd(np.median(fk(d['q'][best,:6])[0][:,1])))
        stats[str(j)]=one
    save('nearest_verified.json',dict(lookup=stats,bank_size=len(past),unchanged=unchanged()))
    print('PASS',stats['3']['slip_all'],stats['3']['opening50_all'],flush=True)
if __name__=='__main__':neighbors()
