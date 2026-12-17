"""Independent episode holdout after model selection."""
from head import *
@torch.inference_mode()
def main():
    setup()
    verify();head=locked_head();old=locked()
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
        older.append(infer(old,x).cpu().numpy())
    d=details('test')
    ids,x=stale(net,d,tokens,rev)
    def repeat(p):return np.repeat(p[:,None],3,axis=1)
    result=dict(episodes=len(es),windows=len(idx),valid=int(ok.sum()),
        new=evaluate_head(np.concatenate(guesses),d,ids,branches(head,x.cuda())),
        old=evaluate_head(repeat(np.concatenate(older)),d,ids,repeat(infer(old,x.cuda()).cpu().numpy())))
    assert sha(CP)==PIN
    save('holdout.json',result)
    print(result)
if __name__=='__main__':main()
