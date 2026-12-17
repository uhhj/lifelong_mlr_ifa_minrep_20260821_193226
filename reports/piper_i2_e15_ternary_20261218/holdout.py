"""Independent episode holdout after model selection."""
from ternary import *
@torch.inference_mode()
def main():
    setup()
    check();head=locked()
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
    guesses=[]
    for i in range(0,len(idx),128):
        sl=slice(i,i+128)
        x=features(net,tokens[rev[sl]],torch.tensor(q[idx[sl]],device='cuda'),False)
        guesses.append(infer(head,x).argmax(1).cpu().numpy())
    ds=labels('test')
    result=dict(split=ds[-1],metrics=evaluate(np.concatenate(guesses),ds))
    assert sha(CP)==PIN
    save('holdout.json',result)
    print(result)
if __name__=='__main__':main()
