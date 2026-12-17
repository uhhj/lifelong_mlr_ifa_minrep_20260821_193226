"""Check the frozen inputs and build in-memory aligned pairs."""
from jaw import *
@torch.no_grad()
def prepare(net,sp):
    idx,q,y,near,ok,es=targets(sp)
    f=INC/f'I2_{sp}.pt'
    assert sha(f)==read(INC/'export.json')['I2_'+sp]['sha256']
    saved=load(f)
    index=saved['index']
    assert np.array_equal(index.numpy(),np.unique(idx,return_inverse=True)[1].reshape(idx.shape))
    assert np.array_equal(ok,saved['mask'].numpy())
    base=saved['feature'].cuda()
    matrix={}
    for mode in MODES:
        chunks=[]
        for start in range(0,len(y),128):
            ix=slice(start,start+128)
            x=base[index[ix].cuda()]
            st=torch.tensor(q[idx[ix]],device='cuda')
            h=features(net,x,st,mode=='no_width')
            if not start:
                alt=st.clone()
                alt[:,:,6]+=17
                chk=features(net,x,alt,mode=='no_width')
                err=float(abs(h-chk).max())
                assert (err==0)==(mode=='no_width')
            chunks.append(h)
        whole=torch.cat(chunks)
        assert torch.isfinite(whole).all()
        matrix[mode]=whole
    assert torch.equal(matrix['full'][:,512:-56],matrix['no_width'][:,512:-56])
    counts=dict(episodes=len(es),n=len(y),usable=int(ok.sum()),near=int(sum(ok&near)),
        corrected_release_shift=np.percentile([int(o[t]-e[t])for _,e,o in es for t in (1,3)],[0,50,100]).tolist())
    return matrix,torch.tensor(y,device='cuda'),torch.tensor(near,device='cuda'),torch.tensor(ok,device='cuda'),counts

def verify():
    assert sha(INC/'windows.npz')==read(INC/'index.json')['index_sha']
    eps=read(CACHE/'metadata.json')['episodes']
    assert len({e['episode_id']for e in eps})==len(eps)==66
    assert sorted([sum(e['split']==sp for e in eps)for sp in ('train','val','test')])==[8,8,50]
    assert set(e['split']for e in eps)=={'train','val','test'}
def main():
    setup();verify()
    net=original()
    out={}
    for sp in ['train','val']:
        x,y,near,ok,counts=prepare(net,sp)
        print(sp,counts)
        out[sp]=counts
        for mode in MODES:
            probe=Head(x[mode].shape[1]).cuda()
            ids=torch.where(ok)[0][::34][:32]
            opt=torch.optim.AdamW(probe.parameters())
            loss=F.binary_cross_entropy_with_logits(probe(x[mode][ids]),y[ids])
            loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all()for p in probe.parameters())
            opt.step()
            assert all(p.grad is None for p in net.parameters())
            print('smoke',mode,float(loss.detach()))
        torch.save((x,y,near,ok),HERE/f'{sp}_private.pt')
    write('checked.json',dict(base=PIN,windows=sha(INC/'windows.npz'),splits=out,smoke=True,
           ablated_width_perturbation_max=0))
if __name__=='__main__':main()
