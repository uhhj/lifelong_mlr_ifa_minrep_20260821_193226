from common import *
all_ix=[windows(m) for m in marks]
assert len(set(sum([list(ix) for ix in all_ix],[])))==sum(map(len,all_ix))
if not (root/'raw.npy').exists():
    out=np.zeros((len(state),len(vec(images[0]))),'f')
    for n,(m,ix) in enumerate(zip(marks,all_ix)):
        for i in np.unique(np.r_[ix,ix-3]):
            out[i]=vec(images[i])
        if n%10==0: print(n,len(ix))
    np.save(root/'raw.npy',out)
for k,f in enumerate(files):
    ids,t,q,p,a,h=fields(f)
    out=[]
    for i in ids:
        r=rgb(f,h[i])
        out.append(feature(vec(r[-1]),vec(r[-4])))
    np.savez(root/f'field{k}.npz',v=out,ids=ids,state=q[ids],time=t[ids])
    print('field',k,ids)
print('done')
