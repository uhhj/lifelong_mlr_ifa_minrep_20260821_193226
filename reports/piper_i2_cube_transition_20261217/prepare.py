from inputs import *
idx=[]
uv=[]
ws=[]
owner=[]
for k,m in enumerate(marks):
    ix=windows(m)
    assert np.all(ix>=m['start']+7)
    idx.extend(ix)
    owner.extend([k]*len(ix))
    uv.append(demo(m))
    for j in ix:
        ws.append(wrist(images[j,1]))
    if k%10==0:print(k,len(idx))
assert len(set(idx))==len(idx)
np.savez(root/'prepared.npz',idx=idx,owner=owner,uv=uv,ws=ws)
for k in (1,2,3):
    t,q,p,a,h,ids=field_obs(k)
    stacks=np.array([rgb(files[k],h[j])for j in ids])
    centers=np.nanmedian([top(v[0]) for v in stacks[0]],axis=0)
    np.savez(root/f'field{k+1}.npz',ids=ids,stacks=stacks,uv=centers,t=t,q=q,p=p,
             st=np.array([h[j]['plan']['state_rows'] for j in ids],np.float32))
    print('field',k+1,len(ids),centers)
print('done')
