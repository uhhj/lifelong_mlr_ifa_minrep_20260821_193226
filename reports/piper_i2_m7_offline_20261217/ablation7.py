"""Post-selection reference-only diagnostic. Never considered for selection."""
from regular import *
if __name__=='__main__':
    ref=np.load(D/'ref7.npz')['ref']
    v=rd(D/'fit7.json')['chosen']['rate']
    net=restored('meas')
    check=dict(test=evaluate7(net,ref,'test',1.,v),runs=[])
    for k in range(1,10):
        z=dict(np.load(D/f'field_{k}.npz'))
        raw=pairedmix(z,net,1.,v,ref)
        check['runs'].append(dict(paired=score(z,raw),sim=roll(net,z,.26,1.,v,ref)))
    put('reference_only.json',check)
    print(check['test'],flush=True)
