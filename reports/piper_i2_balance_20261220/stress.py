"""Sensitivity to historical response calibration, after model lock.
Remove three out of the fifteen fitting traces at a time and re-fit both sensor kernels.
Each held-out index is omitted once. This is a robustness check, not a success rate.
"""
from origin import *
from field import *
import field
from kinetic_input import embed
field.inputs=embed
def counts(arr):
    a=indicators(np.vstack(arr))
    return {k:a[k]for k in ['n','down','up','side','out','straight','push','mean','absolute','min','max']}
@torch.inference_mode()
def inspect():
    begin()
    lock=result('locked')
    name=lock['choice']
    records=[Record(i,p['windows'])for i,p in enumerate(val('aligned_series_private')['profiles'])]
    hist=samples('train')
    assert len(hist)==15
    ctrl=Predict()
    results=[]
    cache={'aligned':[r.use('aligned')for r in records],
           'candidate':[load(DEST/f'{name}_{i}_private.pt')for i in range(6)]}
    for j in range(5):
        subset=[row for i,row in enumerate(hist)if i%5!=j]
        w,summary=kernel(subset)
        assert len(subset)==12
        study=dict(fold=j,response=summary)
        for tag in ['aligned','candidate']:
            ctrl.set(weights(name if tag=='candidate'else tag))
            hold=[];cmd=[];m7=[]
            for i,r in enumerate(records):
                x=roll(ctrl,r,cache[tag][i],w,'gripped',6)
                assert x['ok'].all()
                if i<5:
                    hold.append(x['measured']);cmd.append(x['command'])
                else:m7.append(x['measured'])
                if i==3:
                    e=roll(ctrl,r,cache[tag][i],w,'slip',6)
                    assert e['ok'].all()
            study[tag]=dict(hold=counts(hold),command=counts(cmd),m7=counts(m7),empty=counts([e['measured']]),
                braking=counts([e['command']]),fifth=counts(hold[-1:]))
        results.append(study)
        print(j,[[t['hold']['down'],t['hold']['up'],t['hold']['out'],t['braking']['push'],t['empty']['out']]for t in [study['aligned'],study['candidate']]],flush=True)
    assert verify()
    write(name+'_stress',dict(name=name,results=results,locked=sha(DEST/'locked.json'),source=sha(Path(__file__)),
       station_ok=True,at=clock()))
    print('PASS SENSITIVITY')
if __name__=='__main__':inspect()
