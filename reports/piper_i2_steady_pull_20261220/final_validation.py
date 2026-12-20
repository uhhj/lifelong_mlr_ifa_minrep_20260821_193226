"""Rescore with identical held-out observations. Recheck matmul precision separately."""
from actuation_fit import *
def run(names):
    init()
    orig=decoder().policy_head
    data=Actuation(Samples('val',orig),'val',orig)
    data.preserve(orig)
    result={};ranks={}
    for mathmode in ['fp32','training']:
        if mathmode=='training':inc.seed(42)
        assert torch.backends.cuda.matmul.allow_tf32==(mathmode=='training')
        scores={}
        for x in ['steady',*names]:
            head=copy.deepcopy(orig)
            if x!='steady':head.load_state_dict(candidate(x)['model'])
            a,b,n=assess2(head,data)
            scores[x]=dict(score=n,extra=b,metrics=brief(a))
            print(mathmode,x,round(n,6),flush=True)
        result[mathmode]=scores
        ranks[mathmode]=sorted(scores,key=lambda k:scores[k]['score'])
    assert unchanged()
    if 'actuation'in names:
        best=min(a['score']for a in read(D/'actuation.json')['alternatives'].values())
        assert abs(result['training']['actuation']['score']-best)<1.e-5
    assert ranks['training'][0]==ranks['fp32'][0]
    save('final_validation.json',dict(sources=names,metrics=result,ranking=ranks,
            function=sha(D/'actuation_fit.py'),when=clock()))
    print('PASS',flush=True)
if __name__=='__main__':run(sys.argv[1:])
