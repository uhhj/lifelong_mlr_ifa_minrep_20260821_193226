"""Rescore with identical held-out observations. Recheck matmul precision separately."""
from response_fit import *
def run(names):
    init()
    orig=decoder().policy_head
    data=Response(Samples('val',orig),'val',orig)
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
    if 'centered'in names:
        best=min(a['score']for a in read(D/'centered.json')['alternatives'].values())
        assert abs(result['training']['centered']['score']-best)<1.e-5
    if 'response'in names:
        best=min(a['score']for a in read(D/'response.json')['alternatives'].values())
        assert abs(result['training']['response']['score']-best)<1.e-5
    assert ranks['training'][0]==ranks['fp32'][0]
    save('centered_validation.json',dict(sources=names,metrics=result,ranking=ranks,
            function=sha(D/'response_fit.py'),when=clock()))
    print('PASS',flush=True)
if __name__=='__main__':run(sys.argv[1:])
