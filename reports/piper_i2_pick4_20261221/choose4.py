"""Validate selection without reading any test episode or field sample."""
from context4 import *
def choose():
    seed(5401,False);audit()
    assert not (D/'selected.json').exists()
    candidates={}
    for r in ['validation','context_val']:
        val=readj(r)
        assert val['split']=='val'
        candidates.update(val['candidates'])
    best=max(candidates,key=lambda j:candidates[j]['score'])
    d,a=bank('val')
    m=getmodel(best)
    v=sweep(m,cues(d),a)
    assert math.isclose(score(v),candidates[best]['score'],abs_tol=.00001)
    assert sha(D/(best+'.pt'))==candidates[best]['sha']
    doc=dict(selected=best,selection='validation only',sha=candidates[best]['sha'],validation_score=score(v),
       splits=readj('audit')['split'],prefix=readj('audit')['frozen'],projection=readj('projection')['sha'],
       candidates=len(candidates),settings=readj('audit')['settings'],
       ranking=sorted([(k,row['score']) for k,row in candidates.items()],key=lambda x:-x[1]),
       sources={p.name:sha(p)for p in sorted(D.glob('*.py'))})
    save('selected',doc)
    log('selected',best,doc['sha'])
def checktest():
    seed(5319,False)
    s=readj('selected')
    assert sha(D/(s['selected']+'.pt'))==s['sha']
    d,a=bank('test');comparisons={}
    for k in ['clone_1400','return_2100',s['selected']]:
        m=getmodel(k);data=cues(d)if isinstance(m,Context)else d
        results=sweep(m,data,a)
        comparisons[k]=results
        log(report_one(k,results))
    save('test_readout',dict(name=s['selected'],test_hash=readj('bank_test')['sha'],baseline=accuracy(d,a,dict(axes=d['base'],code=d['goal'])),models=comparisons))
if __name__=='__main__':
    if sys.argv[1]=='choose':choose()
    elif sys.argv[1]=='test':checktest()
