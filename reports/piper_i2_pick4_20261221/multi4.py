"""Results of each validation-selected round. The last comparison reuses test after diagnosis."""
from evidence4 import *
def final_model():
    s=readj('locked_evidence');name=s['selected']
    assert sha(D/(name+'.pt'))==s['sha']
    return evidence_model(name)
def samples():
    r=readj('records')['records'];cp=load(D/'compression.pt')
    assert readj('projection')['sha']==sha(D/'compression.pt')
    for i in range(6):
        assert r[i]['sha']==sha(D/('record%d.pt'%i))
        yield i,cues(get(i,cp)),rawdata(i)
def switches(code):
    return [[int(k),int([5,30,55][code[k]])]for k in [0,*changes(code)]]
def results():
    seed(47,False)
    name=readj('locked_evidence')['selected']
    names=['clone_1400','return_2100',readj('selected')['selected'],readj('locked4')['selected'],readj('locked_resume')['selected'],name]
    v={};trials=[]
    for sp in ['val','test']:
        d,a=bank(sp)
        v[sp]=dict(baseline=accuracy(d,a,dict(axes=d['base'],code=d['goal'])),models={})
        for k in names:
            m=evidence_model(k)if k==name else getmodel(k);dt=cues(d)if isinstance(m,Context)else d
            u=sweep(m,dt,a);u['probe']=challenge(m,cues(d),a);u['skip']=check_skip(m,dt,a)
            if k in (name,readj("locked_resume")["selected"]):u["conflict"]=assess(m,dt,a)
            v[sp]['models'][k]=u
            if k==name:log(sp,report_one(k,u),u['probe'],u['skip'])
    for i,d,b in samples():
        trial=dict(record=i+1,baseline=switches(d['goal']),models={})
        for k in names:
            m=evidence_model(k)if k==name else getmodel(k);dt=d if isinstance(m,Context)else dict(d,x=d['x'][:,:88])
            r=infer(m,dt)
            trial['models'][k]=switches(r['code'])
            if i==2:trial.setdefault('forced',{})[k]=switches(infer(m,dt,455)['code'])
        trials.append(trial);log(i+1,trial['models'][name])
    save('test_all',v);save('events_all',trials)
if __name__=='__main__':results()
