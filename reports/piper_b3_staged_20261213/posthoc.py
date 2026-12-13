"""Post-selection diagnostic on a fixed field archive. No reselection or tuning."""
from field_staged import *

assert read(D/'verified.json')['verified']
lock=read(D/'scores/locked.json')
ds=tr.Dataset('J')
f=model(ds,False)
p=model(ds,True)
d=prep(field_data(ds)[:1],f,p,field=True)
log={}
for g in GROUPS:
    out=[]
    for epoch in range(5,51,5):
        r=field_eval(d,ds,p,g,epoch)[0]
        if epoch==lock['selected'][g]['epoch']:
            assert r==read(D/'scores/field.json')['results'][g][0]
        out.append(dict(epoch=epoch,first=r['first'],reopen=r['reopen'],after=r['compared'],
                        late=r['late'],handoff=r['transfer']['jump_mm']))
    log[g]=out
print(json.dumps(dict(log=log,at=T.stamp())))
