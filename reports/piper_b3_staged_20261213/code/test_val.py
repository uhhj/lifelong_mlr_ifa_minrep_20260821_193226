from eval_staged import *
from field_staged import field_data
import time
ds=tr.Dataset("J")
f=model(ds,False)
p=model(ds)
at=time.time()
data=prep(episodes(ds,"val"),f,p)
print('prep',time.time()-at)
for g,epoch in [('J35',35),('P10',10),('base',0)]:
    rr=evaluate(data,ds,p,g,epoch)
    print(g, time.time()-at, json.dumps(rr['summary']),flush=True)
    assert rr["summary"]["drift32_n"]>0
print("ok")
