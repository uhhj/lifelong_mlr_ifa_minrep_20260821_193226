import numpy as np,json
z=np.load("local_results.npz")
t=z["t3"];q=z["q3"]
data={}
for e in [1,2,3,5,7,10,15,20,30,40,50,70,100]:
 w=z[f'e{e}_3w'];g=z[f'e{e}_3g']
 def event(j,goal):
    k=int(np.flatnonzero(g[j:]==goal)[0])+j
    return [k,round(float(t[k]-t[j]),3),round(float(q[k,6]),2)]
 j=int(np.flatnonzero(g==5)[0])
 k=next(k for k in range(100,144)if (g[k:144]==5).all())
 v=z[f'e{e}_3']
 data[e]=dict(first_s=round(float(t[j]-t[126]),3),steady_s=round(float(t[k]-t[126]),3),
    handle=event(210,55),cube=event(474,55),precontact_out=int((v[126:144,1]<0).sum()),
    while_pushing=[round(float(v[k:k+15,1].mean()),2)for k in range(555,615,15)])
print(json.dumps(data))
