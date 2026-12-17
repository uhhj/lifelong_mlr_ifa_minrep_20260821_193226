import numpy as np,json
z=np.load("widths_private.npz")
def trial(e,i):
 w=z[f'w{e}_{i}'];q=z[f'q{i}'][:len(w)].astype(np.float32).astype(float)
 d=w-q
 t=z[f't{i}']
 k1,r1,k2,r2=(np.flatnonzero(np.diff(z[f'g{i}']))+1)[:4]
 def scan(k):
    fw=z[f'f{e}_{i}_{k}'];a=d[k:k+45];f=fw-q[k]
    def window(step):
        u=np.flatnonzero(q[k:k+45]-q[k]>=step)
        n=int(u[0]) if len(u)else 45
        return [n,round(float(a[:n].max()),3) if n else None,round(float(f[:n].max()),3) if n else None]
    return [window(s) for s in (.25,.5,1.,2.)]
 return [scan(r1),scan(r2)]
print(json.dumps({str(e):[trial(e,i)for i in range(3,8)]for e in (7,15)}))
