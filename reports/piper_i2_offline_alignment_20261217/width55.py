"""Matched opening intervention on previously seen held-out approaches."""
from aligned_eval import *
def intervention(k,mem,params,eng):
    key=str(k)
    m=marks[k]
    ix,q,v=inputs(key)
    q[:,6]=55.
    ds=mem.infer(q,v,params)
    found=[]
    for candidate in (False,True):
        eng.reset()
        hits=[]
        for j,(i,offsets,stack,st,plan) in enumerate(stream(key)):
            # Evaluate only windows starting no later than the annotated onset.
            if i>m['close']:break
            st=st.copy()
            st[:,6]=55.
            if candidate:
                front=eng.eval(stack.copy(),st,False)
                back=eng.eval(stack.copy(),st,True)
                _,jaw=fuse(ds[j],front,back)
            else:
                _,jaw,_=eng.old(stack.copy(),st)
            eng.consume(jaw)
            hits.extend((i+np.flatnonzero(np.isin(jaw,[1,2]))-m['close']).tolist())
        found.append(hits[0] if hits else None)
    return found
if __name__=='__main__':
    params=rd(root/'aligned_selection.json')['params']
    e=Engine()
    mem=Memory()
    rows=[intervention(k,mem,params,e) for k,m in enumerate(marks) if m['split']=='test']
    save('width55.json',rows)
    print(rows)
