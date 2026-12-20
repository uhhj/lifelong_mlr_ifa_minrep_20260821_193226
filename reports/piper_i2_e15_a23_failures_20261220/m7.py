"""Compare M7 with archived E15 observations and preceding dispatched targets.
Validate the replay implementation on the M7 reference first. Never simulate position feedback.
"""
from replay import Log, catalog, torch, np, json, rnd, fk, describe

@torch.inference_mode()
def main():
    from i2_m7 import M7Predictor
    model=M7Predictor(catalog()['I2-Drawer-J35-E03-M7-5-30-20261217'])
    out=[]
    for n in (5,0,1):
        a=Log(n)
        model.reset_history()
        pred=[]
        ref=[]
        mode=[]
        for i in range(a.close+1):
            px,q,ts,seq=a.args(i)
            previous=a.rows[i-1] if i else None
            q.update(previous_sent=previous['sent'] if previous else a.rows[i]['q'],
                     previous_stamp=previous['stamp'] if previous else None)
            pred.append(model.predict_window(px,q,ts,seq))
            assert model.trace['ready']
            mode.append(model.trace['offset'])
            ref.append(a.rows[i]['p'])
        pred=np.array(pred)[:,:6]
        ref=np.array(ref)[:,:6]
        if n==5:
            out.append(dict(length=len(pred),max_rad=rnd(abs(pred-ref).max(),9),
                discrepancies=int((np.max(abs(pred-ref),1)>1.e-5).sum()),
                offset_disagreements=sum(model_offset!=z['i1_plan']['offset'] for model_offset,z in zip(mode,a.rows))))
            continue
        q=a.q[:len(pred),:6]
        def compare(z):
            delta=fk(z)[0]-a.x[:len(z)]
            j6=np.degrees(z[:,5]-q[:,5])
            sel=(a.x[:len(z),1]>=65)&(a.x[:len(z),1]<=110)
            i,j=[(92,103),(87,99)][n]
            early=(a.x[:i,1]>=130)
            return dict(early_steps=int(sel.sum()),mean_j6_deg=rnd(np.mean(j6[sel])),j6_positive=int((j6[sel]>0).sum()),
                        approach=describe(delta[:i][early]),turn=describe(delta[i:j]))
        out.append(dict(log=n,e15=compare(ref),m7_given_history=compare(pred)))
    print(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
