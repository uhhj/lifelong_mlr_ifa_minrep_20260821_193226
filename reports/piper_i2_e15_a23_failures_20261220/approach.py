"""Check orientation along the approach. This is a read-only diagnostic using historical windows."""
from replay import Log, original, profile, torch, np, json, rnd, station, fk
from geometry import get_train
from orientation import rotation_deg

@torch.inference_mode()
def main():
    q,x,starts,marks,stamps=get_train()
    figs=[Log(i)for i in (0,1,5,6,7,8,9)]
    core=original.I2Ready(profile).core
    views=[]
    for y in [70,90,110,130,150,160]:
        ids=[a+np.argmin(abs(x[a:c+1,1]-y))for a,c in zip(starts,marks[:,0])]
        xyz,rot=fk(q[ids,:6])
        view=[]
        face=None
        for a in figs:
            i=int(np.argmin(abs(a.x[:a.close,1]-y)))
            if a is figs[2]:face=fk(a.q[i,:6])[1]
            estimate=np.array(core.predict_window(*a.args(i))[:6])
            sent=np.asarray(a.rows[i]['sent'][:6])
            curr=a.q[i,:6]
            R=fk(curr)[1]
            local=rotation_deg(rot,R)
            nearest=np.linalg.norm(xyz-a.x[i],axis=-1)
            view.append(dict(j46=rnd(np.degrees(curr[[3,5]]),2),gap_degrees=rnd(np.percentile(local,[0,50]),2),
                    nearest_position=rnd(nearest.min(),2),deg_at_nearest=rnd(local[nearest.argmin()],2),
                    sent_delta_j46=rnd(np.degrees((sent-curr)[[3,5]]),3),
                    e15_delta_j46=rnd(np.degrees((estimate-curr)[[3,5]]),3)))
        views.append(dict(y=y,actual=view[:2],m7=view[2],
            j46_percentiles=rnd(np.percentile(np.degrees(q[ids][:,[3,5]]),[0,10,50,90,100],axis=0),2),
            m7_range=rnd(np.percentile([z['j46'] for z in view[2:]],[0,100],axis=0),2)))
    early=[]
    for k,a in enumerate(figs):
        section=np.where((a.x[:a.close,1]>=65)&(a.x[:a.close,1]<=110))[0]
        preds=np.array([core.predict_window(*a.args(int(j)))[:6]for j in section])
        act=np.array([a.rows[int(j)]['sent'][:6]for j in section])
        def stats(delta):
            return dict(n=len(delta),j6_pos=int((delta[:,5]>0).sum()),j46_mean=rnd(np.degrees(delta[:,[3,5]]).mean(0),3))
        early.append(dict(issued=stats(act-a.q[section,:6]),e15=stats(preds-a.q[section,:6]),
                measured_j6_change=rnd(np.degrees(a.q[section[-1],5]-a.q[section[0],5]),2)))
    print(json.dumps(dict(planes=views,early=early),allow_nan=False))
if __name__=='__main__':main()
