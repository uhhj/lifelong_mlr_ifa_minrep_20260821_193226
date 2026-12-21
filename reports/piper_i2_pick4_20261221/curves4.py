"""Generate PRIVATE statistical curves for the interactive viewer. Never upload this output."""
from field4 import *
def curves():
    seed(443,False);m=final_model()
    paired=readj('paired4')['records']
    for i,d,b in samples():
        state=readj('locked_evidence')
        z=load(D/('fourth_%d.pt'%i))
        r={k:array(v)for k,v in z.items()}
        pre=dict(axes=d['base'],code=d['goal'])
        q=pose(array(b['q'])[:,:6]);t=array(b['seconds'])
        goal=d['x'][0,12:14]if i!=5 else pose(array(b['meas'])[:,:6])[360,:2]
        axes_0=pose(d['base']);axes_1=pose(r['axes'])
        y=arm_projection(b,d,pre)[0];p=pose(y[:,:6]);s=pose(r['sent'][:,:6])
        g=radius(q[:,:2]-goal)
        def gain(x):return g-radius(x[:,:2]-goal)
        forced=MM[infer(m,d,forced=455)['code']]if i==2 else MM[r['code']]
        data=np.c_[t,MM[d['goal']],MM[r['code']],array(b['meas'])[:,6],forced,
            gain(axes_0),gain(axes_1),gain(p),gain(s),axes_0[:,2]-q[:,2],axes_1[:,2]-q[:,2],p[:,2]-q[:,2],s[:,2]-q[:,2],
            array(b['recorded'])[:,6],d['active'].astype(int)]
        n,cols=data.shape
        assert n==paired[i]['n'] and cols==15
        tab=np.rint(data*1000.).astype(int)
        for j in [1,2,4,13,14]:tab[:,j]//=1000
        save('private_plot'+str(i),dict(rows=tab,episode=i+1,selected=state['selected']))
        log(i+1,n)
if __name__=='__main__':curves()
