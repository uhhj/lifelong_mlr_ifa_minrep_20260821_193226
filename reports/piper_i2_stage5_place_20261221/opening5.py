"""Independent depth-prior check. Fit on the 50 training labels only.
The grip-time external image is in the original 192 x 144 observation coordinate system."""
from release5 import *
def edge(frame):
    v=np.asarray(frame,float).mean(2)
    # Sample three neighboring stripes in the unoccluded part of the opening.
    z=v[11:50,79:94].reshape(39,3,5).mean(2)
    d=z[:-2]-z[2:]
    def position(y,at):
        p=np.exp((y-y.max(0))/4.)
        return np.median((p*np.arange(at,at+len(y))[:,None]).sum(0)/p.sum(0))
    top=position(d[3:13],15)
    y=np.arange(31.,47.)
    a=position(d[19:35]-.70*(y[:,None]-31.),31)
    # Bright portion before the front panel. Continuous center with no fitted cut.
    peak=position(z[20:36],31)
    return np.array([a-top,a,peak-top,peak])
def sample(sp):
    a=banks();b=bank(sp)
    q=[];v=[]
    if sp=='train':
        for i,(h,o,k,t,l,c,r,end)in enumerate(b['landmarks']):
            q.append(b['ctx'][i,1]);v.append(edge(a['images'][k,0].transpose(1,2,0)))
    else:
        z=prefix(sp)
        for e,ix in enumerate(episodes(b)):
            row={k:r[ix]for k,r in z.items()}
            h,p=anchors(row)
            q.append(b['pos'][ix[h],1]);v.append(edge(a['images'][b['j'][ix[p]],0].transpose(1,2,0)))
    return np.c_[q,v],b['reference'][:,1]
def train(x,y,cols,reg):
    m=x[:,cols].mean(0);s=np.sqrt(x[:,cols].var(0)+.25)
    u=(x[:,cols]-m)/s;bias=np.median(y)
    return dict(coef=np.linalg.solve(u.T@u+reg*np.eye(len(cols)),u.T@(y-bias)),bias=bias,mu=m,sd=s,cols=cols,reg=reg)
def apply(a,x):
    return a['bias']+(x[:,a['cols']]-a['mu'])/a['sd']@a['coef']
def main():
    init();x,y=sample('train');assert len(y)==50
    scores=[]
    for k in [[1],[2],[3],[4],[0,1],[0,2],[0,3],[0,4],[0,1,3],[0,2,4]]:
        for reg in [2.,10.,25.]:
            cv=[]
            for j in range(len(x)):
                h=np.arange(len(x))!=j
                v=train(x[h],y[h],k,reg);cv.append(apply(v,x[[j]])[0]-y[j])
            scores.append(dict(train(x,y,k,reg),mae=np.mean(np.abs(cv))))
    scores.sort(key=lambda q:q['mae'])
    ref=get('center');a=scores[0]
    v=next(v for v in scores if len(v['cols'])==1)
    t={'arm':ref['board'][0]['mae'],'vision':v['mae'],'best':a['mae']}
    emit('TRAIN',t,a['cols'])
    out('eye_train',dict(cv=t,best=a,vision=v,all=scores,split=get('audit')['split']))
    test={}
    for sp in ['val','test']:
        z,u=sample(sp);hand=predict(ref['fit'],np.c_[z[:,0],z[:,0]])[:,1]
        terms={k:float(np.mean(abs(r-u)))for k,r in dict(static=np.median(y),arm=hand,vision=apply(v,z),best=apply(a,z)).items()}
        test[sp]=terms;emit(sp,terms)
    h=[]
    for i in range(3):
        b=cached(i);k,j=anchors(b)
        hand=pose(b['q'][[k],:6])[0,1]
        z=np.r_[hand,edge(b['scene'][j,0])][None]
        h.append(dict(arm=field_data(b)['goal'][0,1],eye=apply(v,z)[0],both=apply(a,z)[0],gap=z[0,1]))
    emit(h)
    out('eye',dict(train=t,results=test,field=h))
if __name__=='__main__':main()
