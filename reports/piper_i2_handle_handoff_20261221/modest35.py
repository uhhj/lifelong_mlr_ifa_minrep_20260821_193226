"""Reduce the influence of the secondary fit when the original classifier was already confident."""
from stable35 import *
def main():
    init()
    assert not (D/'stable_lock.json').exists()
    t=chosen('pair');a=data('train');v=data('val');d=design(a,t)
    actual=a['features'][a['hold']&(a['rel']==0)]
    speed=np.mean((actual[:,3:15].reshape(-1,4,3)**2).sum(2),axis=1)
    prev=read(D/'stable_board.json')
    assert prev['order'][0]=='pair'
    save('first_stable',prev)
    scores=prev['scores'];hist=prev['training']
    for k,(quantile,weight,reg) in enumerate([(.10,.30,.06),(.25,.5,.16),(.25,.8,.35),(.1,.6,.7),(.25,.9,1.),(.10,1.,1.5)]):
        key='shrink%d'%k
        net=Robust(t,np.quantile(speed,quantile))
        a0,a1=fit(net,d,weight,reg)
        f=D/(key+'.pt')
        torch.jit.script(net.eval()).save(str(f))
        s=robustness(torch.jit.load(str(f)).eval(),v)
        scores[key]=s
        hist.append(dict(k=key,sha=sha(f),prior=weight,reg=reg,quantile=quantile,loss=[a0,a1],params=4))
    order=sorted(scores,key=lambda k:(scores[k]['cost'],k))
    save('stable_board',dict(scores=scores,order=order,training=hist))
    for k in order[:7]:print(k,scores[k]['cost'],scores[k]['mae'],scores[k]['uncertain'],scores[k]['sensitivity'])
    sel=order[0]
    if sel!='pair':
        save('stable_lock',dict(model=sel,sha=sha(D/(sel+'.pt')),parent=read(D/'pair_lock.json')['sha'],validation=sha(D/'stable_board.json'),
          settings=read(D/'lock.json')['model'],utc=stamp(),uses='50 train, 8 validation; anchor-uncertainty analysis motivated by field replay'))
    print('PASS')
if __name__=='__main__':main()