"""Compare feature overlap between natural and synthesized events."""
from origin import *
from transition_bank import post_bank,post_z,POST
from baseline import cached,frozen
from collections import defaultdict
def run():
    begin(False)
    net=source_model('cpu').policy_head
    print('layers',net)
    for sp in ['train','val']:
        b=post_bank(sp)
        st=numpy(b['stage'])
        ty=numpy(b['typ'])
        h=numpy(b['h'])
        q=h[:,-1,:6].astype(float);w=h[:,-1,6]
        x=fk(q)[0]
        base=post_z(sp,'recent').numpy()
        print('z rms',np.sqrt(np.mean(base**2)), np.std(base,axis=0).mean())
        def tab(key,mask):
            if mask.any():
                a=np.c_[x[mask],w[mask],np.degrees(q[mask,5])]
                print(key,len(a),rnd(np.percentile(a,[10,50,90],0),1))
        tab('low late',(ty<=2)&(st==LATE)&(w<6.2))
        tab('empty',ty==3)
        tab('augmented',ty==5)
        tab('release',ty==POST)
        tab('normal',(ty<=2)&(st==PULL))
        if sp=='train':
            sub=base[:len(b['q'])]
            u,_,vh=np.linalg.svd(net.share[0].weight.detach().numpy().astype(float),full_matrices=False)
            print('singular',rnd(np.percentile(_,[0,1,5,25,50,95,100])))
            print('min_rms',rnd(np.percentile(np.sqrt(((sub@vh[-40:].T)**2).mean(0)),[10,50,90])))
    b=frozen(3)
    q=numpy(b['q'])
    print('field',q.shape,rnd(q[190,-1],5))
    loc=fk(q[:,-1,:6].astype(float))[0]
    print('range',rnd(np.c_[np.arange(141,191),loc[141:191],q[141:191,-1,6]*1.e3][[0,10,20,30,40,47,48,49]],3))
    print('PASS')
if __name__=='__main__':run()
