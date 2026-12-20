"""Use the exact GMM mode and decode the learned chart at each observed posture."""
from replay_current import *
from arm_axes import turn,AXES
import replay_rail as rep
native=rep.readout
raw_features=rep.features
def readout(head,z,a):
    result=native(head,z,a)
    if hasattr(head,'chart_mode'):
        q=numpy(a['q'])[:,:6].astype(float)
        inc=numpy(result['p'])[:,:6]-q
        d=turn(q,inc,head.chart_mode)
        assert np.max(abs(np.linalg.norm(d,axis=1)-np.linalg.norm(inc,axis=1)))<1.e-9
        result['p'][:,:6]=torch.tensor(q+d)
    return result
def evaluate(names):
    for name in names:
        ck=rep.checkpoint(name)
        mode=ck['mode']
        enc,chart=AXES[mode]
        old=rep.readout
        def active(head,z,a):
            if torch.equal(head.mean_layer.weight.cpu(),ck['model']['mean_layer.weight']):
                head.chart_mode=chart
            return readout(head,z,a)
        rep.readout=active
        rep.features=lambda i,m,b:raw_features(i,AXES[m][0],b)
        rep.replay([name])
        rep.readout=old
if __name__=='__main__':evaluate(sys.argv[1:])
