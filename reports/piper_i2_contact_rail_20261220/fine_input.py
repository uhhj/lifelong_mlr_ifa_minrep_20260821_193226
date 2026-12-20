"""Smooth low-aperture conditioning. No threshold, switch or additional actuator signal."""
from scaled_input import *
import scaled_input as initial
POWER={'curve':(2.,3.5),'focus':(3.,3.5),'lowrange':(4.,4.6),'profile':(3.,6.)}
def calibration():
    b=load_bank('train')
    take=b['typ']==EMPTY_REAL
    s=float(np.median(numpy(b['h'][take,-1,6])))
    return dict(opening=s,examples=int(take.sum()),modes=POWER)
def coordinate(w,power,gain,scale):
    # Dimensionless normalization referenced only to old low-load samples.
    # Use a smooth logarithm so the location at zero remains finite.
    r=scale*scale
    return w*.001-gain*torch.log1p((2*r/(w.square()+r)).pow(power))

class Fine(Encode):
    def __init__(self,net):
        super().__init__(net)
        self.scale=calibration()['opening']
    def tokens(self,q,vis,spec):
        v=q.clone()
        v[:,:,6]=coordinate(q[:,:,6],*spec,self.scale)
        return super().tokens(torch.cat([q[:,:,:6],v[:,:,6:]*1000.],-1),vis,MODES['original'])

@torch.inference_mode()
def main():
    prep()
    net=model()
    enc=Fine(net)
    # Set only the current process's offline encoder specification.
    initial.MODES.update(POWER)
    for sp in ('val','train'):build(enc,sp,POWER)
    scores=evidence(POWER)
    assert clean()
    save('fine',dict(parameters=calibration(),probe=scores,source=sha(Path(__file__)),
       data={sp:{n:val(sp+'_z_'+n) for n in POWER}for sp in ['train','val']},station_ok=clean()))
    print('PASS',flush=True)
if __name__=='__main__':main()
