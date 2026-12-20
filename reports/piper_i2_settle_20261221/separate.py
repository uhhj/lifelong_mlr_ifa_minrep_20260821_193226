"""Separate the recovered role cue from the frozen gripper logits."""
from settle import *
class Separate(Settle):
    def __init__(self):
        super().__init__()
        self.load_context('semantic')
def evaluate():
    seed(4756);audit()
    m=Separate().eval();assert m.context_file=='semantic.pt'
    score('val',m,'separate')
    score('test',m,'separate')
    out=[]
    for i in range(5):
        b=field(i);r=one(i,b,m,'separate_')
        out.append(r);save('separate_fixed.json',out)
        z=decisions(i,'separate_')['model']
        assert torch.isfinite(z['prob']).all() and float(z['prob'].amin())>-.00001
        assert (z['prob'].sum(1)-1.).abs().max()<1.e-5
        s=r['summary']['contact']
        log(i,s['stat']['closing']['mean'],s['decisions'][:15],s.get('open_loss'),s.get('last8'))
    log('PASS')
if __name__=='__main__':evaluate()
