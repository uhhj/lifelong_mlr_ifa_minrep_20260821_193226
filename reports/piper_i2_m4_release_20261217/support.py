"""Visual lag model combined with demonstration-based retry motion and held-width evidence."""
from baseline import *
def recover(pack):
    # Regression to nearby demonstrated approach poses. Inputs include only
    # measured XYZ, independent of whether width is reopening or closing.
    hand=positions([m['close'] for m in train])
    ref=positions([m['close']-26 for m in train])
    x=fk(pack['q'][:,:6].astype(float))[0]
    d=((x[:,None]-hand)/[14,25,22])**2
    score=-.5*d.sum(-1)
    weights=np.exp(score-score.max(1,keepdims=True))
    return weights@ref/weights.sum(1,keepdims=True)-x
def holding(pack):
    # Fit the likelihood of a width under carrying vs the next push.
    # Both distributions are smoothed for demonstration to robot variation.
    # Use the observed eight-frame width trend so opening motion does not
    # instantly resemble the next task phase.
    width=pack['st'][:,:,6].astype(float).mean(1)
    def density(ids):
        data=state[ids,6].astype(float)
        return np.mean(np.exp(-.5*((width[:,None]-data)/4.)**2),1)
    grip=density([m['second'][-1]-12 for m in train])
    other=density([m['push']+j for m in train for j in (0,8,16)])
    return grip/(grip+.30*other+1e-12)
