"""Translation predictor fitted to measured eight-step release tails."""
import numpy as np


def direction_features(origin, now, width, axes):
    delta=(now-origin)@axes
    return np.r_[delta / [25.,25.,35.], (width-55.)/22.]


def forecast(x, bank):
    d=((bank['x']-x)**2).sum(-1)
    logits=-.5*d/float(bank['sigma'])**2
    w=np.exp(logits-logits.max())
    return np.tensordot(w/w.sum(),bank['y'],axes=1)


def blend(width,held,opened,mass):
    # Smooth position conditioning without opening thresholds or wait states.
    a=(width-held)**2
    b=(opened-width)**2
    return float((-np.expm1(-mass/8.))*a/(a+b+1.e-12))
