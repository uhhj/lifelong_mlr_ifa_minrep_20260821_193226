"""Causal wrist features and a learned translation for the J35 approach."""
from pathlib import Path
import numpy as np

def descriptor(wrist):
    # CHW. Bottom area spans both inner pads and the dark handle between them.
    a=wrist[:,48:144,48:168].mean(0)
    dark=1./(1.+np.exp((a-77.)/18.))
    grid=dark.reshape(16,6,20,6).mean((1,3))
    # Relative to the fixed optical midpoint of the jaw pair.
    x=(np.arange(120)-57.)/42.
    strips=dark.reshape(8,12,120).mean(1)
    w=strips/(strips.sum(1,keepdims=True)+1.)
    moments=np.r_[w@x,w@(x*x),strips.mean(1)]
    return np.r_[grid.ravel(),moments*2.]

def feature(history):
    # Input = last eight real observations, TCHW. Recent appearance and motion.
    a=descriptor(history[-1])
    b=descriptor(history[-4])
    return np.r_[a,(a-b)*.55]

def basis(x,centers,radius):
    x=np.atleast_2d(x)
    dist=(x*x).sum(1,keepdims=True)+(centers*centers).sum(1)-2.*(x@centers.T)
    return np.exp(-.5*dist/radius**2)

def shift(history,fit):
    x=feature(history)
    return (basis(x,fit['centers'],float(fit['radius']))@fit['weights']).reshape(8,3)
