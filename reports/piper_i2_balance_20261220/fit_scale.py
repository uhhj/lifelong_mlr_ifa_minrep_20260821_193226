"""Increase the separation of measured aperture coordinates.
Every number in this file is a training weight or input scale, never an execution rule.
"""
from fit_damping import *
from strong import embed
def setup(mode,**kw):
    d=dict(lagheight=.37,lead=.36,onset=.44,restore=.98,linear=.0,cubic=.0,fifth=.0,
           strength=0.,still=3.4,tails=.8,push=1.42,push_center=2.15,mix=.64,penalty=.48)
    return option4(mode,**dict(d,**kw))
VARIANTS={
  'spring':setup('grip12'), 'arc':setup('grip16'),
  'sustain':setup('arm12',restore=1.18,lagheight=.35),
  'plane':setup('arm16',restore=1.18,lagheight=.35),
  'leveling':setup('blend16',restore=1.12,lagheight=.43,lead=.4,linear=.26,cubic=.64,strength=2.1),
  'centerline':setup('blend19',restore=1.14,lagheight=.41,lead=.52,linear=.44,cubic=.68,strength=2.4),
  'robust':setup('arm20',restore=1.31,lagheight=.4,lead=.42,linear=.59,cubic=.48,strength=2.3),
  'braking':setup('grip20',restore=.97,lagheight=.31,lead=.39,linear=.36,cubic=.85,strength=2.65)}
SDP=DDEP+['strong.py','fit_scale.py']
if __name__=='__main__':train('scale_fit',VARIANTS,Damped,damping,SDP)
