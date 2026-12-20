"""Evaluate in the same coordinate system as training."""
import replay_axes as r
from local_axes import *
r.AXES.update(LOCAL)
r.turn=convert
if __name__=='__main__':r.evaluate(sys.argv[1:])
