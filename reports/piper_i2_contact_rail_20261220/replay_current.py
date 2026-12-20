"""Extend the common paired replay to history/current conditioning."""
import replay_rail as rep
from recent_frames import *
old_features=rep.features
def features(i,mode,b):
    if mode in RECENT:return recent_z(i)[mode]
    return old_features(i,mode,b)
rep.features=features
if __name__=='__main__':rep.replay(sys.argv[1:])
