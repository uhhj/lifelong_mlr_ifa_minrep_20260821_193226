"""Export only the training-derived statistics needed by the streaming adapter."""
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[2])
from inputs import positions,state,train,np
assert len(train)==50
np.savez(Path(__file__).parent/'reference.npz',
    hand=positions([m['close'] for m in train]),
    ref=positions([m['close']-26 for m in train]),
    grip=state[[m['second'][-1]-12 for m in train],6].astype(float),
    other=state[[m['push']+j for m in train for j in (0,8,16)],6].astype(float))
