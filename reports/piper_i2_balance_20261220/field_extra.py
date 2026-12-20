"""Recompute from new states using the same continuous features as offline training."""
from origin import *
import field
from coordinates import encode
field.inputs=encode
if __name__=='__main__':field.evaluate([s for s in sys.argv[1:] if not s.startswith('--')],'--cache'in sys.argv)
