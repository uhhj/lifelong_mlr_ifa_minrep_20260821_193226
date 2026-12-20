"""Paired replay for finer coordinate variants and their baselines."""
from origin import *
import field
from signals import sense
field.inputs=sense
if __name__=='__main__':field.evaluate([s for s in sys.argv[1:] if not s.startswith('--')],'--cache'in sys.argv)
