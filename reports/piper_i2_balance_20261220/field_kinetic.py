"""Common state replay, new activated measurement coordinates."""
from origin import *
import field
from kinetic_input import embed
field.inputs=embed
if __name__=='__main__':field.evaluate([s for s in sys.argv[1:] if not s.startswith('--')],'--cache'in sys.argv)
