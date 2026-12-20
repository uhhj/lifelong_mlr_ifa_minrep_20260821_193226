"""Matched width and posture coordinate contrasts in the existing 512-vector."""
from amplitude import embed,POSE
COORDS={
 'grip12':(12.7,2.4,.72,9.),'grip16':(16.,2.4,.72,9.),'grip20':(20.,2.4,.72,9.),
 'arm12':(12.7,3.76,1.02,10.),'arm16':(16.,3.76,1.02,10.),
 'blend16':(16.,3.12,.85,9.5),'blend19':(19.,3.12,.85,9.5),
 'arm20':(20.,3.76,1.02,10.)}
POSE.update(COORDS)
