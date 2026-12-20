"""Additional scales for continuous observations in the original embedding size."""
from pose_input import embed,POSE
FINGER_SCALES={
 'sense5':(5.42,2.4,.72,9.),'sense8':(8.05,2.4,.72,9.),
 'sense10':(10.1,2.4,.72,9.),'joint7':(7.15,3.76,1.02,10.),
 'wide7':(7.48,2.9,.77,11.),'local7':(7.5,4.7,.73,7.)}
POSE.update(FINGER_SCALES)
