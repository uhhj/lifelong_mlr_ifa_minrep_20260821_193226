"""55 to 15 timing sensitivities. These are free-motion hypotheses, not measurements."""
import numpy as np
def response(b):
    c=next(i for i,r in enumerate(b) if r['pika_target_mm']==30)
    r=next((j for j in range(c,len(b)) if b[j]['pika_target_mm']==55),len(b))
    dt=np.array([(z['stamp']-b[c]['stamp'])*1e-9 for z in b])
    steps=np.arange(c,c+16)
    x=dt[steps]
    w=np.array([b[i]['q'][6] for i in steps])
    assert abs(x[-1]-.5)<.01 and w[0]>54.8 and w[-1]<=30.2
    u=np.maximum.accumulate((w[0]-w)/(w[0]-w[-1]))
    full=np.interp(dt,x,55.-40*u)
    slow=np.interp(dt,x*1.6,55.-40*u)
    # Keep early acceleration and late deceleration. Insert 15 mm after the 0.20 s sample.
    speed=(w[4]-w[8])/(x[8]-x[4])
    extra=15./speed
    xx=np.r_[x[:7],x[6:]+extra]
    yy=np.r_[55.-25*u[:7],40.-25*u[6:]]
    cruise=np.interp(dt,xx,yy)
    curves={'same_duration':full,'extended_middle':cruise,'same_average_speed':slow}
    return c,r,curves,[round(float(a),3) for a in [speed,extra+x[-1]]]
