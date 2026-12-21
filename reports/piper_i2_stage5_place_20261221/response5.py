"""Causal six-axis forecast reconciliation. No command gates, actuator changes or jaw logic."""
import numpy as np
class Reconcile:
    """Filter a stream of absolute joint forecasts, preserving the DC response.
    Average over a trailing short interval. Estimate its group delay from an older
    equally smoothed interval and advance the smoothed reference along that slope.
    No future samples, derivative of a single frame, or new command bound.
    """
    def __init__(self,width,overlap,advance):
        self.width=int(width);self.overlap=int(overlap);self.advance=float(advance)
        self.reset()
    def reset(self):
        self.points=[];self.time=[]
    def step(self,p,t):
        a=np.asarray(p,float)
        self.points.append(a.copy());self.time.append(float(t))
        n=self.width;lag=self.overlap
        if len(self.points)>n+lag:
            self.points.pop(0);self.time.pop(0)
        v=np.stack(self.points);ts=np.array(self.time)
        now=v[-n:].mean(0)
        b=len(v)-n
        if b<=0 or not lag or self.advance==0:return now
        earlier=v[:n].mean(0)
        time0=ts[:n].mean();time1=ts[-n:].mean()
        return now+(now-earlier)*(ts[-1]-time1)*self.advance/(time1-time0)
def series(v,ts,choice):
    f=Reconcile(*choice)
    return np.stack([f.step(y,t) for y,t in zip(v,ts)])
def response(choice,f,rate=30):
    width,lag,advance=choice
    x=np.exp(-2j*np.pi*np.asarray(f)/rate)
    basis=sum(x**k for k in range(width))/width
    return basis*(1+(1-x**lag)*((width-1)/2)*advance/lag)if lag else basis
