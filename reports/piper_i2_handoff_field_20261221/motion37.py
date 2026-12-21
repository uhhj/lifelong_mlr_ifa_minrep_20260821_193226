"""Offline comparisons at equal times. No device or SDK calls."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent/'piper_i2_jointview_release_20261221'))
from metrics37 import *
import metrics34 as prev
def unpack(k):
    return json.loads(zlib.decompress(base64.b64decode(private(k))))
def both():
    return [Trial(0),Trial(1),prev.Trial(1),prev.Trial(2),prev.Trial(3)]
def anchors(k,u):
    if k<2:return [int(v)for v in (u.ch[0],u.c,u.o,u.ho,u.pu,u.op,u.re)]
    return [[140,140,560,561,788,None,None],[135,214,None,None,None,None,None],[126,126,210,None,360,474,527]][k-2]
def phases(k,u):
    idx=anchors(k,u)
    a,c,o,h,p,l,r=[None if j==None else u.t[j] for j in idx]
    end=u.t[-1]
    v={'approach':(u.t[0],a)}
    if a<c:v['retry']=(a,c)
    v['pull']=(c,o or end)
    v['initialPull']=(c,min(c+3,o or end))
    if o:
        v['transfer1s']=(o,min(o+1,p))
        v['transferToPick']=(o,p)
        if h and h-o>.25:v['bridge']=(o,h)
        v['toCube']=(h or o,p)
        v['approachCube']=(p-2.,p)
        v['lift']=(p,p+1.2)
        v['carry']=(p+1.2,l or end)
        v['liftCarry3s']=(p,p+3)
    if l:
        v['dropRequest']=(l,r)
        v['afterReclose']=(r,min(r+2,end))
        v['place2s']=(l,min(l+2,end))
    return v

def can_feedback(v):
    a=[np.array(v['data'][hex(k)])for k in range(0x2a5,0x2a8)]
    assert len({len(b)for b in a})==1
    q=np.deg2rad(np.hstack([b[:,1:]for b in a])/1000.)
    t=np.array(v['wall_2a5_us'])*1.e-6
    return t,fk(q)[0],q
def resample(x,t,b):
    a=np.array(x)
    return np.stack([np.interp(b,t,v) for v in a.T],axis=1)
def norm(x):
    return np.linalg.norm(x,axis=-1)
def rms(x):
    return np.sqrt((x**2).sum(axis=1).mean())
def filtered(x,t,dt=.005,short=.018,long=.065):
    """Gaussian difference on equal time grid. Position in mm or angle in degrees."""
    b=np.arange(t[0],t[-1],dt)
    z=resample(x,t,b)
    def smooth_tau(tau):
        width=int(np.ceil(tau*3/dt))
        window=np.exp(-.5*(np.arange(-width,width+1)*(dt/tau))**2)
        return np.stack([np.convolve(row,window/window.sum(),mode='valid') for row in np.pad(z,((width,width),(0,0)),mode='reflect').T],axis=1)
    return b,z,smooth_tau(short)-smooth_tau(long)
def score(x,t,ph,**kw):
    b,z,y=filtered(x,t,**kw)
    out={}
    for k,(start,end) in ph.items():
        m=(b>=start+.1)&(b<end-.1)
        if m.sum()<4:continue
        h=norm(y[m])
        out[k]=[round(float(j),4) for j in [rms(y[m]),np.percentile(h,95),h.max(),b[m][np.argmax(h)],*np.sqrt((y[m]**2).mean(0))]]
    return out
def spectrum(x,t,start,end,band=(4.,10.)):
    # Hann window, exact duration for comparisons. Remove affine trend.
    b=np.arange(start,end-.0005,.005)
    z=np.interp(b,t,x)
    z-=np.polyval(np.polyfit(b,z,1),b)
    w=np.hanning(len(z));n=len(z)
    F=np.fft.rfftfreq(n,.005)
    sel=(F>=band[0])&(F<=band[1])
    S=2*np.abs(np.fft.rfft(z*w))**2/(n*(w**2).sum())
    return round(float(F[sel][np.argmax(S[sel])]),3),round(float(np.sqrt(S[sel].sum())),4)
def transfer_audit(u,start,end,ax=0):
    err=u.fx-u.x
    d=u.px-u.fx
    h=u.ux-u.x
    m=(u.t>=start)&(u.t<end)
    signed=m&(np.abs(h[:,ax])>1)
    def corr(a,b):return round(float(np.corrcoef(a,b)[0,1]),3)
    def var(x):return round(float(np.std(x[m,ax])),4)
    return dict(obs_to_send_sd=var(err),model_delta_sd=var(d),sent_delta_sd=var(h),
        lag_sent_corr=corr(err[m,ax],h[m,ax]),model_sent_corr=corr(d[m,ax],h[m,ax]),
        against_model_x=int((h[signed,ax]*d[signed,ax]<0).sum()),moves=int(signed.sum()),
        n=int(m.sum()),raw_vs_sent_mm=round(float(rms((u.px-u.ux)[m])),3))
