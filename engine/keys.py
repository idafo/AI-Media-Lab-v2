"""Scalar or vector keys [seconds, value, optional outgoing easing]."""
import numpy as np

def ease(u, curve):
    if curve == "linear":
        return u
    if curve == "hold":
        return 0.
    x1,y1,x2,y2 = curve
    if not 0 <= x1 <= 1 or not 0 <= x2 <= 1:
        raise ValueError("Bezier time handles")
    def cubic(s,a,b):
        return 3*s*(1-s)*((1-s)*a+s*b)+s**3
    lo,hi = 0.,1.
    for _ in range(24):
        mid=(lo+hi)/2
        if cubic(mid,x1,x2)<u:
            lo=mid
        else:
            hi=mid
    return cubic((lo+hi)/2,y1,y2)

def evaluate(spec,t,markers=None):
    if not isinstance(spec,dict):
        return spec
    keys=spec["keys"]
    times=[(markers or {})[k[0]] if isinstance(k[0],str) else k[0] for k in keys]
    if not times or any(a>=b for a,b in zip(times,times[1:])):
        raise ValueError("keys must increase")
    if t<=times[0]:
        return keys[0][1]
    if t>=times[-1]:
        return keys[-1][1]
    i=int(np.searchsorted(times,t,side="right"))-1
    if times[i]==t:
        return keys[i][1]
    k=keys[i]
    w=ease((t-times[i])/(times[i+1]-times[i]),k[2] if len(k)>2 else "linear")
    return (np.asarray(k[1])*(1-w)+np.asarray(keys[i+1][1])*w).tolist()
