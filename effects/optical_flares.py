import numpy as np
from engine.graph import register
from effects.deep_glow import tint

@register("optical_flares")
def flare(rgb,source=(.36,.42),size=.08,color=(1,.77,.34),gain=.65,ghosts=.18):
    h,w=rgb.shape[:2]
    y,x=np.ogrid[:h,:w]
    x=(x.astype("f")-w/2)/h
    y=y.astype("f")/h-.5
    a,b=(source[0]-.5)*w/h,source[1]-.5
    if size<=0:
        raise ValueError("size")
    u,v=(x-a)/size,(y-b)/size
    light=1/(1+5*(u*u+v*v))+.45*np.exp(-u*u/18-v*v*300)
    for z,r in ((-.5,.75),(-1.3,.42),(.35,.25)):
        d=np.hypot(x-a*z,y-b*z)/(r*size)
        light+=ghosts*(np.exp(-d*d*3)+.4*np.exp(-70*(d-1)**2))
    return tint(light,color,gain)
