import numpy as np
from engine.graph import register
from effects.turbulent_displacement import warp

@register("shockwave")
def shockwave(rgb,center=(.5,.5),radius=.3,width=.06,strength=.012):
    if width<=0:
        raise ValueError("width")
    h,w=rgb.shape[:2]
    y,x=np.ogrid[:h,:w]
    x=x.astype("f")-center[0]*(w-1)
    y=y.astype("f")-center[1]*(h-1)
    r=np.hypot(x,y)
    u=(r/h-radius)/width
    s=strength*h*u*np.exp(-.5*u*u)/np.maximum(r,1)
    return warp(rgb,x*s,y*s)
