import numpy as np
from engine.graph import register
from effects.deep_glow import tint

@register("light_sweep")
def sweep(rgb,position=.5,angle=22,width=.045,color=(1,.86,.6),gain=.6):
    h,w=rgb.shape[:2]
    if width<=0:
        raise ValueError("width")
    y,x=np.ogrid[:h,:w]
    theta=np.deg2rad(float(angle)).item()
    dist=(x.astype("f")-position*w)*float(np.cos(theta))+(y.astype("f")-h/2)*float(np.sin(theta))
    band=np.exp(-.5*(dist/(width*h))**2)
    return tint(band*(.08+.92*rgb[:,:,1]),color,gain)
