import numpy as np
from engine.graph import register
from effects.energy_trails import stroke
from effects.deep_glow import tint,blur,pool,resize

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None


def _resize_halo(halo, shape):
    """Resize particle glow with OpenCV when available; retain the NumPy fallback."""
    h, w = shape
    if _cv2 is not None:
        return _cv2.resize(halo, (w, h), interpolation=_cv2.INTER_LINEAR)
    return resize(halo, shape)


@register("procedural_particles")
def sparks(rgb,time=.4,source=(.5,.7),velocity=(.25,-.48),gravity=.55,spread=.28,
           lifetime=.72,count=55,seed=10,color=(1,.43,.07),gain=1,size=.0015):
    h,w=rgb.shape[:2]
    if lifetime<=0 or count<0 or size<=0:
        raise ValueError("particle settings")
    rng=np.random.default_rng(round(seed))
    field=np.zeros((h,w),"f")
    for phase,vx,vy,r in rng.random((round(count),4)):
        age=(time/lifetime+phase)%1
        t=age*lifetime
        speed=np.array(velocity)+spread*(np.array([vx,vy])*2-1)
        pos=np.array(source)*[w,h]+h*(speed*t+[0,.5*gravity*t*t])
        prev=pos-h*.018*(speed+[0,gravity*t])
        stroke(field,prev,pos,max(.45,h*size*(.4+r)),np.sin(np.pi*age)**.7)
    halo=_resize_halo(blur(pool(field),max(1,round(size*h))),field.shape)
    return tint(field+halo,color,gain)
