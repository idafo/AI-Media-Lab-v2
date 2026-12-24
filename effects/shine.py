import numpy as np
from engine.graph import register
from effects.deep_glow import bright,pool,resize,tint

@register("shine")
def shine(rgb,source=(.5,.5),length=.28,samples=32,threshold=.55,decay=1.8,gain=.8,color=(1,.65,.28)):
    samples=int(round(samples))
    if not 0<length<=1 or samples<2 or decay<0:
        raise ValueError("ray settings")
    light=pool(pool(bright(rgb,threshold)))
    h,w=light.shape
    rays=np.zeros_like(light)
    total=0
    def axis(n,center,d):
        p=(np.arange(n)*(1-d)+center*(n-1)*d).clip(0,n-1)
        i=p.astype(int)
        return i,np.minimum(i+1,n-1),(p-i).astype("f")
    for i in range(1,samples+1):
        d=length*i/samples
        weight=float(np.exp(-decay*i/samples))
        x,x1,u=axis(w,source[0],d)
        y,y1,v=axis(h,source[1],d)
        tmp=light[y]*(1-v[:,None])+light[y1]*v[:,None]
        rays+=weight*(tmp.take(x,1)*(1-u)+tmp.take(x1,1)*u)
        total+=weight
    return tint(resize(rays/total,rgb.shape[:2]),color,gain)

