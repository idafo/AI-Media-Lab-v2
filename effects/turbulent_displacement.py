import numpy as np
from engine.graph import register
from effects.deep_glow import resize

def warp(rgb,dx,dy):
    h,w=rgb.shape[:2]
    out=np.empty_like(rgb)
    for i in range(0,h,64):
        rows=slice(i,i+64)
        x=(np.arange(w,dtype="f")+dx[rows]).clip(0,w-1)
        y=(np.arange(i,min(h,i+64),dtype="f")[:,None]+dy[rows]).clip(0,h-1)
        a,b=x.astype(np.int32),y.astype(np.int32)
        u,v=(x-a).astype("f")[...,None],(y-b).astype("f")[...,None]
        c,d=np.minimum(a+1,w-1),np.minimum(b+1,h-1)
        out[rows]=(rgb[b,a]*(1-u)+rgb[b,c]*u)*(1-v)+(rgb[d,a]*(1-u)+rgb[d,c]*u)*v
    return out

@register("turbulent_displacement")
def turbulence(rgb,phase=0,scale=12,strength=.004,seed=7):
    h,w=rgb.shape[:2]
    rng=np.random.default_rng(round(seed))
    offsets=[]
    for axis in range(2):
        field=0
        for n,weight in ((1,1),(2,.45),(4,.2)):
            s=max(2,round(n*scale))
            a,b=rng.standard_normal((2,s,max(2,round(s*w/h))),dtype="f")
            noise=a*float(np.cos(phase*n))+b*float(np.sin(phase*n))
            field=field+weight*resize(noise,(h,w))
        offsets.append(field*(strength*h))
    return warp(rgb,*offsets)
