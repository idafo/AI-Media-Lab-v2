import numpy as np
from engine.graph import register

def resize(a,shape):
    for axis,length in enumerate(shape):
        if a.shape[axis]==length:
            continue
        p=((np.arange(length)+.5)*a.shape[axis]/length-.5).clip(0,a.shape[axis]-1)
        left=p.astype(int)
        weight=(p-left).astype("f").reshape((-1,1) if axis==0 else (1,-1))
        a=a.take(left,axis)*(1-weight)+a.take(np.minimum(left+1,a.shape[axis]-1),axis)*weight
    return a

def pool(a):
    h,w=a.shape
    if h%2 or w%2:
        a=np.pad(a,((0,h%2),(0,w%2)),mode="edge")
    return (a[::2,::2]+a[1::2,::2]+a[::2,1::2]+a[1::2,1::2])*.25

def blur(a,r):
    if r<=0:
        return a
    size=2*r+1
    for _ in range(2):
        for axis in (1,0):
            pad=[(0,0),(0,0)]
            pad[axis]=(r+1,r)
            b=np.pad(a,pad,mode="edge").cumsum(axis,dtype="d")
            a=((b[:,size:]-b[:,:-size]) if axis else (b[size:]-b[:-size]))/size
    return a.astype("f")

def bright(rgb,threshold):
    if not 0<=threshold<1:
        raise ValueError("threshold")
    luma=.25*rgb[:,:,0]+.65*rgb[:,:,1]+.10*rgb[:,:,2]
    return np.maximum(luma-threshold,0)/(1-threshold)

def tint(a,color,gain):
    return (a[...,None]*np.asarray(color,dtype="f")*gain).clip(0,1)

@register("deep_glow")
def glow(rgb,threshold=.48,radius=.012,gain=1,color=(1,.68,.34)):
    h,w=rgb.shape[:2]
    if radius<=0:
        raise ValueError("radius")
    a=pool(bright(rgb,threshold))
    r=max(1,round(h*radius/2))
    medium=pool(a)
    wide=pool(pool(medium))
    halo=.40*blur(a,r)+.35*resize(blur(medium,r),a.shape)+.25*resize(blur(wide,r),a.shape)
    return tint(resize(halo,(h,w)),color,gain)
