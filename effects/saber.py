import numpy as np
from engine.graph import register
from effects.deep_glow import blur,pool,resize,tint

@register("saber")
def saber(rgb,center=(.5,.5),radius=.44,width=.003,angle=0,span=360,path=None,
          gain=1,color=(1,.32,.06),halo=.015):
    h,w=rgb.shape[:2]
    if width<=0 or radius<=0 or not 0<span<=360 or halo<=0:
        raise ValueError("contour dimensions")
    core=np.zeros((h,w),"f")
    line=width*h
    # Rasterize only the bounding box of each segment.
    if path is not None:
        points=np.asarray(path,"f")*[w-1,h-1]
        if points.ndim!=2 or points.shape[1]!=2 or len(points)<2:
            raise ValueError("expected normalized xy pairs")
        for a,b in zip(points,points[1:]):
            x0,y0=np.maximum(0,np.floor(np.minimum(a,b)-line-2)).astype(int)
            x1,y1=np.minimum([w,h],np.ceil(np.maximum(a,b)+line+2)).astype(int)
            if x1<=x0 or y1<=y0:
                continue
            y,x=np.ogrid[y0:y1,x0:x1]
            dx,dy=b-a
            u=(((x-a[0])*dx+(y-a[1])*dy)/max(dx*dx+dy*dy,1e-8)).clip(0,1)
            dist=np.hypot(x-a[0]-dx*u,y-a[1]-dy*u)
            region=core[y0:y1,x0:x1]
            np.maximum(region,(line/2+.5-dist).clip(0,1),out=region)
    else:
        y,x=np.ogrid[:h,:w]
        x=(x-center[0]*(w-1)).astype("f")
        y=(y-center[1]*(h-1)).astype("f")
        dist=np.abs(np.hypot(x,y)-radius*h)
        core=(line/2+.5-dist).clip(0,1)
        if span<360:
            delta=np.abs((np.degrees(np.arctan2(y,x))-angle+180)%360-180)
            core*=np.clip((span/2-delta)/min(12,span/2),0,1)
    aura=blur(pool(core),max(1,round(halo*h/2)))
    light=tint(core+3*resize(aura,(h,w)),color,gain)
    return np.minimum(1,light+core[...,None]*(.42*gain))
