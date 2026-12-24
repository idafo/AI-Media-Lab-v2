import numpy as np
from engine.graph import register
from effects.deep_glow import tint,blur,pool,resize

def stroke(field,a,b,width,power):
    h,w=field.shape
    margin=3*width
    left,top=np.maximum(0,np.floor(np.minimum(a,b)-margin)).astype(int)
    right,bottom=np.minimum([w,h],np.ceil(np.maximum(a,b)+margin+1)).astype(int)
    if right<=left or bottom<=top:
        return
    y,x=np.ogrid[top:bottom,left:right]
    dx,dy=b-a
    x=x.astype("f")-float(a[0])
    y=y.astype("f")-float(a[1])
    u=((x*dx+y*dy)/max(1e-8,dx*dx+dy*dy)).clip(0,1)
    value=power*np.exp(-.5*((x-u*dx)**2+(y-u*dy)**2)/width**2)
    area=field[top:bottom,left:right]
    np.maximum(area,value,out=area)

@register("energy_trails")
def trail(rgb,path=((.2,.6),(.5,.4),(.8,.5)),progress=.7,tail=.32,width=.004,gain=.9,color=(.32,.7,1)):
    h,w=rgb.shape[:2]
    pts=np.asarray(path,"f")*[w-1,h-1]
    if len(pts)<2 or tail<=0 or width<=0:
        raise ValueError("trail geometry")
    field=np.zeros((h,w),"f")
    times=np.linspace(max(0,progress-tail),min(1,progress),25)
    if times[-1]>times[0]:
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        line=np.stack([np.interp(times*dist[-1],dist,p) for p in pts.T],1)
        for i,(a,b) in enumerate(zip(line,line[1:])):
            power=1-(progress-times[i+1])/tail
            stroke(field,a,b,max(.5,width*h*power),power)
    halo=resize(blur(pool(field),max(1,round(width*h))),field.shape)
    return tint(field+halo,color,gain)
