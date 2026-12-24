import numpy as np
from engine.graph import register
from effects.shine import shine
from effects.deep_glow import pool,resize

@register("edge_rays")
def edge_rays(rgb,source=(.5,.5),length=.22,threshold=.32,color=(.42,.72,1),gain=1,samples=20):
    y=pool(rgb[:,:,0]*.25+rgb[:,:,1]*.65+rgb[:,:,2]*.1)
    dy,dx=np.gradient(y)
    edge=(np.hypot(dx,dy)*4).clip(0,1)*np.clip((y-threshold)*3,0,1)
    rays=shine(np.repeat(edge[...,None],3,2),source,length,samples,0,1.4,gain,color)
    return np.stack([resize(c,rgb.shape[:2]) for c in rays.transpose(2,0,1)],2)
