"""Effects return RGB light layers, float32 in [0,1]. Graphs are JSON data."""
import numpy as np

REGISTRY = {}

def register(name):
    def attach(fn):
        if name in REGISTRY:
            raise ValueError(name)
        REGISTRY[name] = fn
        return fn
    return attach

def blend(base, layer, mode, opacity):
    if mode == "screen":
        result = base + (1-base)*layer
    elif mode == "add":
        result = np.minimum(1,base+layer)
    elif mode == "multiply":
        result = base*layer
    elif mode == "overlay":
        result = np.where(base<.5,2*base*layer,1-2*(1-base)*(1-layer))
    elif mode == "soft_light":
        d = np.where(base<=.25,((16*base-12)*base+4)*base,np.sqrt(base))
        result = np.where(layer<=.5,base-(1-2*layer)*base*(1-base),base+(2*layer-1)*(d-base))
    elif mode == "normal":
        result = layer
    else:
        raise ValueError(mode)
    if np.isscalar(opacity) and opacity == 1:
        return result
    return base+(result-base)*opacity

def compose(rgb, graph, t, masks=None, markers=None):
    from engine.keys import evaluate
    masks = {} if masks is None else masks
    def group(src, nodes, parallel=False):
        out = src
        for node in nodes:
            if not node.get("enabled", True):
                continue
            feed = src if parallel else out
            def value(v):
                return evaluate(v,t,markers)
            opacity = value(node.get("opacity",1))
            if not 0 <= opacity <= 1:
                raise ValueError("opacity")
            if opacity == 0:
                continue
            if "mask" in node:
                mask = np.asarray(masks[node["mask"]],dtype=np.float32)
                if mask.shape != src.shape[:2]:
                    raise ValueError("mask dimensions")
                opacity = opacity*mask.clip(0,1)[...,None]
            if "nodes" in node:
                layer = group(feed,node["nodes"],node.get("parallel",False))
                mode = "normal"
            else:
                params = {k:value(v) for k,v in node.get("params",{}).items()}
                layer = REGISTRY[node["effect"]](feed,**params)
                mode = "screen"
            out = blend(out,layer,node.get("mode",mode),opacity)
        return out
    base = rgb.astype(np.float32)/255
    return np.rint(group(base,graph["nodes"],graph.get("parallel",False)).clip(0,1)*255).astype(np.uint8)
