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
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an HWC RGB image")
    if rgb.dtype != np.uint8:
        raise ValueError("rgb must use uint8 pixels")
    masks = {} if masks is None else masks
    def group(src, nodes, parallel=False):
        out = src
        for node in nodes:
            if not node.get("enabled", True):
                continue
            feed = src if parallel else out
            def value(v):
                return evaluate(v,t,markers)
            opacity = np.asarray(value(node.get("opacity",1)), dtype=np.float32)
            if opacity.ndim != 0:
                raise ValueError("opacity must be a scalar")
            opacity = float(opacity)
            if not np.isfinite(opacity):
                raise ValueError("opacity must be finite")
            if not 0 <= opacity <= 1:
                raise ValueError("opacity must be in [0,1]")
            if opacity == 0:
                continue
            if "mask" in node:
                if node["mask"] not in masks:
                    raise ValueError(f"unknown mask: {node['mask']}")
                mask = np.asarray(masks[node["mask"]],dtype=np.float32)
                if mask.shape != src.shape[:2]:
                    raise ValueError("mask dimensions")
                if not np.isfinite(mask).all() or np.any((mask < 0) | (mask > 1)):
                    raise ValueError("mask must contain finite values in [0,1]")
                opacity = opacity*mask[...,None]
            if "nodes" in node:
                layer = group(feed,node["nodes"],node.get("parallel",False))
                mode = "normal"
            else:
                effect_name = node.get("effect")
                if effect_name not in REGISTRY:
                    raise ValueError(f"unknown effect: {effect_name}")
                params = {k:value(v) for k,v in node.get("params",{}).items()}
                layer = REGISTRY[effect_name](feed,**params)
                mode = "screen"
                layer = np.asarray(layer,dtype=np.float32)
                if layer.shape != feed.shape:
                    raise ValueError(f"{effect_name} returned invalid RGB layer shape")
                if not np.isfinite(layer).all():
                    raise ValueError(f"{effect_name} returned non-finite values")
                if np.any((layer < 0) | (layer > 1)):
                    raise ValueError(f"{effect_name} returned values outside [0,1]")
            out = blend(out,layer,node.get("mode",mode),opacity)
        return out
    return np.rint(group(rgb.astype(np.float32)/255,graph["nodes"],graph.get("parallel",False)).clip(0,1)*255).astype(np.uint8)
