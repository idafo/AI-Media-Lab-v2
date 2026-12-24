import numpy as np
from engine.graph import register
from effects.streak import impact,streak

@register("dark_hit")
def hit(rgb,contrast=1.17,dx=-.008,dy=.002,mix=.22):
    h=rgb.shape[0]
    pixels=impact(np.rint(rgb*255).astype("uint8"),contrast)
    return streak(pixels,dx*h,dy*h,mix).astype("f")/255
