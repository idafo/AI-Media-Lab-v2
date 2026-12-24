"""Single-frame look study. RGB plates are display-referred SDR."""
import numpy as np
from PIL import Image, ImageDraw
from effects.deep_glow import blur, pool, resize
from effects.energy_trails import stroke

def spread(a, radius, levels):
    b=a
    for _ in range(levels):
        b=pool(b)
    return resize(blur(b,radius),a.shape)

def shafts(source, solid, center):
    # Screen-space shaft integration. Block the path at the first silhouette.
    for _ in range(2):
        source,solid=pool(source),pool(solid)
    h,w=source.shape
    y,x=np.ogrid[:h,:w]
    light=np.zeros_like(source)
    visibility=np.ones_like(source)
    for t in np.linspace(0,.95,48):
        i=np.rint(y*(1-t)+center[1]*t/4).astype(int)
        j=np.rint(x*(1-t)+center[0]*t/4).astype(int)
        visibility*=1-solid[i,j].clip(0,1)
        light+=source[i,j]*visibility*(1-t)
    return blur(light,1)

def compose(rgb,p,full,guard):
    h,w=rgb.shape[:2]
    scale=np.array([w,h],"f")/p["grid"]
    def matte(name):
        m=Image.new("L",(w,h))
        ImageDraw.Draw(m).polygon([tuple(map(round,v*scale)) for v in p[name]],fill=255)
        return blur(np.asarray(m,"f")/255,2 if name=="blade" else 6).clip(0,1)
    hero,cloth,blade=map(matte,("hero","cloth","blade"))
    cloth*=1-hero
    bg=(1-hero-cloth).clip(0,1)
    a=rgb.astype("f")/255
    a=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
    Y=a@np.array([.2126,.7152,.0722],"f")
    emit=blade*((Y-.31)/.69).clip(0,1)
    x,y,u,v=np.rint(np.array(p["search"])*np.tile(scale,2)).astype(int)
    patch=emit[y:v,x:u]
    if patch.sum()<10:
        raise ValueError("Blade not found. Check A and the manual aperture.")
    dy,dx=np.indices(patch.shape)
    center=np.array([x+(patch*dx).sum()/patch.sum(),y+(patch*dy).sum()/patch.sum()])
    if np.linalg.norm(center-scale*p["glint"])>16*scale[0]:
        raise ValueError("Glint outside reference")
    masks=np.stack([hero,cloth,emit],axis=-1)
    guard()
    warm=np.asarray(p["light"],"f")
    def colored(m,c):
        return m[...,None]*np.asarray(c,"f")
    # Grade by material. Only blur background samples, normalized by coverage.
    if full:
        r=p["defocus_px"]
        weight=blur(bg,r).clip(.001,1)
        for k in range(3):
            ch=a[:,:,k]
            ch+=bg*(blur(ch*bg,r)/weight-ch)
        a*=1+colored(bg,np.array(p["background"])-1)+colored(cloth,np.array(p["fabric"])-1)
        a*=1+(p["contrast"]*hero*(Y-spread(Y,5,2)))[...,None]
    near=spread(emit,5,1)
    mid=spread(emit,7,3)
    wide=spread(emit,9,4)
    rim=hero*spread(bg,4,2)
    reflected=p["bounce"]*hero*wide*(.35+Y)+p["wrap"]*rim*mid
    a+=colored(reflected,warm)
    if full:
        guard()
        field=np.zeros_like(Y)
        last=center
        for k,pt in enumerate(p["tail"]):
            end=scale*pt
            stroke(field,last,end,3-k,.8/(k+1))
            last=end
        field*=blade*p["trail"]
        a+=colored(field,[1,.81,.43])
        emit+=field
        rng=np.random.default_rng(p["seed"])
        for depth,(count,width,power) in enumerate(p["sparks"]):
            dust=np.zeros_like(Y)
            for _ in range(count):
                # Fragments lag to the right of the leftward glint.
                d=np.array([1,rng.uniform(-.7,.85)])
                start=center+d*rng.uniform(45,615)
                stroke(dust,start,start+d*rng.uniform(6,32),width,power*rng.uniform(.4,1))
            dust=blur(dust,3 if depth else 1)*(bg if not depth else 1-hero)
            a+=colored(dust,[1,.41,.09])
            emit+=dust
        ray=resize(shafts(emit,hero+cloth,center),Y.shape)
        a+=colored(ray*bg*p["rays"],warm)
    guard()
    halo=p["core"]*spread(emit,4,0)+p["bloom"]*(spread(emit,6,2)+spread(emit,8,4))
    a+=colored(halo*(1-.78*hero),warm)
    # Scale RGB together by the compressed peak to retain hue.
    peak=a.max(axis=2)
    knee=p["shoulder"]
    above=np.maximum(peak-knee,0)
    a*=((np.minimum(peak,knee)+above/(1+above/(1-knee)))/np.maximum(peak,1e-8))[...,None]
    out=np.where(a<=.0031308,12.92*a,1.055*a.clip(0)**(1/2.4)-.055)
    return np.rint(out.clip(0,1)*255).astype("uint8"),np.rint(masks*255).astype("uint8"),center.tolist()
