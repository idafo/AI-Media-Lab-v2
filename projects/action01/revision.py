"""Action 01: shot-specific CPU composite. Times are source drawing indices."""
import numpy as np
from engine.keys import evaluate
from effects.deep_glow import blur, pool, resize
from effects.energy_trails import stroke, trail
from effects.shine import shine
from effects.streak import impact, streak
from effects.turbulent_displacement import warp


def smooth(a):
    u = np.clip(a, 0, 1)
    return u*u*(3-2*u)


def spread_image(field, radius):
    return resize(blur(pool(field), max(1, round(radius/2))), field.shape)


def embers(t, shape, subject, params):
    """Short ballistic bursts. No continuing emitter across the impact."""
    h,w = shape
    light = np.zeros(shape, "f")
    for start,x,y,vx,vy,count in params["impulses"]:
        elapsed = (t-start)/24
        if not 0 < elapsed < params["lifetime"]:
            continue
        rng = np.random.default_rng(params["seed"]+start)
        for near in (False,True):
            field = np.zeros_like(light)
            for i in range(count):
                if (i%3 == 0) != near:
                    continue
                speed = params["foreground_speed"] if near else .78
                velocity = (np.array([vx,vy])+rng.uniform(-1,1,2)*params["spread"])*speed
                origin = np.array([x*w,y*h])
                def at(s):
                    travel = -np.expm1(-params["drag"]*s)/params["drag"]
                    return origin+h*(velocity*travel+[0,.5*params["gravity"]*s*s])
                stroke(field,at(elapsed-.016),at(elapsed),params["spark_width_px"]*speed,1)
            if near:
                field = .75*field+.65*spread_image(field,4)
            else:
                field *= (1-subject)*.72
            light += field*(1-smooth(elapsed/params["lifetime"]))
    return light[...,None]*np.asarray(params["particle_color"],"f")


def composite(rgb, config, t, action):
    p = config["light"]
    q = config["action"]
    h,w = rgb.shape[:2]
    y,x = np.ogrid[:h,:w]
    x,y = x.astype("f")/w,y.astype("f")/h
    src = rgb.astype("f")/255
    lum = src @ np.array([.2126,.7152,.0722],"f")
    sx,sy = evaluate(p["sources"],t)
    rx,ry = p["source_extent"]
    local = np.exp(-((x-sx)/rx)**2-((y-sy)/ry)**2)
    subject = np.zeros_like(lum)
    if t<=83:
        cx,cy,a,b = evaluate(p["subject"],t)
        subject = 1-smooth((np.hypot((x-cx)/a,(y-cy)/b)-.64)/.55)
    # Dark background only. Hold back from silhouettes and luminous lines.
    back = (1-subject)*(1-smooth((lum-.12)/.4))
    shift = evaluate(p["background_shift_px"],t)
    if shift:
        offset = shift*back
        src = warp(src,offset,np.zeros_like(offset))
    shade = 1-smooth(lum/.64)
    base = src*(1-p["shadow_depth"]*shade[...,None])
    cool = np.asarray(p["cool"],"f")
    base += back[...,None]*(src*(cool-1)+np.asarray(p["air"],"f")*smooth(lum/.16)[...,None])
    knee = p["highlight_knee"]
    highlights = smooth((lum-knee)/(1-knee))
    # Monotone shoulder: preserve the ordering of bright flame details.
    above = np.maximum(lum-knee,0)
    target = np.minimum(lum,knee)+above/(1+p["rolloff"]*above/(1-knee))
    base *= (target/np.maximum(lum,1e-6))[...,None]
    if action:
        base *= 1-evaluate(q["anticipation"],t)*(.9-.75*subject[...,None])

    power = evaluate(p["power"],t)
    energy = smooth((lum-.48)/.42)*local
    core = blur(energy,p["core_px"])
    bloom = spread_image(energy,p["bloom_px"])
    # Light from outside the protected silhouette spills onto its inner edge.
    wrap = spread_image(energy*(1-subject),9)*subject
    halo = core*p["core_gain"]+bloom*p["bloom_gain"]+wrap*p["wrap"]
    tint = np.asarray(p["tint"],"f")
    light = halo[...,None]*tint*power
    rays = evaluate(p["rays"],t)
    if rays:
        light += shine(src*local[...,None],source=(sx,sy),length=p["ray_length"],
                       samples=p["ray_samples"],threshold=.38,color=tint,gain=rays)*(1-subject[...,None])
    if action:
        gain = evaluate(q["trail_gain"],t)
        if gain:
            light += trail(src,path=q["blade_path"],progress=evaluate(q["trail_progress"],t),
                           tail=q["trail_tail"],width=q["trail_width"],gain=gain,color=q["trail_color"])
        light += embers(t,(h,w),subject,q)
    result = base+(1-base)*light.clip(0,1)*(1-highlights[...,None])
    result = np.rint(result.clip(0,1)*255).astype("uint8")
    if action and str(t) in q["streaks"]:
        dx,dy,mix = q["streaks"][str(t)]
        region = smooth((.36-y)/.12) if t<76 else local*(1-subject)
        moved = streak(result,dx,dy,mix)
        result = np.rint(result*(1-region[...,None])+moved*region[...,None]).astype("uint8")
    if action and str(t) in q["impact"]:
        punch = impact(result,q["impact"][str(t)])
        weight = local*(1-highlights)
        result = np.rint(result*(1-weight[...,None])+punch*weight[...,None]).astype("uint8")
    return result
