import json
from pathlib import Path
def keys(*pairs):
    return {"keys":pairs}
def pulse(start,peak,end,amount=1):
    return keys([start,0],[peak,amount,[.2,.6,.45,1]],[end,0])
def node(effect,opacity,mode="screen",mask=None,**params):
    d=dict(effect=effect,opacity=opacity,mode=mode,params=params)
    if mask:
        d["mask"]=mask
    return d
def shot(clip,start,*nodes):
    return dict(clip=clip,start=start,count=48,nodes=nodes)
blue=[.3,.65,1]
presets={
"Thunder":shot(18,139,
    node("edge_rays",pulse(.56,.76,1.41),source=[.57,.58],length=.22,gain=1.15,color=blue),
    node("optical_flares",pulse(.585,.73,1.02),source=[.57,.57],size=.095,color=[.58,.84,1]),
    node("saber",pulse(.68,.81,.985,.7),path=[[.03,.72],[.18,.68],[.21,.72],[.29,.6],[.33,.63],[.42,.52],[.46,.56],[.57,.57]],width=.002,color=blue),
    node("light_sweep",pulse(1.05,1.32,1.63,.68),position=keys([1.05,.15],[1.63,.88]),angle=-32,width=.06,color=[.85,.9,1]),
    node("energy_trails",pulse(1.4,1.63,1.94,.74),path=[[.03,.95],[.23,.68],[.51,.48],[.84,.075]],progress=keys([1.4,0],[1.94,1.3]),width=.003,color=[1,.82,.34])),
"Inferno":shot(27,44,
    node("turbulent_displacement",pulse(.47,1.62,2),"normal","rim",phase=keys([0,0],[2,5]),scale=10,strength=.0036),
    node("deep_glow",pulse(.28,1.46,2,.74),threshold=.49,radius=.013,color=[1,.39,.08]),
    node("procedural_particles",pulse(.22,1.42,2),time=keys([0,0],[2,2]),source=[.34,.84],velocity=[.48,-.72],spread=.48,gravity=.28,lifetime=1.15,count=84,seed=82,size=.00195,gain=1.45)),
"Dark_Impact":shot(46,13,
    node("dark_hit",pulse(.84,1.035,1.27),"normal",contrast=1.19,dx=-.009,dy=.004,mix=.22),
    node("shockwave",pulse(1.33,1.45,1.87),"normal",center=[.47,.56],radius=keys([1.33,.02],[1.87,.91,[.2,.5,.6,1]]),strength=.019,width=.062),
    node("dark_hit",pulse(1.375,1.46,1.76),"normal",contrast=1.34,dx=-.014,dy=.003,mix=.29))}
Path("presets.json").write_text(json.dumps(presets,indent=2))
