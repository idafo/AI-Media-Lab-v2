import json
from pathlib import Path
num={"type":"number"}
unit=dict(num,minimum=0,maximum=1)
positive=dict(num,exclusiveMinimum=0)
def array(item,n):
    return dict(type="array",items=item,minItems=n,maxItems=n)
def anim(v):
    easing={"oneOf":[{"enum":["hold","linear"]},array(num,4)]}
    key={"type":"array","prefixItems":[{"type":["number","string"]},v,easing],"minItems":2,"maxItems":3}
    return {"oneOf":[v,{"type":"object","required":["keys"],"properties":{"keys":{"type":"array","items":key,"minItems":1}},"additionalProperties":False}]}
xy=array(unit,2)
common=dict(gain=dict(num,minimum=0),color=array(unit,3))
thr=dict(num,minimum=0,exclusiveMaximum=1)
params={"deep_glow":dict(threshold=thr,radius=positive),
 "shine":dict(source=xy,length=dict(positive,maximum=1),samples={"type":"integer","minimum":2},threshold=thr,decay=dict(num,minimum=0)),
 "saber":dict(center=xy,radius=positive,width=positive,angle=num,span=dict(positive,maximum=360),path=dict(type="array",items=xy,minItems=2),halo=positive)}

seed=dict(type="integer",minimum=0)
params.update(
 optical_flares=dict(source=xy,size=positive,ghosts=unit),
 edge_rays=dict(source=xy,length=dict(positive,maximum=1),samples=dict(type="integer",minimum=2),threshold=unit),
 light_sweep=dict(position=num,angle=num,width=positive),
 turbulent_displacement=dict(phase=num,scale=positive,strength=num,seed=seed),
 shockwave=dict(center=xy,radius=num,width=positive,strength=num),
 energy_trails=dict(path=dict(type="array",items=xy,minItems=2),progress=num,tail=positive,width=positive),
 procedural_particles=dict(time=num,source=xy,velocity=array(num,2),gravity=num,spread=num,lifetime=positive,count=seed,seed=seed,size=positive),
 dark_hit=dict(contrast=dict(num,minimum=1,maximum=1.5),dx=num,dy=num,mix=unit))
nodes={"type":"array","items":{"$ref":"#/$defs/node"}}
layer=dict(mode={"enum":["screen","add","multiply","soft_light","normal","overlay"]},opacity=anim(unit),mask={"type":"string"},enabled={"type":"boolean"})
def obj(props,req):
    return dict(type="object",properties=props,required=[req],additionalProperties=False)
options=[obj(dict(layer,nodes=nodes,parallel={"type":"boolean"}),"nodes")]
for name,spec in params.items():
    properties={k:anim(v) for k,v in {**({} if name in ('dark_hit','shockwave','turbulent_displacement') else common),**spec}.items()}
    options.append(obj(dict(layer,effect={"const":name},params=dict(type="object",properties=properties,additionalProperties=False)),"effect"))
graph=obj(dict(nodes=nodes,parallel={"type":"boolean"},clip={"type":"integer"},start={"type":"integer"},count={"type":"integer"}),"nodes")
graph["$defs"]={"node":{"oneOf":options}}
graph["$schema"]="https://json-schema.org/draft/2020-12/schema"
Path("graph.schema.json").write_text(json.dumps(graph,indent=2))
