"""Compare the full stack with one node disabled at each peak."""
raise PermissionError("SAFE MODE: legacy media entry disabled; use engine/safe.py after approval")
from pathlib import Path
import json,sys,subprocess
import numpy as np
folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from effects import optical_flares,edge_rays,light_sweep,turbulent_displacement
from effects import shockwave,energy_trails,procedural_particles,dark_hit,saber,deep_glow
from engine.graph import compose
from engine.keys import evaluate
y,x=np.ogrid[:540,:960]
rim=np.clip((np.hypot(x/960-.51,y/540-.43)-.21)*4,0,1).astype("f")
for name,graph in json.loads((folder/"presets.json").read_text()).items():
    p=root/f"renders/vfx03/{name}_540_before.mp4"
    for node in graph["nodes"]:
        n=max(range(60),key=lambda i:evaluate(node["opacity"],i/30))
        raw=subprocess.check_output(["ffmpeg","-v","error","-i",str(p),"-vf",f"select=eq(n\\,{n})","-frames:v","1","-pix_fmt","rgb24","-f","rawvideo","-"])
        rgb=np.frombuffer(raw,"uint8").reshape(540,960,3)
        full=compose(rgb,graph,n/30,{"rim":rim})
        node["enabled"]=False
        other=compose(rgb,graph,n/30,{"rim":rim})
        del node["enabled"]
        changed=np.any(full!=other,axis=2).sum()
        print(name,node["effect"],n,changed)
        assert changed>0
