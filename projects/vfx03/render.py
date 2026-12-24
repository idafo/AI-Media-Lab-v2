raise PermissionError("SAFE MODE: legacy media entry disabled; use engine/safe.py after approval")
import sys,json,time,subprocess as sp
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from engine.graph import compose
from effects import deep_glow,shine,saber
from effects import optical_flares,edge_rays,light_sweep,turbulent_displacement
from effects import shockwave,energy_trails,procedural_particles,dark_hit
presets=json.loads((folder/"presets.json").read_text())
dest=root/"renders/vfx03"
h=int(sys.argv[1])
w=h*16//9
fps=60 if h==1080 else 30
ff=["ffmpeg","-v","error","-nostdin","-n"]
def run(name):
    cfg=presets[name]
    start=cfg["start"]
    count=cfg["count"]
    src=root/f"assets/Demon Slayer - S2E5 ({cfg['clip']}).mp4"
    output=dest/f"{name}_{h}.mp4"
    if output.exists():
        raise FileExistsError(output)
    decoder=ff+["-i",str(src),"-an","-vf",f"trim=start_frame={start}:end_frame={start+count},scale={w}:{h}","-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","-"]
    def encoder(file):
        return sp.Popen(ff+["-s",f"{w}x{h}","-pix_fmt","rgb24","-r",str(fps),"-f","rawvideo","-i","pipe:0","-vf","scale=out_color_matrix=bt709,format=yuv420p","-colorspace","bt709","-c:v","h264_nvenc","-preset","p4","-cq","15","-b:v","0",str(file)],stdin=sp.PIPE)
    y,x=np.ogrid[:h,:w]
    rim=np.clip((np.hypot(x/w-.51,y/h-.43)-.21)*4,0,1).astype("f")
    elapsed=[]
    begin=time.perf_counter()
    with sp.Popen(decoder,stdout=sp.PIPE) as dec,encoder(output) as after,encoder(output.with_name(output.stem+"_before.mp4")) as before:
        old=-1
        for n in range(2*fps):
            i=n*count//(2*fps)
            if old!=i:
                raw=dec.stdout.read(w*h*3)
                frame=np.frombuffer(raw,np.uint8).reshape(h,w,3)
                old=i
            before.stdin.write(raw)
            t=time.perf_counter()
            result=compose(frame,cfg,n/fps,{"rim":rim})
            elapsed.append(time.perf_counter()-t)
            after.stdin.write(result)
    if any(p.returncode for p in (dec,before,after)):
        raise RuntimeError(name)
    stats=dict(seconds=time.perf_counter()-begin,median_ms=np.median(elapsed)*1000,p95_ms=np.percentile(elapsed,95)*1000)
    (folder/(output.stem+".json")).write_text(json.dumps(stats,indent=2))
    print(name,stats,flush=True)
for name in sys.argv[2:] or presets:
    run(name)
