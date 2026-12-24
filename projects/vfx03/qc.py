raise PermissionError("SAFE MODE: legacy media entry disabled; use engine/safe.py after approval")
from pathlib import Path
import numpy as np,sys,subprocess as sp,json
folder=Path(__file__).resolve().parent
dest=folder.parents[1]/"renders/vfx03"
h=int(sys.argv[1])
fps=60 if h==1080 else 30
rows=[]
for name in ("Thunder","Inferno","Dark_Impact"):
    pair=[]
    for suffix in ("_before",""):
        p=dest/f"{name}_{h}{suffix}.mp4"
        info=json.loads(sp.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(p)]))["streams"][0]
        assert (info["width"],info["height"],info["avg_frame_rate"],float(info["duration"]))==(h*16//9,h,f"{fps}/1",2.)
        raw=sp.check_output(["ffmpeg","-xerror","-v","error","-i",str(p),"-vf","scale=320:180","-pix_fmt","rgb24","-f","rawvideo","-"])
        a=np.frombuffer(raw,np.uint8).reshape(2*fps,180,320,3)
        pair.append(a)
        rows.append(np.hstack(a[[round(fps*t) for t in (.80,1.05,1.53)]]))
    diff=np.abs(pair[1].astype("f")-pair[0])
    print(name,round(float(diff.mean()),3),[round(float(np.mean(np.min(x,axis=3)>=250)*100),3) for x in pair],(folder/f"{name}_{h}.json").read_text())
    assert diff.mean()>.1
sp.run(["ffmpeg","-v","error","-s","960x1080","-pix_fmt","rgb24","-f","rawvideo","-i","-","-frames:v","1","-q:v","2","-y",str(folder/f"qc{h}.jpg")],input=np.vstack(rows).tobytes(),check=True)
