"""Experimental bounded single-shot audit. No rendering or source writes."""
import argparse
import gc
import json
from pathlib import Path
import cv2
import numpy as np
from engine.media.tracking_neural import TAPNextBackend, WAFTBackend
from engine.media.tracking_lightglue import LightGlueBackend
from engine.media.tracking_fusion import fuse_step

def sample_flow(flow, xy):
    h,w = flow.shape[:2]
    valid = np.isfinite(xy).all(1) & (xy[:,0]>=0) & (xy[:,0]<w-1) & (xy[:,1]>=0) & (xy[:,1]<h-1)
    out = np.full_like(xy, np.nan, dtype=np.float32)
    p = xy[valid]
    if len(p):
        d = cv2.remap(flow, p[:,0].astype("float32")[:,None], p[:,1].astype("float32")[:,None], cv2.INTER_LINEAR)[:,0]
        out[valid] = p+d
    valid &= np.isfinite(out).all(1) & (out[:,0]>=0) & (out[:,0]<w) & (out[:,1]>=0) & (out[:,1]<h)
    return out, valid

def release(model):
    del model
    gc.collect()
    import torch
    torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--output", required=True)
    p.add_argument("--tap-checkpoint", required=True)
    p.add_argument("--waft-config", required=True)
    p.add_argument("--waft-checkpoint", required=True)
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--points", type=int, default=128)
    a=p.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(a.video)
    frames=[]
    try:
        for _ in range(a.frames):
            ok,f=cap.read()
            if not ok: break
            frames.append(f)
    finally:
        cap.release()
    if len(frames)<2: raise RuntimeError("insufficient frames")
    h,w=frames[0].shape[:2]
    q=cv2.goodFeaturesToTrack(cv2.cvtColor(frames[0],cv2.COLOR_BGR2GRAY),a.points,.01,8)
    if q is None: raise RuntimeError("no query points")
    q=q.reshape(-1,2)
    tap=TAPNextBackend(a.tap_checkpoint)
    xy=[]; vis=[]
    for i,f in enumerate(frames):
        x,v=tap.step(f,q if i==0 else None)
        xy.append(x); vis.append(v)
    xy=np.asarray(xy); vis=np.asarray(vis)
    np.savez_compressed(out/"tap.npz",xy=xy,visible=vis)
    del tap; release(None)
    waft=WAFTBackend(a.waft_config,a.waft_checkpoint)
    verified=np.zeros_like(vis); residual=np.full(vis.shape,np.nan)
    for i in range(1,len(frames)):
        f=waft.flow(frames[i-1],frames[i])
        pred,valid=sample_flow(f,xy[i-1])
        back=waft.flow(frames[i],frames[i-1])
        returned,bvalid=sample_flow(back,pred)
        valid &= bvalid & (np.linalg.norm(returned-xy[i-1],axis=1)<=3)
        _,_,verified[i],residual[i]=fuse_step(xy[i],vis[i],pred,valid & vis[i-1])
    del waft; release(None)
    np.savez_compressed(out/"fusion.npz",xy=xy,visible=vis,verified=verified,residual=residual)
    glue=LightGlueBackend()
    recovered=np.full_like(xy,np.nan)
    for i in range(1,len(frames)):
        if not np.any(~vis[i] & vis[0]): continue
        src,dst,score=glue.match(frames[0][...,::-1].copy(),frames[i][...,::-1].copy())
        if not len(src): continue
        dist=np.linalg.norm(q[:,None]-src[None],axis=2)
        nearest=dist.argmin(1)
        for j,k in enumerate(nearest):
            if not vis[i,j] and vis[0,j] and dist[j,k]<=2 and score[k]>=.8 and np.sum(nearest==k)==1:
                recovered[i,j]=dst[k]
    np.savez_compressed(out/"recovery_candidates.npz",xy=recovered)
    report={"frames":len(frames),"points":len(q),"source_hw":[h,w],
            "visibility":float(vis.mean()),"verified_fraction":float(verified[1:].mean()),
            "recovery_candidates":int(np.isfinite(recovered).all(2).sum()),
            "limitations":"Single shot only; recovery candidates are not accepted IDs."}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(report)

if __name__=="__main__":
    main()
