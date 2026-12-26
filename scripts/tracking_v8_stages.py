"""V8 bounded multi-backend diagnostic. Each stage runs in a fresh process."""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np

def meta(root):
    return json.loads((root/"metadata.json").read_text())

def frame(root,i):
    a=cv2.imread(str(root/"frames"/f"{i:05d}.png"))
    if a is None: raise RuntimeError(f"Missing frame {i}")
    return a

def source_xy(x,working,source):
    h,w=working; sh,sw=source
    return (np.asarray(x,dtype=np.float32)+.5)*np.array([sw/w,sh/h],np.float32)-.5

def prepare(a,r):
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened():raise RuntimeError("Cannot open input video")
    if a.start_frame:cap.set(cv2.CAP_PROP_POS_FRAMES,a.start_frame)
    h0,w0=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    if min(h0,w0)<=0:raise RuntimeError("Invalid source dimensions")
    scale=min(1.,a.max_side/max(h0,w0))
    h,w=max(16,round(h0*scale)),max(16,round(w0*scale))
    (r/"frames").mkdir(exist_ok=True,parents=True)
    count=0;prev=None;cuts=[]
    try:
        for i in range(a.frames):
            ok,bgr=cap.read()
            if not ok:break
            if bgr.shape[:2]!=(h0,w0):raise RuntimeError("Unexpected resolution change")
            if (h,w)!=(h0,w0):bgr=cv2.resize(bgr,(w,h),interpolation=cv2.INTER_AREA)
            gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            if prev is not None:
                d=float(cv2.absdiff(gray,prev).mean())
                cuts.append(d)
                if d>a.cut_diff:break
            if not cv2.imwrite(str(r/"frames"/f"{i:05d}.png"),bgr):
                raise RuntimeError("Could not save frame")
            prev=gray;count+=1
    finally:
        cap.release()
    if count<2:raise RuntimeError("Not enough frames in first shot")
    bgr=frame(r,0)
    q=cv2.goodFeaturesToTrack(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),
        maxCorners=a.points,qualityLevel=.01,minDistance=max(5.,w/150.),blockSize=7)
    if q is None or len(q)<4:raise RuntimeError("Not enough features")
    q=q.reshape(-1,2).astype("float32")
    np.save(r/"query.npy",q)
    info={"video":a.video,"source_hw":[h0,w0],"work_hw":[h,w],
        "fps":fps,"start_frame":a.start_frame,"frames":count,"points":len(q),"sampled_head_only":True,
        "frame_diffs":cuts,"hard_cut_threshold":a.cut_diff,
        "note":"V8 single-shot diagnostic only. No rendering or masks."}
    (r/"metadata.json").write_text(json.dumps(info,indent=2))
    print("Prepared",count,"frames;",len(q),"points",flush=True)

def tap(a,r):
    from engine.media.tracking_neural import TAPNextBackend
    from engine.media.tracking_identity import replenish
    info=meta(r);q=np.load(r/"query.npy")
    model=TAPNextBackend(a.tap_checkpoint,resolution=a.resolution)
    t=info["frames"];h,w=info["work_hw"]
    budget=len(q);capacity=budget*4
    xy=np.full((t,capacity,2),np.nan,np.float32)
    v=np.zeros((t,capacity),bool)
    birth=np.full(capacity,-1,int)
    birth[:budget]=0;next_id=budget
    cohorts=[(0,np.arange(budget),q)]
    # Sequential replay of cohorts avoids concurrent GPU model states.
    while cohorts:
        start,ids,queries=cohorts.pop(0)
        for i in range(start,t):
            x,vis=model.step(frame(r,i),queries if i==start else None)
            if x.shape!=(len(ids),2) or vis.shape!=(len(ids),):
                raise RuntimeError("TAP shape mismatch")
            vis=vis & np.isfinite(x).all(1)&(x[:,0]>=0)&(x[:,0]<w)&(x[:,1]>=0)&(x[:,1]<h)
            xy[i,ids]=x;v[i,ids]=vis
        for i in range(start+4,t,4):
            active=xy[i,v[i]]
            if len(active)>=.65*budget or next_id>=capacity:continue
            raw=cv2.goodFeaturesToTrack(cv2.cvtColor(frame(r,i),cv2.COLOR_BGR2GRAY),
                maxCorners=budget*4,qualityLevel=.01,minDistance=5)
            if raw is None:continue
            new=replenish(active,raw.reshape(-1,2),(h,w),
                min(budget-len(active),capacity-next_id),min_distance=max(5,w/150))
            if len(new)>=4:
                new_ids=np.arange(next_id,next_id+len(new))
                birth[new_ids]=i;next_id+=len(new)
                cohorts.append((i,new_ids,new))
                break
    xy=xy[:,:next_id];v=v[:,:next_id];birth=birth[:next_id]
    np.savez_compressed(r/"tap.npz",xy_work=xy,
        xy_source=source_xy(xy,info["work_hw"],info["source_hw"]),visible=v,
        track_ids=np.arange(next_id),birth_frame=birth)
    print("TAP visible per frame",v.sum(1).tolist(),"unique IDs",next_id,flush=True)

def sample_flow(flow,points):
    h,w=flow.shape[:2]
    p=np.asarray(points,np.float32)
    ok=np.isfinite(p).all(1)&(p[:,0]>=0)&(p[:,1]>=0)&(p[:,0]<w-1)&(p[:,1]<h-1)
    out=np.full_like(p,np.nan)
    if np.any(ok):
        x=p[ok,0].reshape(-1,1);y=p[ok,1].reshape(-1,1)
        delta=cv2.remap(flow,x,y,cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out[ok]=p[ok]+delta[:,0]
    ok &= np.isfinite(out).all(1)&(out[:,0]>=0)&(out[:,1]>=0)&(out[:,0]<w)&(out[:,1]<h)
    return out,ok

def waft(a,r):
    sys.path.insert(0,str(Path(a.waft_repo).resolve()))
    from engine.media.tracking_neural import WAFTBackend
    from engine.media.tracking_fusion import fuse_step
    info=meta(r);data=np.load(r/"tap.npz")
    xy=data["xy_work"];visible=data["visible"]
    model=WAFTBackend(a.waft_config,a.waft_checkpoint)
    verified=np.zeros_like(visible,bool)
    residual=np.full(visible.shape,np.nan,np.float32)
    cycle=np.full(visible.shape,np.nan,np.float32)
    predictions=np.full_like(xy,np.nan)
    prediction_valid=np.zeros_like(visible)
    for i in range(1,info["frames"]):
        first=frame(r,i-1);second=frame(r,i)
        forward=model.flow(first,second)
        predicted,good=sample_flow(forward,xy[i-1])
        backward=model.flow(second,first)
        returned,backgood=sample_flow(backward,predicted)
        err=np.linalg.norm(returned-xy[i-1],axis=1)
        valid=good&backgood&visible[i-1]&(err<=a.fb_px)
        _,_,passed,res=fuse_step(xy[i],visible[i],predicted,valid,
                                  tolerance_px=a.tolerance_px)
        verified[i]=passed;residual[i]=res;cycle[i]=err
        predictions[i]=predicted;prediction_valid[i]=valid
        print("WAFT",i,"/",info["frames"]-1,"verified",int(passed.sum()),flush=True)
    np.savez_compressed(r/"fusion.npz",xy_work=xy,
        xy_source=source_xy(xy,info["work_hw"],info["source_hw"]),
        visible=visible,verified=verified,residual_work_px=residual,
        flow_cycle_work_px=cycle,flow_prediction=predictions,flow_valid=prediction_valid)

def glue(a,r):
    from engine.media.tracking_lightglue import LightGlueBackend
    info=meta(r);d=np.load(r/"tap.npz")
    xy=d["xy_work"];visible=d["visible"]
    model=LightGlueBackend()
    found=np.full_like(xy,np.nan);conf=np.full(visible.shape,np.nan,np.float32)
    anchors=np.full(visible.shape,-1,int)
    for i in range(1,info["frames"]):
        missing=np.flatnonzero(~visible[i]&visible[:i].any(0))
        if not len(missing):continue
        second=cv2.cvtColor(frame(r,i),cv2.COLOR_BGR2RGB)
        # Match against recent frames, not exclusively frame zero.
        for k in sorted(set([max(0,i-1),max(0,i-4),max(0,i-8)]),reverse=True):
            ids=missing[visible[k,missing]&~np.isfinite(found[i,missing]).all(1)]
            if not len(ids):continue
            first=cv2.cvtColor(frame(r,k),cv2.COLOR_BGR2RGB)
            src,dst,scores=model.match(first,second)
            if not len(src):continue
            dist=np.linalg.norm(xy[k,ids,None]-src[None],axis=-1)
            nearest=dist.argmin(1);unique=np.bincount(nearest,minlength=len(src))
            for j,m in enumerate(nearest):
                if dist[j,m]<=a.glue_px and scores[m]>=a.glue_score and unique[m]==1:
                    found[i,ids[j]]=dst[m];conf[i,ids[j]]=scores[m];anchors[i,ids[j]]=k
    np.savez_compressed(r/"recovery_candidates.npz",xy_work=found,
        xy_source=source_xy(found,info["work_hw"],info["source_hw"]),score=conf,anchor_frame=anchors)
    print("Unverified recovery candidates",int(np.isfinite(found).all(2).sum()),flush=True)

def finalize(a,r):
    from engine.media.tracking_identity import recovery_gate
    info=meta(r);d=np.load(r/"tap.npz");f=np.load(r/"fusion.npz")
    g=np.load(r/"recovery_candidates.npz")
    xy=d["xy_work"].copy();visible=d["visible"].copy()
    accepted=np.zeros_like(visible)
    # Only one-frame gaps have independent WAFT evidence in this audit.
    # Longer gaps remain proposals rather than invented identities.
    for i in range(1,len(xy)):
        ids=np.flatnonzero(~visible[i]&f["flow_valid"][i]&
            (g["anchor_frame"][i]==i-1))
        if not len(ids):continue
        proposed=g["xy_work"][i,ids]
        error=np.linalg.norm(proposed-f["flow_prediction"][i,ids],axis=1)
        keep=recovery_gate(ids,proposed,g["score"][i,ids],
            f["flow_cycle_work_px"][i,ids],error,
            max_cycle=a.fb_px,max_disagreement=a.tolerance_px)
        # Reject collisions with already visible points and other proposals.
        for j in np.flatnonzero(keep):
            active=xy[i,visible[i]]
            if len(active) and np.min(np.linalg.norm(active-proposed[j],axis=1))<2:continue
            if np.sum(np.linalg.norm(proposed-proposed[j],axis=1)<2)>1:continue
            idx=ids[j];xy[i,idx]=proposed[j];visible[i,idx]=True;accepted[i,idx]=True
    np.savez_compressed(r/"final_tracks.npz",xy_work=xy,
        xy_source=source_xy(xy,info["work_hw"],info["source_hw"]),
        visible=visible,verified=f["verified"]|accepted,recovered=accepted,
        track_ids=d["track_ids"],birth_frame=d["birth_frame"])
    print("Independently corroborated recoveries",int(accepted.sum()),flush=True)

def report(a,r):
    info=meta(r)
    status=json.loads((r/"stages.json").read_text()) if (r/"stages.json").exists() else {}
    result={"metadata":info,"stages":status,
        "limitations":["Single head shot, not universal video benchmark",
        "No external ground truth: agreement != pixel accuracy",
        "Only independently corroborated one-frame recoveries are accepted",
        "No masks, full renders, or source modification"]}
    if (r/"tap.npz").exists():
        d=np.load(r/"tap.npz");result["tap_visible"]=float(d["visible"][:,:info["points"]].mean())
        result["visible_per_frame"]=d["visible"].sum(1).tolist()
        result["unique_track_ids"]=int(d["visible"].shape[1])
    if (r/"fusion.npz").exists():
        d=np.load(r/"fusion.npz")
        result["verified_per_frame"]=d["verified"].sum(1).tolist()
        eligible=d["visible"][1:] & d["visible"][:-1]
        result["verified_fraction_of_joint_visible"]=float(d["verified"][1:].sum()/max(1,eligible.sum()))
        vals=d["residual_work_px"];vals=vals[np.isfinite(vals)]
        result["median_residual_work_px"]=float(np.median(vals)) if len(vals) else None
    if (r/"recovery_candidates.npz").exists():
        d=np.load(r/"recovery_candidates.npz")
        result["unverified_recovery_candidates"]=int(np.isfinite(d["xy_work"]).all(2).sum())
    if (r/"final_tracks.npz").exists():
        d=np.load(r/"final_tracks.npz")
        result["accepted_recoveries"]=int(d["recovered"].sum())
        result["final_verified_per_frame"]=d["verified"].sum(1).tolist()
        v=d["visible"]; birth=d["birth_frame"]; eligible=np.arange(len(v))[:,None]>=birth[None,:]
        result["post_birth_visibility"]=float(v.sum()/max(1,eligible.sum()))
        result["mean_visible_points"]=float(v.sum(1).mean())
        result["mean_verified_points"]=float(d["verified"][1:].sum(1).mean())
        runs=np.zeros(v.shape[1],int); longest=runs.copy()
        for row in v:
            runs=np.where(row,runs+1,0);longest=np.maximum(longest,runs)
        result["median_contiguous_lifetime_sec"]=float(np.median(longest)/max(info["fps"],1e-6))
        result["initial_cohort_end_survival"]=float(v[-1,:info["points"]].mean())
    (r/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print("Report saved",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",required=True,choices=["prepare","tap","waft","glue","finalize","report"])
    p.add_argument("--output",required=True)
    p.add_argument("--video",default="")
    p.add_argument("--frames",type=int,default=24)
    p.add_argument("--start-frame",type=int,default=0)
    p.add_argument("--max-side",type=int,default=768)
    p.add_argument("--points",type=int,default=128)
    p.add_argument("--cut-diff",type=float,default=48)
    p.add_argument("--tap-checkpoint",default="")
    p.add_argument("--resolution",type=int,default=512)
    p.add_argument("--waft-repo",default="")
    p.add_argument("--waft-config",default="")
    p.add_argument("--waft-checkpoint",default="")
    p.add_argument("--fb-px",type=float,default=3)
    p.add_argument("--tolerance-px",type=float,default=3)
    p.add_argument("--glue-px",type=float,default=2)
    p.add_argument("--glue-score",type=float,default=.8)
    a=p.parse_args()
    if a.frames<2 or a.frames>240 or a.max_side<128 or a.points<4:p.error("Invalid diagnostic settings")
    root=Path(a.output);root.mkdir(exist_ok=True,parents=True)
    {"prepare":prepare,"tap":tap,"waft":waft,"glue":glue,"finalize":finalize,"report":report}[a.stage](a,root)

if __name__=="__main__":main()
