"""V10.3 native-FPS stages. Separate processes keep the T4 memory bounded."""
import argparse
import json
from pathlib import Path
import os
import sys
import time
import numpy as np
from engine.media.tracking_v10_1 import (Geometry, merge_seed_row,
    validate_pair, recover_pair, aligned_previous)


from engine.media.tracking_v10_2 import guarded_frames, combine, gaps


from engine.media.tracking_v10_3 import GradualTracker, motion_frames, link, preview

def atomic_json(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def atomic_npz(path, **data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def read_npz(path):
    with np.load(path,allow_pickle=False) as d:return dict(d)


def video_info(a):
    import cv2
    cap=cv2.VideoCapture(a.video)
    try:
        if not cap.isOpened():raise RuntimeError('Cannot open '+a.video)
        h,w=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if min(h,w)<1 or not np.isfinite(fps) or fps<=0:raise RuntimeError('Invalid source metadata')
        scale=min(1.,a.max_side/max(h,w)); work=(max(1,round(h*scale)),max(1,round(w*scale)))
        return {'video':a.video,'source_hw':[h,w],'work_hw':list(work),'fps':fps,
                'source_frame_count':int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'start_frame':a.start_frame,'max_frames':a.frames,'budget':a.points,
                'reseed_interval':a.interval,'thresholds_source_px':{
                  'cycle':a.cycle_px,'agreement':a.agreement_px,'match':a.match_px,'spacing':a.spacing},
                'tracking_format':'row_slots_v1; ids are video-local; -1 is empty'}
    finally:cap.release()


def frames(a,info,count=None):
    import cv2
    cap=cv2.VideoCapture(a.video)
    try:
        if not cap.isOpened():raise RuntimeError('Cannot reopen '+a.video)
        if a.start_frame and not cap.set(cv2.CAP_PROP_POS_FRAMES,a.start_frame):raise RuntimeError('Cannot seek source')
        h,w=info['work_hw']; i=0
        while (count is None or i<count) and (a.frames==0 or i<a.frames):
            ok,bgr=cap.read()
            if not ok:break
            if list(bgr.shape[:2])!=info['source_hw']:raise RuntimeError('Resolution changed mid-video')
            if (h,w)!=bgr.shape[:2]:bgr=cv2.resize(bgr,(w,h),interpolation=cv2.INTER_AREA)
            yield i,bgr
            i+=1
        if count is not None and i!=count:raise RuntimeError(f'Decode truncated: {i}/{count}')
    finally:cap.release()


def geometry(info):return Geometry(tuple(info['source_hw']),tuple(info['work_hw']))


def stack(rows):return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def frame_at(data,i):return {k:data[k][i] for k in ('ids','xy','visible','seeded','birth','scene','frame')}


def run_tap(a,r,model=None,candidate_fn=None,metrics_fn=None):
    if model is None:
        from engine.media.tracking_neural import TAPNextBackend
        model=TAPNextBackend(a.tap_checkpoint,resolution=512)
    info=video_info(a); geo=geometry(info)
    def candidates(bgr):
        import cv2
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        raw=cv2.goodFeaturesToTrack(gray,maxCorners=a.points*4,qualityLevel=.01,
            minDistance=max(1.,a.spacing/max(geo.scale)/2),blockSize=7)
        return np.empty((0,2),np.float32) if raw is None else raw.reshape(-1,2)
    if metrics_fn is None:
        from engine.media.tracking_validation import transition_metrics
        metrics_fn=transition_metrics
    tracker=GradualTracker(model,geo,candidate_fn or candidates,a.points,a.interval,a.spacing)
    rows=[]; cuts=[]; flashes=[]; pans=[]
    for i,bgr,metrics,flash,shift,pan in motion_frames(guarded_frames(frames(a,info),metrics_fn)):
        if pan:pans.append(i+a.start_frame)
        cut=metrics is not None
        if flash:flashes.append(i+a.start_frame)
        if cut:cuts.append({'frame':i+a.start_frame,**metrics})
        row=tracker.step(bgr,i,cut)
        row=merge_seed_row(row,tracker.advance_pending()); row['shift']=shift; rows.append(row)
        if i%4==0 or cut:print(f'TAP {i+1}: scene={tracker.scene} visible={row["visible"].sum()} IDs={tracker.next_id}',flush=True)
    if len(rows)<2:raise RuntimeError('Less than two decoded frames')
    if not any(row['visible'].any() for row in rows):raise RuntimeError('No point features in sample')
    info.update(frames=len(rows),cuts=cuts,pan_frames=pans,suppressed_flash_frames=flashes,scenes=tracker.scene+1,unique_ids=tracker.next_id)
    data=stack(rows); data['xy_source']=geo.source(data['xy'])
    atomic_npz(r/'tap.npz',**data);atomic_json(r/'metadata.json',info)


def run_waft(a,r,model=None):
    info=json.loads((r/'metadata.json').read_text()); d=read_npz(r/'tap.npz'); geo=geometry(info)
    t,b=d['ids'].shape
    if model is None:
        sys.path.insert(0,str(Path(a.waft_repo).resolve()))
        from engine.media.tracking_neural import WAFTBackend
        config,checkpoint=map(os.path.abspath,(a.waft_config,a.waft_checkpoint))
        original=os.getcwd()
        try:
            os.chdir(a.waft_repo)  # upstream opens depth-anything-ckpts relative to cwd
            model=WAFTBackend(config,checkpoint)
        finally:
            os.chdir(original)
    out={k:np.zeros((t,b),bool) for k in ('flow_valid','joint','checked','verified')}
    out.update(prediction=np.full((t,b,2),np.nan,np.float32),cycle=np.full((t,b),np.nan,np.float32),residual=np.full((t,b),np.nan,np.float32))
    out['reverse_valid']=np.zeros((t,b),bool)
    out['reverse_prediction']=np.full((t,b,2),np.nan,np.float32)
    # The entire WAFT stage is resumable at 8-frame boundaries. The previous
    # source frame is decoded again; the model has no recurrent state.
    partial=r/'waft_partial.npz'; start=1
    if partial.exists():
        saved=read_npz(partial); start=int(saved.pop('next_frame'))
        if not 1<=start<=t or any(saved[k].shape!=v.shape for k,v in out.items()):raise RuntimeError('Invalid WAFT checkpoint')
        out=saved; print('WAFT resume at',start,flush=True)
    prev=None
    for i,bgr in frames(a,info,t):
        if i>=start and d['scene'][i]==d['scene'][i-1]:
            prevrow,row=frame_at(d,i-1),frame_at(d,i)
            prior=aligned_previous(prevrow['ids'],row['ids'])
            shared=prior>=0
            if shared.any() and (prevrow['visible'][prior[shared]].any() or row['visible'][shared].any()):
                f=model.flow(prev,bgr); back=model.flow(bgr,prev)
                result=validate_pair(prevrow,row,f,back,geo,a.cycle_px,a.agreement_px)
                for k,v in result.items():out[k][i]=v
                reverse=validate_pair(row,prevrow,back,f,geo,a.cycle_px,a.agreement_px)
                out['reverse_valid'][i-1]=reverse['flow_valid']
                out['reverse_prediction'][i-1]=reverse['prediction']
        if i>=start:
            print(f'WAFT {i}/{t-1}: verified={out["verified"][i].sum()} checked={out["checked"][i].sum()}',flush=True)
            if i%8==0:atomic_npz(partial,next_frame=np.int64(i+1),**out)
        prev=bgr
    atomic_npz(r/'waft.npz',**out)
    # Keep partial until driver has committed stage marker; next run can use it.


def run_glue(a,r,model=None):
    info=json.loads((r/'metadata.json').read_text()); d=read_npz(r/'tap.npz'); f=read_npz(r/'waft.npz');geo=geometry(info)
    if model is None:
        from engine.media.tracking_lightglue import LightGlueBackend
        model=LightGlueBackend()
    t,b=d['ids'].shape
    candidate=np.full((t,b,2),np.nan,np.float32); score=np.full((t,b),np.nan,np.float32); accepted=np.zeros((t,b),bool)
    added=np.zeros_like(accepted); conflicts=np.zeros_like(accepted)
    prev=None
    gates=(a.match_px,a.glue_score,a.agreement_px,a.match_px)
    for i,bgr in frames(a,info,t):
        if i and d['scene'][i]==d['scene'][i-1]:
            p,row=frame_at(d,i-1),frame_at(d,i)
            forward=(~row['visible'] & f['flow_valid'][i]).any()
            backward=(~p['visible'] & f['reverse_valid'][i-1]).any()
            if forward or backward:
                src,dst,scores=model.match(np.ascontiguousarray(prev[...,::-1]),np.ascontiguousarray(bgr[...,::-1]))
                if forward:
                    candidate[i],score[i],accepted[i]=recover_pair(p,row,{k:v[i] for k,v in f.items()},
                        (src,dst,scores),geo,*gates)
                if backward:
                    flow={'flow_valid':f['reverse_valid'][i-1],'prediction':f['reverse_prediction'][i-1]}
                    rev=recover_pair(row,p,flow,(dst,src,scores),geo,*gates)
                    added[i-1],conflicts[i-1]=combine(candidate[i-1],score[i-1],accepted[i-1],rev,geo,a.match_px)
        if i%8==0 or i==t-1:print(f'LightGlue {i+1}/{t}: recovered so far={accepted.sum()}',flush=True)
        prev=bgr
    atomic_npz(r/'glue.npz',candidate_work=candidate,candidate_source=geo.source(candidate),score=score,accepted=accepted,reverse_added=added,conflicts=conflicts)


def report(a,r):
    info=json.loads((r/'metadata.json').read_text());geo=geometry(info)
    d=read_npz(r/'tap.npz');f=read_npz(r/'waft.npz');g=read_npz(r/'glue.npz')
    accepted=g['accepted'];xy=d['xy'].copy();xy[accepted]=g['candidate_work'][accepted]
    visible=d['visible']|accepted;verified=f['verified']|accepted
    raw_ids=d['ids']
    d['ids'],d['birth'],linked=link(d,frames(a,info,len(visible)),f['verified'])
    preview(r/'preview.mp4',frames(a,info,len(visible)),info,d['ids'],xy,visible,verified,linked)
    atomic_npz(r/'final_tracks.npz',raw_track_ids=raw_ids,reidentified=linked,track_ids=d['ids'],birth_frame=d['birth']+np.where(d['birth']>=0,a.start_frame,0),
        frame_index=d['frame']+a.start_frame,scene_id=d['scene'],xy_work=xy,xy_source=geo.source(xy),
        tap_visible=d['visible'],visible=visible,verified=verified,recovered=accepted,reverse_added=g["reverse_added"],seeded=d['seeded'],
        tap_xy_work=d['xy'],tap_xy_source=d['xy_source'],residual_source_px=f['residual'],flow_cycle_source_px=f['cycle'])
    # Measure contiguous visible life by ID, not array slot.
    best={};running={};scene_stats=[]
    for i in range(len(visible)):
        active={int(k) for k in d['ids'][i,visible[i]]};running={k:running.get(k,0)+1 for k in active}
        for k,n in running.items():best[k]=max(n,best.get(k,0))
    for scene in np.unique(d['scene']):
        indices=np.flatnonzero(d['scene']==scene); first,last=indices[0],indices[-1]
        start_ids=set(d['ids'][first,visible[first]]); end_ids=set(d['ids'][last,visible[last]])
        scene_stats.append({'scene':int(scene),'start_frame':int(first+a.start_frame),'frames':len(indices),
          'initial_cohort_end_survival':len(start_ids&end_ids)/len(start_ids) if start_ids else None})
    residual=f['residual'][np.isfinite(f['residual'])]; checked=int(f['checked'].sum());joint=int(f['joint'].sum())
    result={'metadata':info,'unique_track_ids':len(best),'max_active_points':int(visible.sum(1).max()),
        'mean_visible_points':float(visible.sum(1).mean()),'mean_verified_points':float(verified.sum(1).mean()),
        'joint_tap_observations':joint,'cycle_checked_observations':checked,
        'verified_tap_observations':int(f['verified'].sum()),'verified_fraction_of_joint_visible':int(f['verified'].sum())/joint if joint else None,
        'verified_fraction_of_cycle_checked':int(f['verified'].sum())/checked if checked else None,
        'median_residual_source_px':float(np.median(residual)) if len(residual) else None,
        'accepted_recoveries':int(accepted.sum()),'recovery_candidates':int(np.isfinite(g['candidate_work']).all(-1).sum()),
        'median_contiguous_lifetime_sec':float(np.median(list(best.values()))/info['fps']) if best else None,
        'scene_stats':scene_stats,'visible_per_frame':visible.sum(1).tolist(),'verified_per_frame':verified.sum(1).tolist(),
        'limitations':['Agreement is not ground truth or segmentation quality.','Reseeding uses TAP last reported positions; invisible IDs can retire at reseed.',
            'LightGlue recoveries are one-frame observations, not fed back into TAP recurrence.','Scene cuts are heuristic; flashes/pans can split tracks.',
            'No masks, source modification, or video rendering.']}
    seeds=d['seeded'].sum(1)
    result.update(reidentified=int(linked.sum()),raw_ids=int(info['unique_ids']),
        max_midscene_births=int(seeds[1:][np.diff(d['scene'])==0].max(initial=0)),
        births_per_frame=seeds.tolist(),
        near_full_resets=int(((seeds[1:]>=.9*info['budget']) & (np.diff(d['scene'])==0)).sum()))
    result.update(gaps(d['scene'],verified,a.start_frame))
    result.update(reverse_recoveries=int(g['reverse_added'].sum()),rejected_conflicts=int(g['conflicts'].sum()))
    atomic_json(r/'report.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('metadata','scene_stats','visible_per_frame','verified_per_frame','limitations')},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('tap','waft','glue','report'))
    p.add_argument('--output',required=True);p.add_argument('--video',required=True)
    p.add_argument('--frames',type=int,default=96);p.add_argument('--start-frame',type=int,default=0)
    p.add_argument('--max-side',type=int,default=768);p.add_argument('--points',type=int,default=128);p.add_argument('--interval',type=int,default=8)
    p.add_argument('--spacing',type=float,default=12.);p.add_argument('--cycle-px',type=float,default=7.5);p.add_argument('--agreement-px',type=float,default=7.5)
    p.add_argument('--match-px',type=float,default=5.);p.add_argument('--glue-score',type=float,default=.8)
    p.add_argument('--tap-checkpoint',default='');p.add_argument('--waft-repo',default='');p.add_argument('--waft-config',default='');p.add_argument('--waft-checkpoint',default='')
    a=p.parse_args()
    if a.frames<0 or a.frames==1 or a.start_frame<0 or a.max_side<128 or a.points<4 or a.interval<1 or min(a.spacing,a.cycle_px,a.agreement_px,a.match_px)<=0 or not 0<=a.glue_score<=1:p.error('Invalid settings')
    r=Path(a.output);r.mkdir(parents=True,exist_ok=True)
    {'tap':run_tap,'waft':run_waft,'glue':run_glue,'report':report}[a.stage](a,r)

if __name__=='__main__':main()
