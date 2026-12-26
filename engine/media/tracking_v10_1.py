"""Sparse, bounded point tracking primitives; only NumPy is required.

Rows have at most `budget` slots. IDs are monotonic within a video and
never reused. Slot index is NOT a track ID. All gates use source pixels.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Geometry:
    source_hw: tuple
    work_hw: tuple

    @property
    def scale(self):
        return np.array(self.source_hw[::-1], float) / self.work_hw[::-1]

    def source(self, xy):
        return ((np.asarray(xy, float) + .5) * self.scale - .5).astype(np.float32)

    def distance(self, a, b):
        return np.linalg.norm((np.asarray(a) - np.asarray(b)) * self.scale, axis=-1)

    def inside(self, xy):
        h,w = self.work_hw
        xy = np.asarray(xy)
        return np.isfinite(xy).all(-1) & (xy[...,0] >= 0) & (xy[...,0] <= w-1) & (xy[...,1] >= 0) & (xy[...,1] <= h-1)


def sample_flow(flow, points):
    """Bilinear flow at work coordinates, no extrapolation."""
    flow = np.asarray(flow)
    p = np.asarray(points, np.float32).reshape(-1,2)
    h,w = flow.shape[:2]
    valid = Geometry((h,w),(h,w)).inside(p)
    q = np.full_like(p,np.nan)
    if np.any(valid):
        a = p[valid]; x,y = a.T
        x0,y0 = np.floor(x).astype(int),np.floor(y).astype(int)
        x1,y1 = np.minimum(x0+1,w-1),np.minimum(y0+1,h-1)
        u,v = (x-x0)[:,None],(y-y0)[:,None]
        q[valid] = a + (1-v)*((1-u)*flow[y0,x0]+u*flow[y0,x1]) + v*((1-u)*flow[y1,x0]+u*flow[y1,x1])
    valid &= Geometry((h,w),(h,w)).inside(q)
    q[~valid] = np.nan
    return q,valid


def aligned_previous(previous_ids, current_ids):
    index = {int(k): i for i,k in enumerate(previous_ids) if k >= 0}
    return np.array([index.get(int(k),-1) if k >= 0 else -1 for k in current_ids],int)


def hard_cut(metrics):
    """Color/structure cut plus low-correlation, high-change achromatic cuts.
    Flash/pan false positives remain possible; conservative scene reset is safer
    than silently connecting arbitrary identities across a transition.
    """
    h,c,d = (metrics[k] for k in ('hist_distance','gray_correlation','mean_abs_diff'))
    return bool((metrics['score'] >= .45 and h >= .58 and d >= 22 and c <= .35)
                or (d >= 38 and c <= .08))


class ActiveTracker:
    """TAP adapter with online reseeding. Reset state only when membership changes.

    Reinitialization anchors carried IDs at their *last reported observation*.
    No invisible ID is carried through a reseed or a scene change. A seed is
    an observation, not an independently verified tracking step.
    """
    def __init__(self, model, geometry, candidates, budget=128, interval=8, spacing=12.):
        if budget < 1 or interval < 1 or spacing <= 0:
            raise ValueError('invalid active tracker settings')
        self.model, self.geo, self.candidates = model, geometry, candidates
        self.budget,self.interval,self.spacing = budget,interval,spacing
        self.ids = np.empty(0,np.int64); self.xy = np.empty((0,2),np.float32)
        self.visible = np.empty(0,bool); self.birth = np.empty(0,np.int64)
        self.next_id=0; self.scene=-1; self.since_reset=0

    def _new_points(self, frame, existing):
        raw = np.asarray(self.candidates(frame),np.float32).reshape(-1,2)
        raw = raw[self.geo.inside(raw)]
        # Greedy grid-balanced sampling, distances computed in source pixels.
        from engine.media.tracking_identity import replenish
        # Convert centers to edge-aligned coordinates for the source-space grid.
        p = (raw+.5)*self.geo.scale; e = (existing+.5)*self.geo.scale
        new = replenish(e,p,self.geo.source_hw,self.budget-len(existing),self.spacing)
        return (new/self.geo.scale-.5).astype(np.float32)

    def _reseed(self, frame, index, keep):
        ids,xy,birth = self.ids[keep],self.xy[keep],self.birth[keep]
        new = self._new_points(frame,xy)
        n = len(new)
        if len(ids)==len(self.ids) and n==0 and len(ids)>0:
            self.since_reset=0
            return np.zeros(len(ids),bool)
        self.ids = np.concatenate((ids,np.arange(self.next_id,self.next_id+n,dtype=np.int64)))
        self.next_id += n
        self.birth = np.concatenate((birth,np.full(n,index,np.int64)))
        self.xy = np.concatenate((xy,new),axis=0)
        self.visible = np.ones(len(self.ids),bool)
        if len(self.ids):
            x,v = self.model.step(frame,self.xy.copy())
            if np.asarray(x).shape != self.xy.shape or np.asarray(v).shape != self.visible.shape:
                raise RuntimeError('TAP seed shape mismatch')
        self.since_reset=0
        return np.r_[np.zeros(len(ids),bool),np.ones(n,bool)]

    def step(self, frame, index, cut=False):
        reset = cut or self.scene<0
        if reset:
            self.scene += 1
            self.ids=np.empty(0,np.int64); self.xy=np.empty((0,2),np.float32)
            self.birth=np.empty(0,np.int64);self.visible=np.empty(0,bool)
            seeded = self._reseed(frame,index,np.empty(0,bool))
        else:
            if len(self.ids):
                x,v = self.model.step(frame)
                self.xy = np.asarray(x,np.float32); v=np.asarray(v,bool)
                if self.xy.shape!=(len(self.ids),2) or v.shape!=(len(self.ids),):
                    raise RuntimeError('TAP step shape mismatch')
                self.visible = v & self.geo.inside(self.xy)
            self.since_reset += 1
            seeded=np.zeros(len(self.ids),bool)
            if not len(self.ids) or self.since_reset>=self.interval:
                # Preserve raw missing observations this frame for downstream
                # recovery. Replacements become active on the next frame.
                if len(self.ids)==0:
                    seeded=self._reseed(frame,index,self.visible)
                else:
                    row=self._row(index,seeded)
                    self._pending=(frame,index,self.visible.copy())
                    return row
        return self._row(index,seeded)

    def advance_pending(self):
        """Reseed after exporting the current row. New IDs occupy only free
        slots in the next row; birth anchors are returned as a separate row.
        """
        if not hasattr(self,'_pending'):
            return None
        frame,index,keep=self._pending; del self._pending
        seeded=self._reseed(frame,index,keep)
        return self._row(index,seeded)

    def _row(self,index,seeded):
        n=len(self.ids); b=self.budget
        row={'ids':np.full(b,-1,np.int64),'xy':np.full((b,2),np.nan,np.float32),
             'visible':np.zeros(b,bool),'seeded':np.zeros(b,bool),
             'birth':np.full(b,-1,np.int64),'scene':np.int64(self.scene),'frame':np.int64(index)}
        row['ids'][:n]=self.ids; row['xy'][:n]=self.xy;row['visible'][:n]=self.visible
        row['seeded'][:n]=seeded;row['birth'][:n]=self.birth
        return row


def merge_seed_row(row, seed):
    """Replace retired slots with births in the same frame. Keep retired raw
    observations only when free slots remain. No more than budget active IDs.
    """
    if seed is None: return row
    out={k:v.copy() for k,v in row.items()}
    free=list(np.flatnonzero(~row['visible']))
    for j in np.flatnonzero(seed['seeded']):
        i=free.pop(0)
        for k in ('ids','xy','visible','seeded','birth'):out[k][i]=seed[k][j]
    return out


def validate_pair(previous,current,forward,backward,geo,cycle_px=7.5,agreement_px=7.5):
    n=len(current['ids']); prior=aligned_previous(previous['ids'],current['ids'])
    p=np.full((n,2),np.nan,np.float32)
    ok=(prior>=0)&(previous['scene']==current['scene'])
    if ok.any():
        ok[ok] &= previous['visible'][prior[ok]]
        p[ok]=previous['xy'][prior[ok]]
    q,f=sample_flow(forward,p); back,b=sample_flow(backward,q)
    cycle=geo.distance(back,p); residual=geo.distance(current['xy'],q)
    valid=ok&f&b&np.isfinite(cycle)&(cycle<=cycle_px)
    joint=ok&current['visible']&~current['seeded']
    residual[~joint]=np.nan
    checked=joint&valid
    verified=checked&np.isfinite(residual)&(residual<=agreement_px)
    return dict(prediction=q,flow_valid=valid,cycle=cycle,residual=residual,
                joint=joint,checked=checked,verified=verified)


def recover_pair(previous,current,flow,matches,geo,match_px=5.,score_min=.8,agreement_px=7.5,collision_px=5.):
    """One-frame proposals only. Require unique match, forward/back cycle and
    independent WAFT agreement; do not overwrite TAP-visible observations."""
    src,dst,scores=map(np.asarray,matches); n=len(current['ids'])
    candidate=np.full((n,2),np.nan,np.float32); confidence=np.full(n,np.nan,np.float32)
    accepted=np.zeros(n,bool)
    if not len(src) or previous['scene']!=current['scene']:
        return candidate,confidence,accepted
    prior=aligned_previous(previous['ids'],current['ids'])
    missing=np.flatnonzero((prior>=0)&~current['visible'])
    missing=missing[previous['visible'][prior[missing]]]
    if not len(missing):return candidate,confidence,accepted
    d=geo.distance(previous['xy'][prior[missing],None,:],src[None,:,:])
    nearest=np.argmin(d,axis=1); counts=np.bincount(nearest,minlength=len(src))
    for k,j in enumerate(nearest):
        i=missing[k]
        if counts[j]!=1 or not np.isfinite(d[k,j]) or d[k,j]>match_px or not np.isfinite(scores[j]) or scores[j]<score_min or not geo.inside(dst[j]):continue
        candidate[i]=dst[j];confidence[i]=scores[j]
    proposed=np.flatnonzero(np.isfinite(candidate).all(1))
    active=current['xy'][current['visible']]
    for i in proposed:
        p=candidate[i]
        if not flow['flow_valid'][i] or geo.distance(p,flow['prediction'][i])>agreement_px:continue
        if len(active) and np.any(geo.distance(active,p)<collision_px):continue
        if np.sum(geo.distance(candidate[proposed],p)<collision_px)>1:continue
        accepted[i]=True
    return candidate,confidence,accepted
