"""Bounded reseeding and conservative post-validation identity linkage."""
import cv2
import numpy as np
from engine.media.tracking_v10_1 import ActiveTracker


class GradualTracker(ActiveTracker):
    def _new_points(self, frame, existing):
        points = super()._new_points(frame, existing)
        return points[:self.limit]

    def step(self, frame, index, cut=False):
        reset = cut or self.scene < 0
        self.limit = self.budget if reset else max(1, self.budget // 4)
        if reset:
            self.low = 0
        row = super().step(frame, index, cut)
        count = int(self.visible.sum())
        self.low = self.low + 1 if count < .55*self.budget else 0
        # Give TAP time to recover. Avoid resetting a healthy cohort
        # simply because a handful of observations are missing.
        if self.since_reset and self.low >= 3 and self.since_reset >= 3:
            self._pending = (frame, index, self.visible.copy())
        elif hasattr(self, '_pending') and count >= .9*self.budget:
            del self._pending
            self.since_reset = 0
        return row


def translation(a, b):
    """Only trust a pan when the translated overlap agrees photometrically."""
    if a is None:
        return np.zeros(2), False
    h,w = a.shape
    shift, response = cv2.phaseCorrelate(a.astype('f'), b.astype('f'))
    dx,dy = shift
    if not np.isfinite([dx,dy,response]).all() or response < .35 or abs(dx)>.4*w or abs(dy)>.4*h:
        return np.zeros(2), False
    x,y = round(dx),round(dy)
    src = a[max(0,-y):h-max(0,y),max(0,-x):w-max(0,x)]
    dst = b[max(0,y):h-max(0,-y),max(0,x):w-max(0,-x)]
    if src.std()<8 or cv2.absdiff(src,dst).mean()>14:
        return np.zeros(2), False
    return np.array(shift), True


def motion_frames(stream):
    prev = None
    for i,bgr,edge,flash in stream:
        gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        shift,valid = translation(prev,gray)
        pan = valid and np.linalg.norm(shift)>=.04*min(gray.shape)
        yield i,bgr,None if pan else edge,flash,shift,pan
        prev = gray


def link(d, frames, verified, ttl=12):
    """Only link verified tracklets. Never fill gaps or alter TAP/WAFT evidence."""
    ids = d['ids'].copy()
    birth = d['birth'].copy()
    linked = np.zeros_like(verified)
    bank, aliases = {}, {}
    camera = np.zeros(2)
    for i,bgr in frames:
        if i==0 or d['scene'][i]!=d['scene'][i-1]:
            bank, aliases = {}, {}
            camera[:] = 0
        camera += d['shift'][i]
        gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        bank = {k:v for k,v in bank.items() if i-v[0]<=ttl+1}
        live = set()
        for j in np.flatnonzero(ids[i]>=0):
            raw = int(ids[i,j])
            if raw in aliases:
                ids[i,j],birth[i,j] = aliases[raw]
            live.add(int(ids[i,j]))
        desc = {}
        for j in np.flatnonzero(d['visible'][i]):
            x,y = d['xy'][i,j]
            if min(x,y,gray.shape[1]-1-x,gray.shape[0]-1-y)<8:
                continue
            p = cv2.getRectSubPix(gray,(17,17),(float(x),float(y))).astype('f').ravel()
            if p.std()<12:
                continue
            p -= p.mean()
            desc[j] = p/np.linalg.norm(p)
        old = [k for k in bank if k not in live and i-bank[k][0]>=2]
        new = [j for j in desc if d['seeded'][i,j] and i+1<len(ids)
               and d['scene'][i+1]==d['scene'][i]
               and np.any((d['ids'][i+1]==ids[i,j]) & verified[i+1])]
        if old and new:
            sim = np.stack([bank[k][1] for k in old]) @ np.stack([desc[j] for j in new]).T
            for u,k in enumerate(old):
                last,_,pos,velocity,born = bank[k]
                v = int(sim[u].argmax())
                score = sim[u,v]
                if score<.94 or sim[:,v].argmax()!=u:
                    continue
                if (sim[u]>score-.06).sum()!=1 or (sim[:,v]>score-.06).sum()!=1:
                    continue
                j = new[v]
                prediction = pos + camera + velocity*min(i-last,3)
                if np.linalg.norm(d['xy'][i,j]-prediction)>5+1.5*(i-last):
                    continue
                aliases[int(ids[i,j])] = (k,born)
                ids[i,j],birth[i,j],linked[i,j] = k,born,True
        for j,p in desc.items():
            if not verified[i,j] or d['seeded'][i,j]:
                continue
            k = int(ids[i,j])
            pos = d['xy'][i,j]-camera
            velocity = pos-bank[k][2] if k in bank and bank[k][0]==i-1 else np.zeros(2)
            bank[k] = (i,p,pos,velocity,birth[i,j])
        aliases = {k:v for k,v in aliases.items() if k in d['ids'][i]}
        valid = ids[i,ids[i]>=0]
        if len(set(valid))!=len(valid):
            raise RuntimeError('Duplicate linked identity')
    return ids,birth,linked


def preview(path, frames, info, ids, xy, visible, verified, linked):
    temp = path.with_name('preview.tmp.mp4')
    writer = cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),info['fps'],tuple(info['work_hw'][::-1]))
    if not writer.isOpened():
        raise RuntimeError('MP4 encoder unavailable')
    history = {}
    try:
        for i,bgr in frames:
            next_history = {}
            for j in np.flatnonzero(visible[i]):
                k = int(ids[i,j])
                p = tuple(map(int,np.rint(xy[i,j])))
                color = (255,0,255) if linked[i,j] else ((60,235,60) if verified[i,j] else (0,180,255))
                trail = history.get(k,[])[-10:]+[p]
                next_history[k] = trail
                cv2.polylines(bgr,[np.array(trail,np.int32)],False,color,1,cv2.LINE_AA)
                cv2.circle(bgr,p,3,color,-1)
                if linked[i,j]:
                    cv2.putText(bgr,str(k),p,0,.45,color,1)
            history = next_history
            title = f"F{i+info['start_frame']}  verified {verified[i].sum()}  linked {linked[i].sum()}"
            for c,w in [(0,3),((255,255,255),1)]:
                cv2.putText(bgr,title,(8,22),0,.55,c,w,cv2.LINE_AA)
            writer.write(bgr)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(temp))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(ids) or not cap.read()[0]:
            raise RuntimeError('Incomplete preview')
    finally:
        cap.release()
    temp.replace(path)
