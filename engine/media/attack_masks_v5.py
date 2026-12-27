"""Reconstructed V5 fire proposals plus conservative CPU extensions.
OpenCV BGR, intended work size 960x540. SAM2 predictor is optional.
"""
import cv2 as cv
import numpy as np


def clean(region,seeds,area=44):
    reg=cv.morphologyEx(region.astype('uint8'),cv.MORPH_CLOSE,
                        cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))
    n,l,stats,_=cv.connectedComponentsWithStats(reg)
    counts=np.bincount(l[seeds],minlength=n)
    ok=(stats[:,4]>=area)&(counts>=5)
    ok[0]=False
    return ok[l]


def propose(frame,kind):
    h,s,v=cv.split(cv.cvtColor(frame,cv.COLOR_BGR2HSV))
    b,g,r=[x.astype('f') for x in cv.split(frame)]
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    white=(v>225)&(s<68)
    zero=np.zeros_like(v,dtype=bool)
    if white.mean()>.62:return zero,zero
    def near(mask,radius):
        return cv.boxFilter(mask.astype('f'),-1,(radius*2+1,)*2,normalize=False)>2
    if kind=='FIRE':
        warm=((h<36)|(h>173))&(v>170)&((r-b)>255*.22)&(s>65)
        seed=warm&(g>137)&(r>223)
        core=white&near(warm,28)
        # Exclude dark red clothing and low-energy ambient bloom.
        body=warm&(g>146)&(r>223)&near(seed,6)
        return (body|core)&near(core|(warm&(g>215)),6),seed&body
    if kind not in ('WATER','LIGHTNING'):raise ValueError(kind)
    # A bright cyan wash alone is not evidence of a blade or slash.
    cyan=(h>=78)&(h<=(101 if kind=='WATER' else 117))&(s>39)&(v>192)&(b-r>37)
    grad=cv.morphologyEx(gray,cv.MORPH_GRADIENT,np.ones((5,5),np.uint8))
    strong=grad>65
    texture=cv.boxFilter(strong.astype('f'),-1,(19,19))
    ridge=gray.astype('f')-cv.GaussianBlur(gray,(0,0),12).astype('f')
    if kind=='WATER':
        # White highlights and cyan strokes must have local structure.
        base=(cyan&(g>160))|(white&near(cyan,20))
        peak=cv.morphologyEx(gray,cv.MORPH_TOPHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(25,25)))
        seed=base&(gray>182)&(peak>30)&(texture>.22)&(ridge>19)
        support=(texture>.12)&(ridge>3)
        region=base&support&near(seed,10)
        region=cv.morphologyEx(region.astype("uint8"),cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))>0
        return region&(v>175)&near(seed,9),seed
    gold=(h>=17)&(h<=38)&(v>235)&(s>28)&(g>183)
    base=cyan|gold
    core=white&near(base,18)
    seed=(core|base)&(gray>192)&(ridge>16)
    return (core|base)&(gray>138)&near(seed,12),seed


def refine_sam2(predictor,bgr,proposal):
    """Use a SAM2ImagePredictor to veto spill. Reject unrelated proposals."""
    predictor.set_image(cv.cvtColor(bgr,cv.COLOR_BGR2RGB))
    n,l,stats,_=cv.connectedComponentsWithStats(proposal.astype('uint8'))
    result=proposal.copy()
    for k in (np.argsort(-stats[1:,4])[:5]+1):
        if stats[k,4]<150:continue
        region=l==k
        dist=cv.distanceTransform(region.astype('uint8'),cv.DIST_L2,3)
        y,x=np.unravel_index(dist.argmax(),dist.shape)
        masks,_,_=predictor.predict(point_coords=np.float32([[x,y]]),
                                  point_labels=np.array([1]),multimask_output=True)
        masks=np.asarray(masks)>0
        overlaps=(masks&region).sum((1,2))/(masks|region).sum((1,2))
        j=overlaps.argmax()
        if overlaps[j]>.48:result[region]=masks[j][region]
    return result


class AttackMask:
    def __init__(self,kind,predictor=None):
        self.kind=kind
        self.predictor=predictor
        self.last=None
        self.i=0

    def step(self,frame,protect=None,cut=False):
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        proposal,seeds=propose(frame,self.kind)
        minimum=420 if self.kind=="WATER" else 115 if self.kind=="FIRE" else 44
        mask=clean(proposal,seeds,minimum)
        reset=cut or self.last is None or cv.absdiff(gray,self.last).mean()>30
        if not reset and mask.any() and self.prev.any():
            flow=cv.calcOpticalFlowFarneback(gray,self.last,None,.5,3,17,3,5,1.2,0)
            warp=cv.remap(self.prev,self.grid+flow,None,cv.INTER_NEAREST)>0
            # Reuse support only where the current frame still has evidence.
            stable=warp&proposal
            mask=clean((mask|stable)&(seeds|warp|(cv.boxFilter(mask.astype('f'),-1,(7,7))>.29)),seeds,minimum)
        if self.predictor is not None and mask.any() and (reset or self.i%4==0):
            mask=refine_sam2(self.predictor,frame,mask)
        if protect is not None:
            if protect.shape!=gray.shape:raise ValueError('Misaligned holdout')
            mask[protect>0]=False
        if self.last is None:
            self.grid=np.indices(gray.shape,dtype='f')[::-1].transpose(1,2,0).copy()
        self.prev=mask.astype('uint8')
        self.last=gray
        self.i+=1
        return self.prev*255
