"""Class-conditioned attack mattes and masked manga compositing. BGR uint8."""
import cv2 as cv
import numpy as np


def matte(frame, element):
    h,w=frame.shape[:2]
    scale=max(.5,w/960)
    hue,s,v=cv.split(cv.cvtColor(frame,cv.COLOR_BGR2HSV))
    if element=='FIRE':
        warm=(hue<=36)|(hue>=174)
        seeds=warm & (s>138)&(v>220)&(hue>=6)&(hue<36)
        body=warm & (s>105)&(v>138)
    elif element in ('LIGHTNING','WATER'):
        water=element=='WATER'
        blue=(hue>=78)&(hue<=(96 if water else 130))
        seeds=blue & (s>70)&(v>207)
        body=blue & (s>40)&(v>(137 if water else 122))
    else:
        raise ValueError(element)
    def grow(a,r):
        n=max(1,round(scale*r))
        return cv.dilate(a.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,2*n+1)))>0
    # Admit white-hot interiors only near chromatic support.
    white=(s<90)&(v>216)&grow(body,8 if element=="WATER" else 32)
    domain=body | white
    if element=="FIRE":domain &= grow(seeds,14) | white
    labels_n,labels,stats,_=cv.connectedComponentsWithStats(np.ascontiguousarray(grow(domain,1), dtype=np.uint8))
    hits=np.bincount(labels[seeds],minlength=labels_n)
    allowed=(hits>=max(3,round(5*scale**2))) & (stats[:,4]>=20*scale**2)
    allowed[0]=False
    region=domain & allowed[labels]
    if not region.any():return np.zeros((h,w),np.uint8)
    # Reject flat blue skies / orange walls lacking highlights or texture.
    gradient=cv.morphologyEx(v,cv.MORPH_GRADIENT,np.ones((5,5),np.uint8))
    detail=grow((gradient>25)|white,18)
    if element!="WATER":region &= detail
    alpha=cv.GaussianBlur(region.astype('f'),(0,0),max(.6,scale*.65))
    return np.where(region,np.clip(alpha*335,0,255),0).astype('uint8')


def tracked_alpha(alpha,previous,tracks,i):
    if i==0 or previous is None or tracks['scene_id'][i]!=tracks['scene_id'][i-1]:
        return alpha
    before={k:p for k,p,ok in zip(tracks['track_ids'][i-1],tracks['xy_source'][i-1],tracks['visible'][i-1]) if ok and k>=0}
    h,w=alpha.shape
    pairs=[]
    for k,p,ok in zip(tracks['track_ids'][i],tracks['xy_source'][i],tracks['verified'][i]):
        if ok and k in before and np.isfinite(p).all():
            x,y=np.rint(p).astype(int)
            if 0<=x<w and 0<=y<h and alpha[y,x]>0:
                pairs.append(p-before[k])
    if len(pairs)<3:return alpha
    delta=np.median(pairs,axis=0)
    if not np.isfinite(delta).all() or np.median(np.linalg.norm(pairs-delta,axis=1))>.009*w:
        return alpha
    warp=cv.warpAffine(previous,np.float32([[1,0,delta[0]],[0,1,delta[1]]]),(w,h))
    # A track cannot paint outside current support or erase a fresh attack.
    mixed=cv.addWeighted(alpha,.72,warp,.28,0)
    return np.where((alpha>0)&(warp>0),mixed,alpha).astype('uint8')


class ElementManga:
    def __init__(self):
        self.prev=None
        self.shape=None

    def apply(self,bgr,element,*,tracks=None,index=0,attack=None,protect=None):
        h,w=bgr.shape[:2]
        alpha=matte(bgr,element) if attack is None else attack.copy()
        if alpha.shape!=(h,w) or alpha.dtype!=np.uint8:raise ValueError('Expected source-size uint8 alpha')
        if protect is not None:
            if protect.shape!=alpha.shape:raise ValueError('Invalid holdout')
            alpha[protect>0]=0
        if tracks is not None:
            alpha=tracked_alpha(alpha,self.prev,tracks,index)
        self.prev=alpha
        out=bgr.copy()
        if not alpha.any():return out,alpha
        if self.shape!=(h,w):
            self.shape=(h,w)
            y,x=np.indices((h,w),dtype='f')*(960/w)
            self.screen=(np.cos(1.34*x+.67*y)+np.cos(1.34*y-.67*x))*36+145
            self.hatch=((x+1.6*y)%8)<1.4
        gray=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
        val=cv.cvtColor(bgr,cv.COLOR_BGR2HSV)[:,:,2]
        luma=cv.addWeighted(gray,.76,val,.24,0)
        low,high=np.percentile(luma[alpha>0],[4,97])
        tone=np.clip((luma.astype('f')-low)*215/max(high-low,70)+35,0,255)
        tone[luma>=243]=255
        paper=np.interp(tone,[0,45,94,152,214,255],[5,18,125,223,248,255])
        paper-=np.clip((self.screen-tone)*6,0,115)
        paper[self.hatch & (tone<128)]-=62
        width=max(1,round(w/1200))
        kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(width*2+1,)*2)
        edges=cv.Canny(cv.GaussianBlur(gray,(3,3),0),52,126)
        line=cv.dilate(edges,kernel)>0
        rim=cv.erode(alpha,kernel)<50
        paper[line]=14
        paper[rim]=7
        a=alpha.astype('f')/255
        use=alpha>0
        out[use]=np.rint(bgr[use]*(1-a[use,None])+np.clip(paper[use,None],0,255)*a[use,None]).astype('uint8')
        return out,alpha
