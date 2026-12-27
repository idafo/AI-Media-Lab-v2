"""Reconstructed Colab V22 look. BGR uint8 input, grayscale alpha 0..255.
No segmentation. Orange light is intentional even for non-fire tests.
"""
import numpy as np
import cv2 as cv


class MangaV22:
    def __init__(self,width,height):
        self.size=(width,height)
        self.scale=width/960.
        self.spacing=max(9,int(15*self.scale))
        self.line=max(1,int(2*self.scale))
        self.clahe=cv.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
        y,x=np.indices((height,width),dtype=np.float32)
        self.p1=np.floor(x+.48*y).astype(np.int32)
        self.p2=np.floor(x-.30*y).astype(np.int32)
        diameter=max(9,int(19*self.scale))
        self.expand=cv.getStructuringElement(cv.MORPH_ELLIPSE,(diameter,diameter))

    def apply(self,bgr,mask,phase):
        if bgr.shape!=(self.size[1],self.size[0],3) or mask.ndim!=2:
            raise ValueError('Check frame/mask shape')
        if not mask.any():return bgr.copy()
        alpha=cv.resize(mask.astype('f')/255,self.size,interpolation=cv.INTER_LINEAR).clip(0,1)
        soft=cv.GaussianBlur(alpha,(3,3),.65)
        binary=(alpha>.45).astype('uint8')
        expanded=cv.dilate((alpha>.15).astype("uint8"),self.expand)
        glow=cv.GaussianBlur(expanded.astype('f'),(0,0),15*self.scale)
        halo=np.clip(glow*(1-soft)*1.5,0,1)
        inner=cv.GaussianBlur(alpha,(0,0),10*self.scale)
        inner=np.clip(inner*(1-soft)*.35,0,1)
        gray=self.clahe.apply(cv.cvtColor(bgr,cv.COLOR_BGR2GRAY))
        paper=np.minimum(np.rint(gray.astype('f')/32)*32,255)
        dx=int(phase*3*self.scale)
        hatch=((gray<180)&((self.p1+dx)%self.spacing<self.line)) | (
            (gray<105)&((self.p2-dx)%(2*self.spacing)<self.line))
        paper[hatch]*=.28
        edges=cv.dilate(cv.Canny(gray,75,155),cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))
        paper[edges>0]*=.52
        lines=np.zeros_like(binary)
        contours,_=cv.findContours(binary,cv.RETR_TREE,cv.CHAIN_APPROX_NONE)
        cv.drawContours(lines,contours,-1,255,max(2,round(2*self.scale)),cv.LINE_AA)
        ink=1-cv.GaussianBlur(lines,(3,3),.45).astype('f')*(.94/255)
        result=np.empty_like(bgr)
        for k,(outer,inside) in enumerate(zip((8,105,255),(0,45,65))):
            back=np.minimum(bgr[:,:,k]+halo*(.75*outer)+inner*inside,255)
            result[:,:,k]=np.rint((back*(1-soft)+paper*soft)*ink).clip(0,255).astype('uint8')
        return result
