import unittest
import numpy as np
from engine.media.attack_masks_v5 import AttackMask


class AttackCases(unittest.TestCase):
    def test_wash(self):
        f=np.zeros((160,320,3),np.uint8)
        f[:,:,0]=255
        f[:,:,1]=230
        f[:,:,2]=np.linspace(32,255,320).astype('uint8')
        self.assertFalse(AttackMask('WATER').step(f).any())

    def test_cut_and_holdout(self):
        f=np.zeros((160,320,3),np.uint8)
        f[30:130,60:200]=(0,192,255)
        f[50:100,100:170]=255
        model=AttackMask('FIRE')
        self.assertTrue(model.step(f).any())
        protect=np.zeros(f.shape[:2],np.uint8)
        protect[:,:120]=1
        m=model.step(f,protect)
        self.assertFalse(m[:,:120].any())
        self.assertTrue(m[:,120:].any())
        self.assertFalse(model.step(f*0,cut=True).any())

    def test_gold(self):
        f=np.zeros((160,320,3),np.uint8)
        f[50:60,:]=(99,240,255)
        self.assertTrue(AttackMask('LIGHTNING').step(f).any())

    def test_refine_rate(self):
        class Predictor:
            calls=0
            def set_image(self,img):self.calls+=1
            def predict(self,**kwargs):return np.ones((1,160,320)),None,None
        p=Predictor()
        f=np.zeros((160,320,3),np.uint8)
        f[20:40,20:100]=(0,189,255)
        f[26:34,30:90]=255
        tracker=AttackMask('FIRE',p)
        for i in range(5):tracker.step(f)
        self.assertEqual(p.calls,2)
