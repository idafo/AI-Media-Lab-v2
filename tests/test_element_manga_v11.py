import unittest
import numpy as np
from engine.media.element_manga import ElementManga, matte


class AttackRegression(unittest.TestCase):
    def test_gold_discharge(self):
        image=np.zeros((180,320,3),np.uint8)
        image[80:90,10:300]=(100,228,255)
        self.assertGreater(matte(image,'LIGHTNING')[85,90],0)

    def test_flat_background(self):
        for kind,bgr in [('WATER',(255,235,44)),('FIRE',(0,180,255))]:
            f=np.full((120,180,3),bgr,np.uint8)
            self.assertFalse(matte(f,kind).any())

    def test_no_ink_on_artificial_matte_boundary(self):
        image=np.full((180,320,3),255,np.uint8)
        a=np.zeros(image.shape[:2],np.uint8)
        a[25:100,100:200]=255
        out,_=ElementManga().apply(image,'WATER',attack=a)
        np.testing.assert_array_equal(out,image)

    def test_white_core_is_connected(self):
        image=np.zeros((180,320,3),np.uint8)
        image[20:150,40:290]=(255,240,30)
        image[30:140,50:280]=255
        image[50:100,0:15]=255
        alpha=matte(image,'WATER')
        self.assertEqual(alpha[75,150],255)
        self.assertEqual(alpha[75,8],0)

    def test_fixed_tone(self):
        f=np.full((180,320,3),(50,125,236),np.uint8)
        a=np.full((180,320),255,np.uint8)
        effect=ElementManga()
        original,_=effect.apply(f,'FIRE',attack=a)
        f[:,150:]=255
        changed,_=effect.apply(f,'FIRE',attack=a)
        np.testing.assert_array_equal(original[:,:135],changed[:,:135])
