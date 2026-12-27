import tempfile
import unittest
from pathlib import Path
import numpy as np
from engine.media.tracking_v10_3 import GradualTracker,link,preview,translation
from engine.media.tracking_v10_1 import Geometry,merge_seed_row


class Continuity(unittest.TestCase):
    def setUp(self):
        image=np.random.default_rng(42).integers(0,256,(96,128,3),dtype=np.uint8)
        self.images=np.stack([image.copy() for _ in range(6)])
        ids=np.array([[0],[0],[-1],[-1],[1],[1]])
        self.d=dict(ids=ids,scene=np.zeros(6,int),shift=np.zeros((6,2)),visible=ids>=0,
                    xy=np.full((6,1,2),40,np.float32),birth=np.where(ids==1,4,ids),
                    seeded=np.array([[1],[0],[0],[0],[1],[0]],bool))
        self.v=self.d['visible'] & ~self.d['seeded']

    def check_link(self,expected,ttl=12):
        ids,birth,linked=link(self.d,enumerate(self.images),self.v,ttl)
        self.assertEqual(int(linked.sum()),expected)
        self.assertEqual(ids[-1,0],1-expected)
        self.assertEqual(birth[-1,0],0 if expected else 4)
        self.assertTrue((ids[2:4]==-1).all())

    def test_return(self):self.check_link(1)
    def test_expiry(self):self.check_link(0,1)
    def test_cut(self):
        self.d['scene'][4:]=1
        self.check_link(0)
    def test_wrong_texture(self):
        self.images[4:]=255-self.images[4:]
        self.check_link(0)
    def test_no_evidence(self):
        self.v[-1]=False
        self.check_link(0)
    def test_ambiguous(self):
        for k in ('ids','visible','xy','birth','seeded'):
            self.d[k]=np.repeat(self.d[k],2,axis=1)
        self.d['ids'][:4,1]=-1
        self.d['visible'][:4,1]=False
        self.d['ids'][4:,1]=2
        self.v=self.d['visible'] & ~self.d['seeded']
        self.check_link(0)
    def test_pan(self):
        a=self.images[0,:,:,0]
        shift,valid=translation(a,np.roll(a,15,axis=1))
        self.assertTrue(valid)
        np.testing.assert_allclose(shift,[15,0],atol=.5)
        self.assertFalse(translation(a,255-a)[1])
    def test_refill(self):
        class Lost:
            def step(self,frame,queries=None):
                if queries is not None:self.xy=queries
                return self.xy,np.full(len(self.xy),queries is not None)
        tracker=GradualTracker(Lost(),Geometry((96,128),(96,128)),lambda _:[[x,20] for x in range(5,125,15)],8,8)
        for i in range(9):
            row=merge_seed_row(tracker.step(None,i,i==8),tracker.advance_pending())
            count=row['seeded'].sum()
            if i in (0,8):self.assertEqual(count,8)
            else:self.assertLessEqual(count,2)
            if i==3:self.assertEqual(count,2)
    def test_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'preview.mp4'
            ids,_,linked=link(self.d,enumerate(self.images),self.v)
            preview(path,enumerate(self.images),dict(fps=24,work_hw=[96,128],start_frame=0),
                    ids,self.d['xy'],self.d['visible'],self.v,linked)
            self.assertTrue(path.stat().st_size>0)
