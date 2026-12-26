import unittest
import numpy as np
from engine.media.tracking_v10_1 import (Geometry,ActiveTracker,merge_seed_row,hard_cut,
    sample_flow,validate_pair,recover_pair)


class FakeTAP:
    def __init__(self,delta=(1,0),drop=False):self.delta=np.asarray(delta);self.drop=drop;self.calls=0
    def step(self,frame,queries=None):
        if queries is not None:self.points=queries.copy();self.calls+=1
        else:self.points=self.points+self.delta
        return self.points.copy(),np.full(len(self.points),queries is not None or not self.drop,bool)


def row(ids,xy,visible=None,scene=0,seeded=None):
    n=len(ids)
    return {'ids':np.array(ids),'xy':np.array(xy,np.float32),'visible':np.ones(n,bool) if visible is None else np.array(visible,bool),
            'scene':scene,'seeded':np.zeros(n,bool) if seeded is None else np.array(seeded,bool)}


def field(h,w,delta):return np.broadcast_to(np.array(delta,np.float32),(h,w,2)).copy()


class TrackingTests(unittest.TestCase):
    def test_pixel_center_and_axis_scaling(self):
        g=Geometry((1080,1920),(432,768))
        np.testing.assert_allclose(g.source([[0,0],[767,431]]),[[.75,.75],[1918.25,1078.25]])
        self.assertAlmostEqual(g.distance([0,0],[3,4]),12.5)
        self.assertAlmostEqual(Geometry((100,200),(50,40)).distance([0,0],[1,1]),np.sqrt(29))

    def test_flow_edges_and_outside(self):
        f=field(8,10,(1,0)); p,ok=sample_flow(f,[[2.5,2.5],[9,1],[-1,0],[np.nan,1]])
        np.testing.assert_allclose(p[0],[3.5,2.5]);self.assertEqual(ok.tolist(),[True,False,False,False])

    def test_source_gate_resolution_invariant(self):
        for size in (20,40,100):
            g=Geometry((100,100),(size,size));scale=size/100
            prev=row([5],[[30*scale,30*scale]]);cur=row([5],[[40*scale,30*scale]])
            out=validate_pair(prev,cur,field(size,size,(4*scale,0)),field(size,size,(-4*scale,0)),g,7.5,7.5)
            self.assertTrue(out['verified'][0]);self.assertAlmostEqual(out['residual'][0],6,places=4)
            out=validate_pair(prev,cur,field(size,size,(2*scale,0)),field(size,size,(-2*scale,0)),g,7.5,7.5)
            self.assertFalse(out['verified'][0])

    def test_ids_not_slots_and_cut(self):
        g=Geometry((20,20),(20,20));prev=row([10,11],[[3,3],[8,8]])
        cur=row([11,10],[[9,8],[4,3]]);f=field(20,20,(1,0));b=-f
        self.assertTrue(validate_pair(prev,cur,f,b,g)['verified'].all())
        cur['scene']=1;self.assertFalse(validate_pair(prev,cur,f,b,g)['verified'].any())

    def test_seed_not_verified(self):
        g=Geometry((20,20),(20,20));p=row([1],[[3,3]]);q=row([1],[[4,3]],seeded=[True]);f=field(20,20,(1,0))
        self.assertFalse(validate_pair(p,q,f,-f,g)['verified'].any())

    def test_bad_cycle_rejected(self):
        g=Geometry((20,20),(20,20));p=row([1],[[3,3]]);q=row([1],[[4,3]]);f=field(20,20,(1,0))
        self.assertFalse(validate_pair(p,q,f,f,g,1,7.5)['verified'].any())

    def test_lightglue_recovery_and_rejection(self):
        g=Geometry((100,100),(100,100));p=row([1,2],[[15,15],[45,45]]);q=row([1,2],[[16,15],[46,45]],[False,True]);f=field(100,100,(1,0))
        v=validate_pair(p,q,f,-f,g)
        _,_,accepted=recover_pair(p,q,v,(np.array([[15,15]]),np.array([[16,15]]),np.array([.95])),g)
        self.assertEqual(accepted.tolist(),[True,False])
        _,_,accepted=recover_pair(p,q,v,(np.array([[15,15]]),np.array([[46,45]]),np.array([.95])),g)
        self.assertFalse(accepted.any())
        _,_,accepted=recover_pair(p,q,v,(np.array([[15,15]]),np.array([[16,15]]),np.array([.2])),g)
        self.assertFalse(accepted.any())

    def test_replenishment_no_id_ceiling(self):
        g=Geometry((100,100),(100,100));candidate=lambda _:np.array([[x,y] for y in range(10,90,10) for x in range(10,90,10)],np.float32)
        tracker=ActiveTracker(FakeTAP(drop=True),g,candidate,budget=16,interval=2,spacing=5)
        seen=set();frame=np.zeros((100,100,3),np.uint8)
        for i in range(86):
            r=merge_seed_row(tracker.step(frame,i),tracker.advance_pending());ids=r['ids'][r['visible']]
            self.assertLessEqual(len(ids),16);self.assertEqual(len(set(ids)),len(ids))
            for k in ids[r['seeded'][r['visible']]]:self.assertNotIn(k,seen);seen.add(k)
        self.assertGreater(len(seen),512)

    def test_carried_ids_and_scene_reset(self):
        g=Geometry((100,100),(100,100));model=FakeTAP();candidate=lambda _:np.array([[15,15],[35,35],[55,55],[75,75]])
        tr=ActiveTracker(model,g,candidate,budget=4,interval=2,spacing=5);frame=np.zeros((100,100,3),np.uint8)
        prev=None
        for i in range(8):
            q=merge_seed_row(tr.step(frame,i,cut=(i==4)),tr.advance_pending())
            if prev is not None:
                self.assertEqual(bool(set(q['ids'])&set(prev['ids'])),i!=4)
            prev=q
        self.assertEqual(model.calls,2)

    def test_cut_rules(self):
        self.assertTrue(hard_cut(dict(score=.8,hist_distance=.9,mean_abs_diff=55,gray_correlation=.1)))
        self.assertTrue(hard_cut(dict(score=.2,hist_distance=.1,mean_abs_diff=45,gray_correlation=-.3)))
        self.assertFalse(hard_cut(dict(score=.8,hist_distance=.9,mean_abs_diff=55,gray_correlation=.99)))

if __name__=='__main__':unittest.main()
