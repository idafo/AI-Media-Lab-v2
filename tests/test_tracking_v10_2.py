import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from engine.media.tracking_v10_2 import AdaptiveTracker, combine, gaps, guarded_frames
from engine.media.tracking_v10_1 import Geometry
from scripts import tracking_v10_2_stages as stages


class Policies(unittest.TestCase):
    def test_flash_and_real_cut(self):
        def metrics(a,b):
            d=abs(a.mean()-b.mean())
            return dict(score=1,hist_distance=1,gray_correlation=float(d==0),mean_abs_diff=d)
        stream=enumerate(np.full((3,4,3),v) for v in (10,255,10,170,170))
        rows=list(guarded_frames(stream,metrics))
        self.assertEqual([i for i,_,edge,_ in rows if edge],[3])
        self.assertEqual([i for i,_,_,flash in rows if flash],[1])

    def test_scene_starts(self):
        g=gaps(np.array([0,0,1,1,1]),np.zeros((5,2),bool),10)
        self.assertEqual(g['zero_runs_inclusive'],[[11,11],[13,14]])

    def test_conflict_and_collision(self):
        xy=np.array([[10.,10],[40,40],[np.nan,np.nan]])
        ok=np.array([True,True,False])
        rev=(np.array([[22.,10],[40,40],[41,41]]),np.ones(3),np.ones(3,bool))
        add,bad=combine(xy,np.ones(3),ok,rev,Geometry((64,64),(64,64)),5)
        self.assertFalse(add.any())
        self.assertEqual(bad.tolist(),[True,False,False])
        self.assertEqual(ok.tolist(),[False,True,False])

    def test_sustained_loss(self):
        class Model:
            def step(self,frame,queries=None):
                if queries is not None:self.points=queries
                return self.points,np.full(len(self.points),queries is not None)
        tracker=AdaptiveTracker(Model(),Geometry((64,64),(64,64)),lambda _: [[8,8],[32,32]],2,8)
        tracker.step(None,0)
        tracker.step(None,1)
        self.assertIsNone(tracker.advance_pending())
        tracker.step(None,2)
        self.assertTrue(tracker.advance_pending()['seeded'].all())

    def test_reverse_pipeline(self):
        class Flow:
            def flow(self,a,b):return np.zeros((32,32,2),np.float32)
        class Match:
            def match(self,a,b):return np.array([[12,12]]),np.array([[12,12]]),np.ones(1)
        a=SimpleNamespace(start_frame=0,cycle_px=7.5,agreement_px=7.5,match_px=5.,glue_score=.8)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            r=Path(tmp)
            stages.atomic_json(r/'metadata.json',dict(source_hw=[32,32],work_hw=[32,32],fps=24))
            xy=np.full((3,1,2),12.,np.float32)
            stages.atomic_npz(r/'tap.npz',ids=np.zeros((3,1),int),scene=np.zeros(3,int),
                xy=xy,xy_source=xy,visible=np.array([[1],[0],[1]],bool),frame=np.arange(3),
                birth=np.zeros((3,1),int),seeded=np.array([[1],[0],[0]],bool))
            with patch.object(stages,'frames',lambda *_:enumerate(np.zeros((3,32,32,3),np.uint8))):
                stages.run_waft(a,r,Flow())
                f=stages.read_npz(r/'waft.npz')
                f['flow_valid'][1]=False
                stages.atomic_npz(r/'waft.npz',**f)
                stages.run_glue(a,r,Match())
                stages.report(a,r)
            self.assertEqual(json.loads((r/'report.json').read_text())['reverse_recoveries'],1)
            final=stages.read_npz(r/'final_tracks.npz')
            self.assertEqual(final['recovered'].ravel().tolist(),[False,True,False])
            self.assertFalse(final['tap_visible'][1,0])
