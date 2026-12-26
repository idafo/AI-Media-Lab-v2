"""CPU end-to-end synthetic integration, including interrupted WAFT stage.
No external weights, codecs or GPU required. Inject deterministic backends.
"""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scripts import tracking_v10_1_stages as stages


class Tap:
    def step(self,frame,queries=None):
        if queries is not None:self.points=queries.copy()
        else:self.points=self.points+np.array([1.,0.])
        visible=np.ones(len(self.points),bool)
        if int(frame[0,0,0])==3:visible[0]=False
        return self.points.copy(),visible


class Waft:
    def __init__(self,fail_after=None):self.calls=0;self.fail_after=fail_after
    def flow(self,a,b):
        self.calls+=1
        if self.fail_after is not None and self.calls>self.fail_after:raise RuntimeError('simulated runtime disconnect')
        delta=1 if int(b[0,0,0])>int(a[0,0,0]) else -1
        return np.broadcast_to(np.array([delta,0],np.float32),(*a.shape[:2],2)).copy()


class Glue:
    def match(self,previous,current):
        # Seed ID 0 starts at (10,10) and becomes temporarily invisible at frame 3.
        return np.array([[12,10]],np.float32),np.array([[13,10]],np.float32),np.array([.95])


class PipelineTest(unittest.TestCase):
    def test_synthetic_pipeline_with_shot_cut_and_resume(self):
        a=SimpleNamespace(video='synthetic',points=4,interval=8,spacing=5.,start_frame=0,
                          frames=18,max_side=64,cycle_px=2.,agreement_px=2.,match_px=2.,glue_score=.8)
        def info(_):return {'source_hw':[64,64],'work_hw':[64,64],'fps':24.,'start_frame':0,'video':'synthetic'}
        def frames(a,info,count=None):
            for i in range(18 if count is None else count):yield i,np.full((64,64,3),i,np.uint8)
        def metrics(previous,current):
            cut=int(current[0,0,0])==10
            return {'score':.9 if cut else .0,'hist_distance':.9 if cut else .0,
                    'gray_correlation':0. if cut else 1.,'mean_abs_diff':60. if cut else 1.}
        def candidates(_):return np.array([[10,10],[25,10],[10,25],[25,25]],np.float32)
        with tempfile.TemporaryDirectory() as td, patch.object(stages,'video_info',info),patch.object(stages,'frames',frames):
            root=Path(td)
            stages.run_tap(a,root,Tap(),candidates,metrics)
            with self.assertRaises(RuntimeError):stages.run_waft(a,root,Waft(fail_after=16))
            checkpoint=stages.read_npz(root/'waft_partial.npz');self.assertEqual(int(checkpoint['next_frame']),9)
            model=Waft();stages.run_waft(a,root,model);self.assertEqual(model.calls,16)
            stages.run_glue(a,root,Glue());stages.report(a,root)
            data=stages.read_npz(root/'final_tracks.npz')
            self.assertEqual(data['scene_id'].tolist(),[0]*10+[1]*8)
            self.assertFalse(data['verified'][10].any());self.assertTrue(data['recovered'][3,0])
            self.assertLessEqual(data['visible'].sum(1).max(),4)
            self.assertTrue(data['verified'][1].all())
            self.assertTrue((root/'report.json').is_file())

if __name__=='__main__':unittest.main()
