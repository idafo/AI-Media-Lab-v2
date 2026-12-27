import numpy as np
import unittest
from engine.media.element_manga import ElementManga,tracked_alpha
import tempfile,json,zipfile,cv2
from pathlib import Path
from scripts.element_manga_stage import render


class ElementCases(unittest.TestCase):
    def test_isolation(self):
        for kind,bgr in [('FIRE',(0,180,255)),('LIGHTNING',(255,139,27)),('WATER',(249,239,35))]:
            f=np.full((120,220,3),23,np.uint8)
            f[20:40,30:180]=bgr
            f[26:34,80:140]=255
            p=np.zeros(f.shape[:2],np.uint8);p[:,30:50]=255
            out,a=ElementManga().apply(f,kind,protect=p)
            self.assertGreater(a[30,115],0)
            self.assertFalse(a[:,:50].any())
            self.assertTrue((out[a==0]==f[a==0]).all())
            self.assertTrue((out!=f).any())

    def test_no_attack(self):
        f=np.full((96,160,3),110,np.uint8)
        out,a=ElementManga().apply(f,'FIRE')
        self.assertFalse(a.any())
        np.testing.assert_array_equal(out,f)

    def test_tracks(self):
        a=np.zeros((100,100),np.uint8);a[20:50,25:40]=100
        prev=np.zeros_like(a);prev[20:50,15:30]=255
        data=dict(scene_id=[1,1],track_ids=[[1,2,3],[2,3,1]],visible=[[True]*3]*2,verified=[[True]*3]*2,
                  xy_source=np.array([[[15,20],[19,20],[25,30]],[[29,20],[35,30],[25,20]]]))
        o=tracked_alpha(a,prev,data,1)
        self.assertGreater(o[30,35],100)
        self.assertFalse(o[a==0].any())
        data['scene_id'][1]=2
        np.testing.assert_array_equal(tracked_alpha(a,prev,data,1),a)

    def test_video_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);path=str(d/'test.mp4')
            wr=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'mp4v'),24,(320,180))
            for i in range(6):
                b=np.zeros((180,320,3),np.uint8)
                b[60:90,80+i:200+i]=(0,150,255)
                wr.write(b)
            wr.release()
            (d/'metadata.json').write_text(json.dumps(dict(start_frame=1,frames=5,video=path,fps=24,source_hw=[180,320])))
            empty=np.zeros((5,0))
            np.savez(d/'final_tracks.npz',frame_index=np.arange(1,6),scene_id=np.zeros(5),track_ids=empty,
                     verified=empty,xy_source=np.zeros((5,0,2)),visible=empty)
            render(d,'FIRE')
            with zipfile.ZipFile(d/'alpha.zip') as z:self.assertEqual(len(z.namelist()),5)
            self.assertTrue(all(r['changed']>0 for r in json.loads((d/'manga.json').read_text())['frames']))
