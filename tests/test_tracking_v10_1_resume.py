import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import benchmark_tracking_v10_1 as b


class ResumeTests(unittest.TestCase):
    def test_resume_and_recompute_corrupt(self):
        with tempfile.TemporaryDirectory() as td:
            job=Path(td);calls=[];commands={s:[s] for s in b.STAGES}
            def run(cmd,*a,**kw):
                stage=cmd[0];calls.append(stage)
                for name in b.STAGES[stage]:(job/name).write_text(stage)
                return 1.
            with patch.object(b,'run',run):
                b.execute_job(job,'key',commands,{},job)
                self.assertEqual(calls,list(b.STAGES));calls.clear()
                b.execute_job(job,'key',commands,{},job);self.assertEqual(calls,[])
                (job/'waft.npz').write_text('corrupt')
                b.execute_job(job,'key',commands,{},job);self.assertEqual(calls,['waft','glue','report'])

    def test_stage_interruption_preserves_partial(self):
        with tempfile.TemporaryDirectory() as td:
            job=Path(td);commands={s:[s] for s in b.STAGES};calls=[]
            def run(cmd,*a,**kw):
                stage=cmd[0];calls.append(stage)
                if stage=='waft' and not (job/'waft_partial.npz').exists():
                    (job/'waft_partial.npz').write_text('partial');raise RuntimeError('interrupted')
                for name in b.STAGES[stage]:(job/name).write_text(stage)
                return 1.
            with patch.object(b,'run',run):
                with self.assertRaises(RuntimeError):b.execute_job(job,'key',commands,{},job)
                self.assertTrue(b.marker_valid(job,'tap','key'));self.assertFalse(b.marker_valid(job,'waft','key'))
                calls.clear();b.execute_job(job,'key',commands,{},job)
                self.assertEqual(calls,['waft','glue','report'])
                self.assertFalse((job/'waft_partial.npz').exists())

    def test_upstream_rebuild_invalidates_downstream_before_failure(self):
        with tempfile.TemporaryDirectory() as td:
            job=Path(td);commands={s:[s] for s in b.STAGES}
            def run(cmd,*a,**kw):
                for name in b.STAGES[cmd[0]]:(job/name).write_text(cmd[0])
                return 1.
            with patch.object(b,'run',run):b.execute_job(job,'key',commands,{},job)
            (job/'tap.npz').write_text('bad')
            with patch.object(b,'run',side_effect=RuntimeError('interrupt')):
                with self.assertRaises(RuntimeError):b.execute_job(job,'key',commands,{},job)
            for stage in b.STAGES:self.assertFalse(b.marker_valid(job,stage,'key'))

if __name__=='__main__':unittest.main()
