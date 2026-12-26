"""CPU-only sanity checks for V8 diagnostic coordinate conventions."""
import importlib.util
from pathlib import Path
import numpy as np

def load_stage_module():
    path=Path(__file__).resolve().parents[1]/"scripts"/"tracking_v8_stages.py"
    spec=importlib.util.spec_from_file_location("v8_diag",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_source_xy_uses_xy_order_and_pixel_centers():
    m=load_stage_module()
    out=m.source_xy(np.array([[0,0],[100,50]],dtype=np.float32),
                   [100,200],[1080,1920])
    np.testing.assert_allclose(out,[[4.3,4.9],[964.3,544.9]],rtol=0,atol=.0002)

def test_sample_flow_no_fake_extrapolation():
    m=load_stage_module()
    flow=np.zeros((10,20,2),dtype=np.float32)
    flow[:,:,0]=2;flow[:,:,1]=3
    queries=np.array([[1,1],[9,9],[np.nan,1]],dtype=np.float32)
    out,valid=m.sample_flow(flow,queries)
    assert valid.tolist()==[True,False,False]
    np.testing.assert_allclose(out[0],[3,4])
    assert np.isnan(out[1:]).all()
