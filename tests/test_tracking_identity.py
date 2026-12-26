import numpy as np
from engine.media.tracking_identity import replenish,recovery_gate

def test_replenishment_separation():
    p=replenish([[10,10]],[[11,11],[80,80],[80,81],[20,90]],(100,100),3,12)
    assert len(p)==2
    assert np.linalg.norm(p[0]-p[1])>=12
    assert np.all(np.linalg.norm(p-[10,10],axis=1)>=12)

def test_recovery_requires_unique_independent_evidence():
    result=recovery_gate([1,2,2,3,4],[[1,1]]*5,[.9]*5,[1]*5,[1,1,1,np.nan,4])
    assert result.tolist()==[True,False,False,False,False]

def test_invalid_candidates():
    assert len(replenish([],[[np.nan,1],[-1,0],[100,0]],(100,100),3))==0
