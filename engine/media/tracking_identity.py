"""Conservative track identity management; all distances in supplied pixels."""
import numpy as np

def replenish(existing, candidates, hw, budget, min_distance=12., grid=8):
    """Select spatially distributed new queries without reusing old IDs."""
    h,w=hw
    existing=np.asarray(existing,dtype=float).reshape(-1,2)
    candidates=np.asarray(candidates,dtype=float).reshape(-1,2)
    if min(h,w,grid,min_distance)<=0 or budget<0: raise ValueError("invalid settings")
    def inside(p):
        return np.isfinite(p).all(1)&(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)
    active=existing[inside(existing)].copy()
    pool=candidates[inside(candidates)].copy()
    chosen=[]
    def cells(p):
        return np.minimum(grid-1,(p/np.array([w,h])*grid).astype(int))
    while len(pool) and len(chosen)<budget:
        if len(active):
            d=np.linalg.norm(pool[:,None]-active[None],axis=2).min(1)
            keep=d>=min_distance
            pool,d=pool[keep],d[keep]
        else:
            d=np.full(len(pool),min_distance)
        if not len(pool):break
        occupancy=np.zeros((grid,grid),int)
        for x,y in cells(active):occupancy[y,x]+=1
        c=cells(pool); counts=occupancy[c[:,1],c[:,0]]
        k=np.lexsort((-d,counts))[0]
        p=pool[k];chosen.append(p);active=np.vstack([active,p])
        pool=np.delete(pool,k,axis=0)
    return np.asarray(chosen,dtype=np.float32).reshape(-1,2)

def recovery_gate(old_ids, candidate_xy, match_scores, cycle_error, independent_error,
                  *, min_score=.8, max_cycle=2., max_disagreement=3.):
    """Accept only unique, independently corroborated recovery candidates."""
    ids=np.asarray(old_ids);xy=np.asarray(candidate_xy,float)
    s,c,e=map(lambda x:np.asarray(x,float),(match_scores,cycle_error,independent_error))
    n=len(ids)
    if xy.shape!=(n,2) or any(x.shape!=(n,) for x in (s,c,e)):
        raise ValueError("inconsistent recovery arrays")
    _,inv,counts=np.unique(ids,return_inverse=True,return_counts=True)
    return (counts[inv]==1)&np.isfinite(xy).all(1)&np.isfinite(s)&np.isfinite(c)&np.isfinite(e)&(s>=min_score)&(c>=0)&(c<=max_cycle)&(e>=0)&(e<=max_disagreement)
