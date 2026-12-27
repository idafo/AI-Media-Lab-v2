"""Render native-resolution previews after V10.3, retaining lossless alpha."""
from pathlib import Path
import json
import sys
import zipfile
import cv2 as cv
import numpy as np
from engine.media.element_manga import ElementManga


def render(job,element):
    meta=json.loads((job/'metadata.json').read_text())
    with np.load(job/'final_tracks.npz',allow_pickle=False) as t:
        tracks={k:t[k] for k in ('scene_id','frame_index','track_ids','verified','xy_source','visible')}
    start=meta['start_frame']
    count=meta['frames']
    if not np.array_equal(tracks['frame_index'],np.arange(start,start+count)):
        raise ValueError('Track indices do not align')
    video=cv.VideoCapture(meta['video'])
    if start and not video.set(cv.CAP_PROP_POS_FRAMES,start):raise RuntimeError('Seek failed')
    h,w=meta['source_hw']
    if h%2 or w%2:raise ValueError('Even video dimensions required')
    effect=ElementManga()
    writers={}
    stats=[]
    try:
        for name in ('original','mask','manga'):
            writer=cv.VideoWriter(str(job/(name+'.mp4')),cv.VideoWriter_fourcc(*'mp4v'),meta['fps'],(w,h))
            if not writer.isOpened():raise RuntimeError('MP4 encoder unavailable')
            writers[name]=writer
        with zipfile.ZipFile(job/'alpha.zip','w') as z:
            for i in range(count):
                ok,b=video.read()
                if not ok or b.shape[:2]!=(h,w):raise RuntimeError('Source mismatch')
                out,m=effect.apply(b,element,tracks=tracks,index=i)
                changed=np.any(out!=b,axis=2)
                if (changed & (m==0)).any():raise RuntimeError('Outside-mask change')
                ok,png=cv.imencode('.png',m)
                if not ok:raise RuntimeError('Alpha encoding failed')
                z.writestr(f'{start+i:07d}.png',png.tobytes())
                writers['original'].write(b)
                writers['mask'].write(cv.cvtColor(m,cv.COLOR_GRAY2BGR))
                writers['manga'].write(out)
                stats.append(dict(frame=start+i,coverage=float((m>0).mean()),changed=float(changed.mean())))
                if i%8==0:print(element,start+i,stats[-1],flush=True)
    finally:
        video.release()
        for writer in writers.values():writer.release()
    for name in writers:
        cap=cv.VideoCapture(str(job/(name+'.mp4')))
        try:
            if int(cap.get(cv.CAP_PROP_FRAME_COUNT))!=count or not cap.read()[0]:
                raise RuntimeError('Incomplete output '+name)
        finally:cap.release()
    (job/'manga.json').write_text(json.dumps(dict(element=element,frames=stats,changed_outside_before_encoding=0),indent=2))


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])
