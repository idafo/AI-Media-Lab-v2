"""Rebuild attack masks from an extracted Element Manga run, preserving V22."""
import argparse,json,zipfile
from pathlib import Path
import cv2 as cv
import numpy as np
from engine.media.attack_masks_v5 import AttackMask
from scripts.replay_manga_v22 import render


def process(src,root,predictor=None):
    info=json.loads((src/'metadata.json').read_text())
    kind=json.loads((src/'manga.json').read_text())['element']
    dst=root/src.name
    dst.mkdir(parents=True,exist_ok=True)
    (dst/'metadata.json').write_text(json.dumps(info,indent=2))
    link=dst/'original.mp4'
    if not link.exists():link.symlink_to((src/'original.mp4').resolve())
    if link.resolve()!=(src/'original.mp4').resolve():raise ValueError('Mismatched source')
    cut={r['frame'] for r in info['cuts']}
    tracker=AttackMask(kind,predictor)
    v=cv.VideoCapture(str(link))
    masks=[]
    h,w=info['source_hw']
    size=(960,round(h*960/w))
    try:
        with zipfile.ZipFile(dst/'alpha.zip','w') as z:
            for i in range(info['frames']):
                ok,b=v.read()
                if not ok:raise RuntimeError('Truncated input')
                index=info['start_frame']+i
                m=tracker.step(cv.resize(b,size,interpolation=cv.INTER_AREA),cut=index in cut)
                masks.append(m//255)
                z.writestr(f'{index:07d}.png',cv.imencode('.png',m)[1].tobytes())
    finally:v.release()
    np.savez_compressed(dst/'masks.npz',masks=np.stack(masks),first_frame=info['start_frame'],fps=info['fps'])
    (dst/'method.json').write_text(json.dumps(dict(element=kind,sam2=predictor is not None,holdout=False)))
    render(dst,root)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--prefix',default='job_')
    p.add_argument('--sam2-config')
    p.add_argument('--sam2-checkpoint')
    a=p.parse_args()
    if a.output.resolve()==a.source.resolve():p.error('Keep inputs separate')
    cv.setNumThreads(1)
    model=None
    if a.sam2_checkpoint or a.sam2_config:
        if not (a.sam2_checkpoint and a.sam2_config):p.error('Need both SAM2 parameters')
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        model=SAM2ImagePredictor(build_sam2(a.sam2_config,a.sam2_checkpoint))
    for src in sorted(a.source.glob(a.prefix+'*/')):
        process(src,a.output,model)
