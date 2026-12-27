"""Run from repo root: python -m scripts.replay_manga_v22 extracted_jobs output_dir"""
from engine.media.manga_v22_recovered import MangaV22
from pathlib import Path
from fractions import Fraction
import numpy as np
import cv2 as cv
import sys,json,zipfile,subprocess


def render(job,out):
    info=json.loads((job/'metadata.json').read_text())
    h,w=info['source_hw']
    fps=str(Fraction(info['fps']).limit_denominator(1001))
    v=cv.VideoCapture(str(job/'original.mp4'))
    name=Path(info['video']).stem
    target=out/(name+'.mp4')
    fx=MangaV22(w,h)
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}',
        '-r',fps,'-i','-','-an','-vcodec','libx264','-threads','2','-crf','15','-preset','veryfast',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
    try:
        with zipfile.ZipFile(job/'alpha.zip') as z:
            for i in range(info['frames']):
                ok,b=v.read()
                if not ok:raise RuntimeError('Truncated video')
                png=z.read(f"{i+info['start_frame']:07d}.png")
                mask=cv.imdecode(np.frombuffer(png,np.uint8),cv.IMREAD_GRAYSCALE)
                proc.stdin.write(fx.apply(b,mask,i).tobytes())
    finally:
        v.release()
        proc.stdin.close()
        if proc.wait():raise RuntimeError('Encoder failed')
    print(target,flush=True)


if __name__=='__main__':
    cv.setNumThreads(1)
    root,out=map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True,parents=True)
    for job in sorted(root.glob('job_*/')):
        if len(sys.argv)==3 or job.name.startswith(sys.argv[3]):render(job,out)
