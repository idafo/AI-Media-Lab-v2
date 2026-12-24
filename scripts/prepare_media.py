"""Local, dependency-free media preprocessing. No AI or network calls."""
raise PermissionError("SAFE MODE: legacy media entry disabled; use engine/safe.py after approval")
import argparse, array, hashlib, json, math, re, shutil, statistics, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXT={'.mp4','.mov','.mkv','.webm','.avi','.m4v','.mp3','.wav','.flac','.m4a','.aac'}
def run(*args):
    p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors='replace')[-2000:])
    return p.stdout,p.stderr.decode(errors='replace')
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def process(p,out,interval,max_frames):
    meta=json.loads(run('ffprobe','-v','error','-show_format','-show_streams','-of','json',str(p))[0]); duration=float(meta['format']['duration']); streams=meta['streams']; video=any(s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic') for s in streams); audio=any(s['codec_type']=='audio' for s in streams)
    result={'duration_s':duration,'streams':streams,'scene_candidates_s':[],'motion_proxy':[],'audio_onset_candidates_s':[],'frames':[]}
    if video:
        _,log=run('ffmpeg','-hide_banner','-i',str(p),'-map','0:V:0','-an','-vf',"scale=320:-2,select='gt(scene,0.35)',showinfo",'-f','null','-')
        cuts=[float(x) for x in re.findall(r'pts_time:([\d.]+)',log)]; result['scene_candidates_s']=cuts
        raw,_=run('ffmpeg','-v','error','-i',str(p),'-map','0:V:0','-an','-vf','fps=4,scale=64:36,format=gray','-f','rawvideo','-'); n=2304
        result['motion_proxy']=[[round(i/4,2),round(sum(abs(a-b) for a,b in zip(raw[(i-1)*n:i*n],raw[i*n:(i+1)*n]))/(n*255),4)] for i in range(1,len(raw)//n)]
        count=min(max_frames,max(1,math.ceil(duration/interval))); times=sorted(set([round(i*duration/count,3) for i in range(count)]+[round(t,3) for t in cuts[:max_frames//2] if t<duration]))
        for i,t in enumerate(times):
            name=f'frame_{i:04d}.jpg'; run('ffmpeg','-v','error','-ss',str(t),'-i',str(p),'-map','0:V:0','-frames:v','1','-vf','scale=640:-2','-q:v','3',str(out/name));
            if (out/name).exists(): result['frames'].append({'time_s':t,'file':name})
    if audio:
        raw,_=run('ffmpeg','-v','error','-i',str(p),'-map','0:a:0','-vn','-ac','1','-ar','8000','-f','s16le','-'); samples=array.array('h',raw); 
        if sys.byteorder!='little': samples.byteswap()
        rms=[math.sqrt(sum(x*x for x in samples[i:i+160])/160) for i in range(0,len(samples)-159,160)]; flux=[max(0,b-a) for a,b in zip(rms,rms[1:])]; threshold=statistics.median(flux)*3 if flux else 0
        last=-1
        for i,v in enumerate(flux[1:-1],1):
            t=(i+1)*.02
            if v>max(80,threshold) and v>=flux[i-1] and v>=flux[i+1] and t-last>=.12: result['audio_onset_candidates_s'].append(round(t,3)); last=t
    write(out/'analysis.json',result)
def main():
    a=argparse.ArgumentParser(); a.add_argument('--interval',type=float,default=5); a.add_argument('--max-frames',type=int,default=48); args=a.parse_args(); assert args.interval>0 and args.max_frames>0
    for tool in ('ffmpeg','ffprobe'):
        if not shutil.which(tool): a.error(tool+' not found on PATH')
    base=ROOT/'prepared'; base.mkdir(exist_ok=True); manifest=[]; failed=0
    for folder in ('tutorials','references'):
        for p in sorted((ROOT/folder).rglob('*')):
            if not p.is_file() or p.suffix.lower() not in EXT: continue
            key=sha(p); dest=base/key; row={'source':p.relative_to(ROOT).as_posix(),'sha256':key,'package':dest.relative_to(ROOT).as_posix()}; settings={'version':1,'interval':args.interval,'max_frames':args.max_frames}
            try:
                if (dest/'settings.json').exists() and (dest/'analysis.json').exists() and json.loads((dest/'settings.json').read_text())==settings: row['status']='cached'
                else:
                    with tempfile.TemporaryDirectory(dir=base) as tmp:
                        temp=Path(tmp); process(p,temp,args.interval,args.max_frames); write(temp/'settings.json',settings)
                        if dest.exists(): shutil.rmtree(dest)
                        shutil.copytree(temp,dest)
                    row['status']='prepared'
            except Exception as e: row.update(status='error',error=str(e)); failed+=1
            manifest.append(row); print(row['status'],row['source'],flush=True)
    write(base/'manifest.json',manifest); print(f'{len(manifest)} files, {failed} errors'); return bool(failed)
if __name__=='__main__': sys.exit(main())
