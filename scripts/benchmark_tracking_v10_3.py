"""Colab benchmark driver: isolated setup, strict manifests, stage resume.

Results live on Drive. Each completed stage is checksummed before its marker
is written. Repeating the same command validates and skips finished work.
Diagnostic previews only; source videos are opened read-only by the tracking stages.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile

EXT={'.mp4','.mkv','.mov','.avi','.m4v','.webm'}
STAGES={'tap':('tap.npz','metadata.json'),'waft':('waft.npz',),
        'glue':('glue.npz',),'report':('report.json','final_tracks.npz','preview.mp4')}


def now():return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def identity(data):return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def signature(path):
    # Full checksum protects a resume against same-name, changed footage.
    stat=path.stat();return {'path':str(path.resolve()),'size':stat.st_size,'sha256':digest(path)}


def marker_valid(job,stage,job_key):
    try:
        marker=json.loads((job/f'{stage}.done.json').read_text())
        return marker['job_key']==job_key and all((job/name).is_file() and digest(job/name)==marker['files'][name]
            for name in STAGES[stage])
    except (OSError,ValueError,KeyError,TypeError):return False


def run(cmd,log,cwd=None,env=None):
    cmd=list(map(str,cmd)); log.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();done=threading.Event()
    def heartbeat():
        while not done.wait(20):print(f'[{log.stem}] running {time.monotonic()-start:.0f}s',flush=True)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:
        with log.open('a',encoding='utf-8',buffering=1) as f:
            f.write('\n'+now()+' '+repr(cmd)+'\n')
            with subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding='utf-8',errors='replace',bufsize=1) as proc:
                try:
                    for line in proc.stdout:
                        print(line,end='',flush=True);f.write(line)
                    code=proc.wait()
                except BaseException:
                    proc.terminate();proc.wait();raise
            f.write(f'\nexit={code} seconds={time.monotonic()-start:.2f}\n');f.flush();os.fsync(f.fileno())
        if code:raise RuntimeError(f'{log.stem} failed: exit {code}; see {log}')
    finally:done.set()
    return round(time.monotonic()-start,2)


def git_head(path):return subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()


def pack(root):
    """Rebuild archive after every completed or failed job; .tmp never included."""
    target=root.with_suffix('.zip');tmp=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for file in sorted(root.rglob('*')):
            if file.is_file() and not file.name.endswith(('.tmp','.part')) and file.name!='waft_partial.npz':
                z.write(file,str(file.relative_to(root)))
    os.replace(tmp,target);return target


def execute_job(job,key,commands,env,repo):
    """Invalidate downstream markers on an upstream mismatch, never silently
    accept stale output. Preserve prior logs, avoid accepting incomplete files.
    """
    invalidated=False
    for stage,cmd in commands.items():
        if not invalidated and marker_valid(job,stage,key):
            print('RESUME: skip',job.name,stage,flush=True);continue
        if not invalidated:
            # Invalidate the *entire* suffix before launching any subprocess;
            # otherwise a disconnect just after an upstream rebuild could
            # leave apparently valid downstream markers from the old attempt.
            suffix=list(commands)[list(commands).index(stage):]
            for dependent in suffix:(job/f'{dependent}.done.json').unlink(missing_ok=True)
            if stage=='tap':(job/'waft_partial.npz').unlink(missing_ok=True)
        # If WAFT itself was interrupted, its partial is legitimate only when
        # TAP was not invalidated and this directory's job manifest matches.
        for filename in STAGES[stage]:(job/filename).unlink(missing_ok=True)
        seconds=run(cmd,job/'logs'/f'{stage}.log',cwd=repo,env=env)
        files={name:digest(job/name) for name in STAGES[stage]}
        atomic_json(job/f'{stage}.done.json',{'job_key':key,'files':files,'seconds':seconds,'finished_utc':now()})
        if stage=='waft':(job/'waft_partial.npz').unlink(missing_ok=True)
        invalidated=True


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--assets',default='/content/drive/MyDrive/assets')
    p.add_argument('--output',default='/content/drive/MyDrive/AI-Media-Lab/results/tracking_v10_3')
    p.add_argument('--cache',default='/content/drive/MyDrive/AI-Media-Lab/model_cache/v8');p.add_argument('--waft-repo',default='/content/WAFT')
    p.add_argument('--limit',type=int,default=3,help='0 = all videos');p.add_argument('--frames',type=int,default=96,help='0 = complete clips')
    p.add_argument('--max-side',type=int,default=768);p.add_argument('--points',type=int,default=128);p.add_argument('--interval',type=int,default=8)
    p.add_argument('--start-frame',type=int,default=0);p.add_argument('--cycle-px',type=float,default=7.5);p.add_argument('--agreement-px',type=float,default=7.5)
    p.add_argument('--match-px',type=float,default=5.);p.add_argument('--spacing',type=float,default=12.);p.add_argument('--glue-score',type=float,default=.8)
    p.add_argument('--element-csv',type=Path,help='Selected ELEMENT AI rows for masked rendering')
    a=p.parse_args()
    if a.limit<0 or a.frames<0 or a.frames==1 or a.start_frame<0 or a.max_side<128 or a.points<4 or a.interval<1 or min(a.cycle_px,a.agreement_px,a.match_px,a.spacing)<=0 or not 0<=a.glue_score<=1:p.error('Invalid settings')
    repo=Path(a.repo).resolve();assets=Path(a.assets).resolve();cache=Path(a.cache).resolve();waft=Path(a.waft_repo).resolve()
    videos=sorted(x for x in assets.rglob('*') if x.is_file() and x.suffix.lower() in EXT)
    if not videos:raise RuntimeError('No video files in '+str(assets))
    selected=videos[:a.limit] if a.limit else videos
    windows=[]
    if a.element_csv:
        import csv,cv2
        with a.element_csv.open(encoding='utf-8-sig',newline='') as file:
            rows=list(csv.DictReader(file))
        if a.limit:rows=rows[:a.limit]
        if not rows or a.frames<2:raise ValueError('Select finite windows')
        selected=[]
        for row in rows:
            matches=[x for x in videos if x.name==row['video_name']]
            if len(matches)!=1:raise ValueError('Missing or ambiguous source '+row['video_name'])
            clip=matches[0]
            element=row['best_element']
            if element not in ('FIRE','WATER','LIGHTNING'):raise ValueError(element)
            cap=cv2.VideoCapture(str(clip))
            fps=cap.get(cv2.CAP_PROP_FPS);length=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
            center=round(float(row['timestamp'])*fps)
            if fps<=0 or center<0 or center>=length or length<2:raise ValueError('Bad window '+str(clip))
            start=max(0,min(length-a.frames,center-a.frames//2))
            selected.append(clip)
            windows.append(dict(element=element,start=start,anchor=center))
    print(f'V10.3: {len(videos)} found, {len(selected)} selected; {a.frames or "all"} native frames, max-side={a.max_side}; MP4 tracking previews',flush=True)
    root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    settings={k:getattr(a,k) for k in ('frames','max_side','points','interval','start_frame','cycle_px','agreement_px','match_px','spacing','glue_score')}
    commit=git_head(repo)
    bootstrap=root/'bootstrap'/commit[:12];bootstrap.mkdir(parents=True,exist_ok=True)
    py=Path('/content/v8_venv_py312/bin/python')
    setup=[sys.executable,'-u',repo/'scripts/colab_tracking_v8.py','--repo',repo,'--assets',assets,'--output',bootstrap,
           '--waft-repo',waft,'--cache',cache,'--setup-only']
    probe='import sys, torch, torchvision, cv2, xformers; from tapnet.tapnextpp.votsp2026.model import TAPNextPP; from lightglue import LightGlue; assert sys.version_info[:2]==(3,12) and torch.__version__.startswith("2.7.0") and torch.cuda.is_available()'
    if py.exists() and subprocess.run([py,'-c',probe],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:setup.append('--skip-install')
    run(setup,bootstrap/'setup.log',cwd=repo)
    env=os.environ.copy();env['PYTHONPATH']=str(repo)+os.pathsep+str(waft);env['PYTHONUNBUFFERED']='1'
    run([py,'-u','-m','unittest','discover','-s',repo/'tests','-p','test_tracking_v10_[123]*.py','-v'],bootstrap/'v10_3_tests.log',cwd=repo,env=env)
    print('Fingerprinting cached model weights and selected clips...',flush=True)
    model_files=[cache/'tapnextpp_512.ckpt',cache/'waft_a1_adaptation.pth',waft/'depth-anything-ckpts/depth_anything_v2_vits.pth',waft/'config/a1/tar-c-t.json']
    provenance={'engine_commit':commit,'waft_commit':git_head(waft),'models':{x.name:digest(x) for x in model_files},
                'environment':subprocess.check_output([py,'-c','import sys,torch,cv2,importlib.metadata as m; print(sys.version, torch.__version__, torch.version.cuda, cv2.__version__); print(sorted([(d.metadata.get("Name"),d.version,d.read_text("direct_url.json")) for d in m.distributions() if (d.metadata.get("Name") or "").lower() in ("xformers","tapnet","lightglue")], key=lambda x:x[0]))'],text=True).strip()}
    # Stable run key includes actual settings, selected clips and model revisions.
    inputs=[]
    for i,x in enumerate(selected):
        print(f'Fingerprint {i+1}/{len(selected)}: {x.name}',flush=True);inputs.append(signature(x))
    manifest={'version':'10.3','settings':settings,'provenance':provenance,'inputs':inputs}
    if windows:
        manifest['element_windows']=windows
        STAGES['manga']=('original.mp4','mask.mp4','manga.mp4','alpha.zip','manga.json')
    run_key=identity(manifest);run_root=root/run_key[:20];run_root.mkdir(exist_ok=True)
    mp=run_root/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise RuntimeError('Run manifest mismatch')
    atomic_json(mp,manifest)
    print('Persistent run:',run_root,flush=True)
    jobs=[]
    for i,source in enumerate(manifest['inputs']):
        key=identity({'run':run_key,'input':source});job=run_root/f'job_{i:03d}_{key[:10]}';job.mkdir(exist_ok=True)
        config={'job_key':key,'source':source};jpath=job/'job.json'
        if jpath.exists() and json.loads(jpath.read_text())!=config:raise RuntimeError('Job manifest mismatch')
        atomic_json(jpath,config)
        cmd=[py,'-u',repo/'scripts/tracking_v10_3_stages.py','--video',source['path'],'--output',job,
             '--tap-checkpoint',model_files[0],'--waft-repo',waft,'--waft-checkpoint',model_files[1],'--waft-config',model_files[3]]
        options=settings.copy()
        if windows:options['start_frame']=windows[i]['start']
        for k,v in options.items():cmd.extend(['--'+k.replace('_','-'),str(v)])
        print(f'\n[{i+1}/{len(selected)}] {Path(source["path"]).name}',flush=True)
        entry={'job':job.name,'video':source['path']}
        try:
            commands={s:cmd+['--stage',s] for s in STAGES}
            if windows:
                commands['manga']=[py,'-u',repo/'scripts/element_manga_stage.py',job,windows[i]['element']]
            execute_job(job,key,commands,env,repo)
            entry.update(status='complete',report=json.loads((job/'report.json').read_text()))
        except Exception as e:
            entry.update(status='failed',error=str(e));print('JOB FAILED:',e,flush=True)
        jobs.append(entry);atomic_json(run_root/'summary.json',{'manifest':manifest,'completed':sum(j['status']=='complete' for j in jobs),'total':len(selected),'jobs':jobs})
        if len(selected)<=3 or (i+1)%10==0 or i+1==len(selected):print('Saved archive:',pack(run_root),flush=True)
    return 0 if all(j['status']=='complete' for j in jobs) else 1

if __name__=='__main__':sys.exit(main())
