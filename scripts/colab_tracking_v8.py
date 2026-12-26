"""V8 Colab T4 diagnostics: isolated Python 3.12 + Torch 2.7/cu128.

This script is for a user-approved Colab run. It does NOT mutate Colab's
Python 3.13 or the V7 branch, and never starts a video render.
The calling notebook is responsible for a ZIP download in finally.
"""
import argparse, datetime, json, os, pathlib, shutil, subprocess, sys
import time, traceback, urllib.request

TAP_URL="https://storage.googleapis.com/gresearch/tapnextpp/tapnextpp_512.ckpt"
DEPTH_URL="https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true"
WAFT_GDRIVE="1CxzBQx0iSg6AyIgt6MF0ROlF_cAeZLPC"
EXT={".mp4",".mkv",".mov",".avi",".m4v",".webm"}

def run(cmd,log,cwd=None,env=None):
    cmd=list(map(str,cmd));log=pathlib.Path(log)
    log.parent.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    with log.open("w",encoding="utf-8") as f:
        f.write("COMMAND: "+repr(cmd)+"\nCWD: "+str(cwd)+"\n");f.flush()
        process=subprocess.run(cmd,cwd=str(cwd) if cwd else None,
            env=env,stdout=f,stderr=subprocess.STDOUT,check=False)
        f.write(f"\nexit={process.returncode} seconds={time.monotonic()-t:.1f}\n")
    print(f"{log.stem}: exit={process.returncode} ({time.monotonic()-t:.1f}s)",flush=True)
    if process.returncode:
        last="\n".join(log.read_text(errors="replace").splitlines()[-12:])
        raise RuntimeError(f"{log.stem} failed:\n{last}")

def download(url,dest):
    dest=pathlib.Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size>100_000:
        print("Cached:",dest,flush=True);return
    temp=dest.with_name(dest.name+".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers={
            "User-Agent":"AI-Media-Lab-V8/1.0"}),timeout=120) as stream:
            with temp.open("wb") as target:shutil.copyfileobj(stream,target)
        if temp.stat().st_size<100_000:raise RuntimeError("Checkpoint is empty/too small")
        temp.replace(dest)
    finally:
        if temp.exists():temp.unlink()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",required=True)
    parser.add_argument("--assets",default="/content/drive/MyDrive/assets")
    parser.add_argument("--waft-repo",default="/content/WAFT")
    parser.add_argument("--output",required=True)
    parser.add_argument("--cache",default="/content/drive/MyDrive/AI-Media-Lab/model_cache/v8")
    parser.add_argument("--waft-checkpoint",default="")
    parser.add_argument("--frames",type=int,default=24)
    parser.add_argument("--max-side",type=int,default=768)
    parser.add_argument("--points",type=int,default=128)
    parser.add_argument("--video-index",type=int,default=0)
    parser.add_argument("--start-frame",type=int,default=0)
    parser.add_argument("--skip-install",action="store_true")
    parser.add_argument("--setup-only",action="store_true",help="Prepare isolated environment and model weights only")
    parser.add_argument("--skip-downloads",action="store_true")
    a=parser.parse_args()
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    logs=root/"logs";logs.mkdir(exist_ok=True)
    repo=pathlib.Path(a.repo).resolve()
    waft=pathlib.Path(a.waft_repo).resolve()
    cache=pathlib.Path(a.cache).resolve();cache.mkdir(parents=True,exist_ok=True)
    stages={}
    state={"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host_python":sys.version,"host_python_modified":False,
        "target_environment":"isolated Python3.12 torch2.7 cu128",
        "source_assets":str(a.assets),"stages":stages}
    def save():
        (root/"stages.json").write_text(json.dumps(stages,indent=2,ensure_ascii=False))
        (root/"launcher_state.json").write_text(json.dumps(state,indent=2,ensure_ascii=False))
    def attempt(name,callback):
        print("==",name,"==",flush=True);t=time.monotonic()
        try:
            callback()
            stages[name]={"ok":True,"seconds":round(time.monotonic()-t,2)}
            return True
        except BaseException as e:
            (logs/f"{name}_failure.txt").write_text(traceback.format_exc())
            stages[name]={"ok":False,"seconds":round(time.monotonic()-t,2),"error":str(e)}
            print("FAILED:",name,str(e),flush=True)
            return False
        finally:save()

    tool=pathlib.Path("/content/v8_uv_bootstrap")
    env=os.environ.copy()
    env["PYTHONPATH"]=str(tool)+os.pathsep+env.get("PYTHONPATH","")
    venv=pathlib.Path("/content/v8_venv_py312")
    py=venv/"bin"/"python"
    uv=[sys.executable,"-m","uv"]
    def uvstep(label,args):
        run(uv+args,logs/f"{label}.log",env=env)

    def install():
        if a.skip_install:
            if not py.is_file():raise RuntimeError("Isolated Python environment absent")
            return
        if not (tool/"uv").exists():
            run([sys.executable,"-m","pip","install","--target",tool,"uv==0.9.9"],
                logs/"bootstrap_uv.log")
        uvstep("install_python312",["python","install","3.12"])
        if not py.exists():uvstep("create_venv",["venv","--python","3.12",venv])
        uvstep("install_torch27",["pip","install","--python",py,
            "torch==2.7.0","torchvision==0.22.0",
            "--index-url","https://download.pytorch.org/whl/cu128"])
        uvstep("inference_dependencies",["pip","install","--python",py,
            "numpy>=1.26,<2.3","opencv-python-headless","scipy","einops",
            "timm","safetensors","huggingface-hub","packaging","Pillow",
            "absl-py","tqdm","gdown","pytest","matplotlib",
            "jaxtyping","typeguard","kornia"])
        # Install inference sources without unrelated JAX/TF training extras.
        uvstep("install_tapnet",["pip","install","--python",py,"--no-deps",
            "git+https://github.com/google-deepmind/tapnet.git"])
        uvstep("install_lightglue",["pip","install","--python",py,"--no-deps",
            "git+https://github.com/cvg/LightGlue.git"])
        uvstep("install_xformers",["pip","install","--python",py,"--no-deps",
            "xformers==0.0.30"])

    if not attempt("isolated_env",install):return 2

    def probe():
        code=("import sys,torch,torchvision,cv2,xformers;"
              "print(sys.version,torch.__version__,torch.version.cuda);"
              "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA');"
              "assert torch.cuda.is_available()")
        run([py,"-c",code],logs/"probe.log")
    if not attempt("gpu_probe",probe):return 3

    def validate():
        if not waft.is_dir():
            run(["git","clone","--depth","1",
                 "https://github.com/princeton-vl/WAFT.git",waft],
                logs/"clone_waft.log")
        for label,source in (("engine",repo),("WAFT",waft)):
            state[label+"_commit"]=subprocess.check_output(
                ["git","rev-parse","HEAD"],cwd=source,text=True).strip()
        if not (waft/"config/a1/tar-c-t.json").is_file():
            raise RuntimeError("WAFT A1 config missing: "+str(waft))
        if not (waft/"thirdparty/DepthAnythingV2/depth_anything_v2/dpt.py").is_file():
            raise RuntimeError("DepthAnythingV2 WAFT code missing")
        if not (repo/"scripts/tracking_v8_stages.py").is_file():
            raise RuntimeError("V8 stages script missing")
    if not attempt("source_check",validate):return 4

    def unit_tests():
        unit_env=os.environ.copy()
        unit_env["PYTHONPATH"]=str(repo)
        run([py,"-m","pytest","-q",repo/"tests/test_tracking_v8_stages.py",
             repo/"tests/test_tracking_fusion.py",repo/"tests/test_tracking_identity.py"],
            logs/"cpu_unit_tests.log",cwd=repo,env=unit_env)
    if not attempt("cpu_unit_tests",unit_tests):return 4


    def stage(name,extra,cwd=repo):
        subenv=os.environ.copy()
        subenv["PYTHONPATH"]=str(repo)+os.pathsep+str(waft)
        run([py,repo/"scripts/tracking_v8_stages.py","--stage",name,
            "--output",root]+list(extra),logs/f"{name}.log",cwd=cwd,env=subenv)

    def prepare():
        videos=sorted(x for x in pathlib.Path(a.assets).rglob("*")
            if x.is_file() and x.suffix.lower() in EXT)
        if not videos:raise RuntimeError("No videos in "+str(a.assets))
        state["selected_video"]=str(videos[a.video_index]);state["video_count"]=len(videos)
        stage("prepare",["--video",videos[a.video_index],"--frames",a.frames,
            "--max-side",a.max_side,"--points",a.points,"--start-frame",a.start_frame])
    if not a.setup_only and not attempt("prepare",prepare):return 5

    tap=cache/"tapnextpp_512.ckpt"
    waft_ckpt=pathlib.Path(a.waft_checkpoint) if a.waft_checkpoint else cache/"waft_a1_adaptation.pth"
    depth=waft/"depth-anything-ckpts"/"depth_anything_v2_vits.pth"

    def tap_weights():
        if not a.skip_downloads:download(TAP_URL,tap)
        if not tap.exists() or tap.stat().st_size<100_000:
            raise RuntimeError("Missing or short TAPNext++ checkpoint")
        state["tap_checkpoint"]=str(tap)

    def waft_weights():
        if not a.skip_downloads:
            if not waft_ckpt.exists() or waft_ckpt.stat().st_size<100_000:
                run([py,"-m","gdown","https://drive.google.com/uc?id="+WAFT_GDRIVE,"-O",waft_ckpt],
                    logs/"download_waft.log")
            if a.setup_only:
                cached_depth=cache/"depth_anything_v2_vits.pth"
                if depth.exists() and depth.stat().st_size>100_000 and not cached_depth.exists():
                    temp=cached_depth.with_suffix(".part");shutil.copyfile(depth,temp);temp.replace(cached_depth)
                download(DEPTH_URL,cached_depth)
                depth.parent.mkdir(parents=True,exist_ok=True)
                if not depth.exists() or depth.stat().st_size!=cached_depth.stat().st_size:
                    temp=depth.with_suffix(".part");shutil.copyfile(cached_depth,temp);temp.replace(depth)
            else:download(DEPTH_URL,depth)
        for file in (waft_ckpt,depth):
            if not file.exists() or file.stat().st_size<100_000:
                raise RuntimeError("Missing or short WAFT weight file "+str(file))
        state["waft_checkpoint"]=str(waft_ckpt)
        state["depth_checkpoint"]=str(depth)

    tap_weights_ok=attempt("tap_weights",tap_weights)
    waft_weights_ok=attempt("waft_weights",waft_weights)
    if a.setup_only:
        state["status"]="setup_complete" if tap_weights_ok and waft_weights_ok else "setup_failed"
        save();return 0 if state["status"]=="setup_complete" else 6
    if tap_weights_ok:
        track_ok=attempt("tap",lambda:stage("tap",["--tap-checkpoint",tap]))
    else:
        track_ok=False;stages["tap"]={"ok":False,"skipped":"TAPNext weights missing"};save()
    if track_ok:
        if waft_weights_ok:
            attempt("waft",lambda:stage("waft",[
                "--waft-repo",waft,
                "--waft-config",waft/"config/a1/tar-c-t.json",
                "--waft-checkpoint",waft_ckpt],cwd=waft))
        else:
            stages["waft"]={"ok":False,"skipped":"WAFT weights missing"};save()
        attempt("glue",lambda:stage("glue",[]))
    else:
        for name in ("waft","glue"):
            stages[name]={"ok":False,"skipped":"TAPNext failed"}
        save()

    if stages.get("waft",{}).get("ok") and stages.get("glue",{}).get("ok"):
        attempt("finalize",lambda:stage("finalize",[]))
    attempt("report",lambda:stage("report",[]))
    state["status"]="complete" if all(stages.get(name,{}).get("ok")
        for name in ("tap","waft","glue","finalize","report")) else "partial_or_failed"
    save()
    return 0 if state["status"]=="complete" else 6

if __name__=="__main__":
    try:code=main()
    except Exception:
        print(traceback.format_exc(),flush=True)
        code=99
    sys.exit(code)
