"""Single Windows entry point for bounded CPU renders."""
import argparse
import json
import math
import msvcrt
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
import time
import tomllib
from contextlib import contextmanager

from win_guard import run_stage

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "temp" / "safe"
PROFILES = {"SAFE_TEST": (1280, 720, 30, 2, 3),
            "SAFE_PRODUCTION": (1920, 1080, 60, 4, 10)}
PRESETS = {"Original": None, "Thunder": 18, "Inferno": 27, "Dark_Impact": 46, "Action01": 27}
REVISIONS = ("Action01_B", "Action01_C")
PRESETS.update(dict.fromkeys(REVISIONS, 27))
ENV = dict(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def validate(profile, seconds):
    cfg = tomllib.loads((ROOT / "engine/config.toml").read_text("utf8"))
    policy = cfg["safe_mode"]
    required = dict(enabled=True, fail_closed=True, processing_owner="supervisor",
                    require_explicit_approval_per_render=True, approval_reusable=False,
                    automatic_retries=False, subagent_rendering=False,
                    max_concurrent_processing_processes=1, max_total_processing_threads=4,
                    frame_streaming=True, include_child_processes=True,
                    allow_full_video_in_ram=False, default_profile="SAFE_TEST",
                    max_test_duration_seconds=10, scope="project_all_agents")
    if not required.items() <= policy.items():
        raise ValueError("Unsafe policy")
    for key, low, high in (("memory_limit_mib", 128, 2048),
                           ("minimum_free_ram_mib", 2048, 65536),
                           ("poll_ms", 10, 200), ("stage_timeout_seconds", 1, 900)):
        if type(policy[key]) is not int or not low <= policy[key] <= high:
            raise ValueError(key)
    if cfg["compute"] != dict(device="cpu", gpu=False, cuda=False, optix=False,
                              nvenc=False, hardware_decoding=False, hardware_filters=False,
                              hardware_encoding=False) or cfg["processing_environment"] != ENV:
        raise ValueError("Only software processing is allowed")
    if cfg["ffmpeg"] != dict(hwaccel="none", video_encoder="libx264", decoder_threads=1,
                             filter_threads=1, filter_complex_threads=1, encoder_threads=1,
                             x264_params="threads=1:lookahead-threads=1:sync-lookahead=0"):
        raise ValueError("Unexpected FFmpeg policy")
    if cfg["blender"] != dict(background=True,engine="CYCLES",cycles_device="CPU",threads=1):
        raise ValueError("Unsafe Blender policy")
    w,h,fps,threads,maximum = PROFILES[profile]
    if cfg["profiles"][profile] != dict(width=w,height=h,fps=fps,threads=threads,max_seconds=maximum):
        raise ValueError("Unexpected profile")
    seconds = maximum if seconds is None else seconds
    if not math.isfinite(seconds) or not 1/fps <= seconds <= maximum:
        raise ValueError("Duration outside profile")
    return cfg, (w,h,fps,threads,math.floor(seconds*fps))


@contextmanager
def exclusive():
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE/"processing.lock").open("a+b") as file:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def log(event, **details):
    with (STATE/"commands.jsonl").open("a", encoding="utf8") as file:
        file.write(json.dumps(dict(time=time.time(),event=event,**details),allow_nan=False)+"\n")
        file.flush()
        os.fsync(file.fileno())


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("clip",type=int,choices=range(1,76))
    parser.add_argument("output")
    parser.add_argument("--preset",choices=PRESETS,default="Original")
    parser.add_argument("--profile",choices=PROFILES,default="SAFE_TEST")
    parser.add_argument("--seconds",type=float)
    parser.add_argument("--start",type=float)
    args=parser.parse_args()
    cfg, (w,h,fps,threads,count)=validate(args.profile,args.seconds)
    if PRESETS[args.preset] not in (None,args.clip):
        raise ValueError("Preset belongs to a different clip")
    dest=ROOT/"renders"
    dest.mkdir(parents=True, exist_ok=True)
    out=(dest/args.output).resolve()
    if out.parent!=dest or out.suffix.lower()!=".mp4" or ":" in out.name or out.exists():
        raise ValueError("Expected an unused MP4 filename under renders")
    src=(ROOT/f"assets/Demon Slayer - S2E5 ({args.clip}).mp4").resolve(strict=True)
    if src.parent!=ROOT/"assets":
        raise ValueError("Expected a local asset")
    graph=None
    start=args.start
    action = args.preset == "Action01" or args.preset in REVISIONS
    if action:
        if start is not None or count != (90 if fps == 30 else 300):
            raise ValueError("Action01 requires the fixed 3 s preview or 5 s master")
        if args.preset in REVISIONS:
            if args.profile != "SAFE_TEST":
                raise ValueError("Revision is calibrated for 720p30 only")
            graph=json.loads((ROOT/"projects/action01/revision.json").read_text("utf8"))
        else:
            graph=json.loads((ROOT/"projects/action01/action.json").read_text("utf8"))
        start=(48 if fps==30 else 0)*1001/24000
    elif args.preset!="Original":
        graph=json.loads((ROOT/"projects/vfx03/presets.json").read_text("utf8"))[args.preset]
        if graph["clip"]!=args.clip:
            raise ValueError("Preset source mismatch")
        if start is None:
            start=graph["start"]*1001/24000
    if start is None:
        start=0.
    if not math.isfinite(start) or start<0:
        raise ValueError("Invalid source offset")
    winget=Path(os.environ["LOCALAPPDATA"])/"Microsoft/WinGet"
    link=winget/"Links/ffmpeg.exe"
    if not link.is_file():
        # Packaged shells can redirect LOCALAPPDATA to a private directory.
        found=shutil.which("ffmpeg.exe")
        if not found:
            raise FileNotFoundError("WinGet FFmpeg executable unavailable")
        link=Path(found)
        winget=link.parent.parent
        if (not link.is_absolute() or link.parts[-5:] !=
                ("Local","Microsoft","WinGet","Links","ffmpeg.exe")):
            raise PermissionError("Unexpected FFmpeg location")
    exe=link.resolve(strict=True)
    if exe.name.lower()!="ffmpeg.exe" or not exe.is_relative_to(winget.resolve(strict=True)):
        raise PermissionError("Unexpected WinGet target")
    ff=[str(exe),"-nostdin","-v","error","-n","-cpucount","1",
        "-filter_threads","1","-filter_complex_threads","1"]
    nonce=secrets.token_hex(4)
    print(args.profile,src,start,args.preset,w,h,fps,count/fps,threads,out,flush=True)
    if not sys.stdin.isatty() or input(f"Single render approval: type {nonce} > ").strip()!=nonce:
        raise PermissionError("Explicit interactive approval required")
    with exclusive(), tempfile.TemporaryDirectory(dir=STATE) as temp:
        work=Path(temp)
        raw=work/"framebuffer.rgb"
        final=work/"result.mp4"
        expected=w*h*3*count
        if shutil.disk_usage(work).free < expected+1024**3:
            raise OSError("Insufficient space for bounded disk buffer")
        env={k:v for k,v in os.environ.items() if k.upper() in
             {"SYSTEMROOT","WINDIR","SYSTEMDRIVE","COMSPEC","USERPROFILE","LOCALAPPDATA"}}
        env.update(ENV,TEMP=temp,TMP=temp,OMP_THREAD_LIMIT="1",BLIS_NUM_THREADS="1")
        policy=cfg["safe_mode"]
        log("approved",profile=args.profile,preset=args.preset,graph=graph,output=str(out),
            frames=count,fps=fps,width=w,height=h,thread_budget=threads,policy=policy,env=ENV)
        def stage(command):
            run_stage(command,env,threads,policy,log)
        try:
            seek=["-ss",str(start)]
            timing=f"fps={fps}"
            audio=[]
            mapping=["-an"]
            if action:
                seek=[]
                # Match round(i*60/24) in projects/audit/render.py, including ties to even.
                timing=("trim=start_frame=48,settb=1/30,setpts=floor(N*1.25+0.5),fps=30" if fps==30 else
                        "settb=1/60,setpts='floor(N*2.5+0.5)-eq(mod(N,4),1)',fps=60")
                if fps==60:
                    track=ROOT/"renders/audit/master/A_1080.mp4"
                    audio=["-protocol_whitelist","file","-hwaccel","none","-threads","1",
                           "-vn","-i",str(track)]
                    mapping=["-map","0:v:0","-map","1:a:0","-c:a","copy","-t","5"]
            stage(ff+["-protocol_whitelist","file","-f","mov","-hwaccel","none","-threads","1",
                      "-c:v","h264",*seek,"-i",str(src),"-map","0:v:0","-an",
                      "-vf",f"{timing},scale={w}:{h},format=rgb24","-frames:v",str(count),
                      "-threads:v","1","-c:v","rawvideo","-f","rawvideo",str(raw)])
            if raw.stat().st_size!=expected:
                raise ValueError("Short source or incomplete decode")
            if args.preset!="Original":
                (work/"graph.json").write_text(json.dumps(graph,allow_nan=False),"utf8")
                stage([sys._base_executable,"-I","-S","-B",str(ROOT/"engine/safe_worker.py"),
                       str(raw),args.profile,args.preset,str(count)])
            stage(ff+["-hwaccel","none","-threads","1","-f","rawvideo","-pix_fmt","rgb24",
                      "-video_size",f"{w}x{h}","-framerate",str(fps),"-i",str(raw),
                      *audio,*mapping,"-frames:v",str(count),"-vf","scale=out_color_matrix=bt709,format=yuv420p",
                      "-colorspace","bt709","-c:v","libx264","-threads:v","1",
                      "-x264-params",cfg["ffmpeg"]["x264_params"],"-tune","zerolatency",
                      "-preset","veryfast","-crf","15",str(final)])
            if not final.stat().st_size:
                raise OSError("Empty result")
            final.rename(out)
        except BaseException as exc:
            log("stop",reason=str(exc))
            raise
        log("complete",output=str(out))


if __name__=="__main__":
    main()
