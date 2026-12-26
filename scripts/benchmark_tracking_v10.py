"""Bounded sequential benchmark. No video rendering or source writes."""
import argparse, json, subprocess, sys, shutil, zipfile
from pathlib import Path
EXT={".mp4",".mkv",".mov",".avi",".m4v",".webm"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--assets",default="/content/drive/MyDrive/assets")
    p.add_argument("--output",required=True)
    p.add_argument("--limit",type=int,default=3,help="0 selects every video")
    p.add_argument("--frames",type=int,default=96)
    p.add_argument("--sizes",type=int,nargs="+",default=[768,1280,1920])
    p.add_argument("--offsets",type=int,nargs="+",default=[0])
    a=p.parse_args()
    root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    repo=Path(__file__).resolve().parents[1]
    videos=sorted(x for x in Path(a.assets).rglob("*") if x.is_file() and x.suffix.lower() in EXT)
    rows=[]
    try:
        if not videos:raise RuntimeError("No footage")
        for idx,video in enumerate(videos[:a.limit or None]):
            for offset in a.offsets:
                for size in a.sizes:
                    out=root/f"video_{idx:03d}_offset_{offset}_size_{size}"
                    out.mkdir(exist_ok=True)
                    marker=out/"benchmark_result.json"
                    if marker.exists():
                        old=json.loads(marker.read_text())
                        if old.get("exit")==0:
                            rows.append(old);continue
                    cmd=[sys.executable,"-u",str(repo/"scripts/colab_tracking_v8.py"),
                         "--repo",str(repo),"--assets",a.assets,"--output",str(out),
                         "--video-index",str(idx),"--start-frame",str(offset),
                         "--frames",str(a.frames),"--max-side",str(size)]
                    if Path("/content/v8_venv_py312/bin/python").exists():
                        cmd.append("--skip-install")
                    print("BENCHMARK",idx,video.name,offset,size,flush=True)
                    with (out/"benchmark.log").open("w") as log:
                        rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
                    report=out/"report.json"
                    row={"video":str(video),"offset":offset,"size":size,"exit":rc,
                         "report":json.loads(report.read_text()) if report.exists() else None}
                    marker.write_text(json.dumps(row,indent=2));rows.append(row)
                    (root/"summary.json").write_text(json.dumps(rows,indent=2))
                    # Preserve numerical outputs; omit decoded source frame copies from ZIP.
    finally:
        (root/"summary.json").write_text(json.dumps(rows,indent=2))
        archive=root.with_suffix(".zip")
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
            for file in sorted(root.rglob("*")):
                if file.is_file() and "frames" not in file.relative_to(root).parts:
                    z.write(file,file.relative_to(root))
        print("ZIP",archive,flush=True)
    return 0 if rows and all(r["exit"]==0 for r in rows) else 6

if __name__=="__main__":sys.exit(main())
