import argparse, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def main():
    a=argparse.ArgumentParser(); a.add_argument('paths',nargs='*',default=['references','tutorials']); args=a.parse_args()
    out=[]
    for name in args.paths:
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT): raise ValueError('Outside project')
        if not p.exists(): raise FileNotFoundError(p)
        for f in sorted(p.rglob('*') if p.is_dir() else [p]):
            if f.is_file() and f.name!='.gitkeep' and f.resolve().is_relative_to(ROOT): out.append({'path':f.relative_to(ROOT).as_posix(),'bytes':f.stat().st_size,'sha256':digest(f)})
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
