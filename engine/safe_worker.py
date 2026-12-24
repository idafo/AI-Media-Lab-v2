"""One-frame in-place pass over a private, bounded raw file."""
import json
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "engine"))
    from win_guard import require_job
    require_job()
    from safe import PROFILES, STATE, PRESETS, REVISIONS, validate
    raw, profile, preset, count_arg = sys.argv[1:]
    path = Path(raw).resolve(strict=True)
    if path.parent.parent != STATE or path.name != "framebuffer.rgb":
        raise PermissionError("Unexpected scratch path")
    validate(profile, None)
    w,h,fps,_,seconds = PROFILES[profile]
    count = int(count_arg)
    length = w*h*3
    if not 1 <= count <= seconds*fps or path.stat().st_size != length*count:
        raise ValueError("Unexpected frame count")
    if not PRESETS[preset]:
        raise ValueError("No graph selected")
    sys.path[:0] = [str(root), str(root/".venv/Lib/site-packages")]
    import numpy as np
    from engine.graph import compose
    from effects import deep_glow, shine, saber, optical_flares, edge_rays, light_sweep
    from effects import turbulent_displacement, shockwave, energy_trails, procedural_particles, dark_hit
    graph = json.loads((path.parent/"graph.json").read_text("utf8"))
    if graph["clip"] != PRESETS[preset]:
        raise ValueError("Preset source mismatch")
    y,x = np.ogrid[:h,:w]
    rim = np.clip((np.hypot(x/w-.51,y/h-.43)-.21)*4,0,1).astype("f")
    with path.open("r+b", buffering=0) as buf:
        for n in range(count):
            rgb = np.frombuffer(buf.read(length), "uint8").reshape(h,w,3)
            masks = {"rim":rim}
            t = n/fps
            if preset=="Action01":
                # Key times refer to source drawings, never to the music grid.
                if fps==60:
                    t = (n//10)*4 + (0 if n%10<2 else 1 if n%10<5 else 2 if n%10<8 else 3)
                else:
                    t = 48 + (n//5)*4 + (0,1,1,2,3)[n%5]
                masks["blade"] = np.clip((.39-y/h)*12,0,1).astype("f") * np.ones((1,w),"f")
                masks["release"] = np.clip((x/w-.46)*5,0,1).astype("f") * np.ones((h,1),"f")
            if preset in REVISIONS:
                from projects.action01.revision import composite
                drawing = 48 + (n//5)*4 + (0,1,1,2,3)[n%5]
                result = composite(rgb, graph, drawing, preset=="Action01_C")
            else:
                result = compose(rgb, graph, t, masks)
            if result.shape != rgb.shape or result.dtype != rgb.dtype:
                raise ValueError("Unexpected frame layout")
            buf.seek(n*length)
            if buf.write(result.tobytes()) != length:
                raise OSError("Incomplete write")
            del rgb, result


if __name__=="__main__":
    main()
