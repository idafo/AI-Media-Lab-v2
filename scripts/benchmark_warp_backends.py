"""Compare NumPy warp with optional installed remap backends.

No packages are installed and production code is not modified.
Uses deterministic smooth displacement fields and reports speed + numerical error.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIZES = {"360p": (640, 360), "720p": (1280, 720)}
REPEATS = 7


def median_ms(fn):
    import numpy as np
    fn()  # warm-up
    values = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        out = fn()
        values.append((time.perf_counter() - start) * 1000)
    return float(np.median(values)), out


def run_size(label, width, height):
    import numpy as np
    from effects.turbulent_displacement import warp

    rng = np.random.default_rng(20261224)
    y, x = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.float32)
    image[..., 0] = x / max(1, width - 1)
    image[..., 1] = y / max(1, height - 1)
    image[..., 2] = 0.25 + 0.1 * np.sin(x / 23) * np.cos(y / 19)
    dx = (np.sin(x / 31) + 0.3 * np.cos(y / 17)) * (height * 0.004)
    dy = (np.cos(y / 29) + 0.25 * np.sin(x / 21)) * (height * 0.004)

    base_ms, base = median_ms(lambda: warp(image, dx, dy))
    print(json.dumps({
        "backend": "numpy_current",
        "resolution": f"{width}x{height}",
        "median_ms": round(base_ms, 2),
        "mae_vs_numpy": 0.0,
        "max_abs_error": 0.0,
    }))

    try:
        import cv2
        map_x = (x.astype(np.float32) + dx.astype(np.float32))
        map_y = (y.astype(np.float32) + dy.astype(np.float32))

        def cv_remap():
            return cv2.remap(
                image, map_x, map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        cv_ms, cv_out = median_ms(cv_remap)
        print(json.dumps({
            "backend": "opencv_remap",
            "opencv_version": cv2.__version__,
            "resolution": f"{width}x{height}",
            "median_ms": round(cv_ms, 2),
            "speedup_vs_numpy": round(base_ms / cv_ms, 2),
            "mae_vs_numpy": round(float(np.mean(np.abs(cv_out - base))), 7),
            "max_abs_error": round(float(np.max(np.abs(cv_out - base))), 7),
        }))
    except ImportError:
        print(json.dumps({"backend": "opencv_remap", "status": "SKIPPED", "reason": "opencv-python is not installed"}))

    try:
        from scipy.ndimage import map_coordinates

        def scipy_remap():
            channels = [
                map_coordinates(
                    image[..., c],
                    [map_y, map_x],
                    order=1,
                    mode="nearest",
                    prefilter=False,
                )
                for c in range(3)
            ]
            return np.stack(channels, axis=-1).astype(np.float32, copy=False)

        scipy_ms, scipy_out = median_ms(scipy_remap)
        print(json.dumps({
            "backend": "scipy_map_coordinates",
            "resolution": f"{width}x{height}",
            "median_ms": round(scipy_ms, 2),
            "speedup_vs_numpy": round(base_ms / scipy_ms, 2),
            "mae_vs_numpy": round(float(np.mean(np.abs(scipy_out - base))), 7),
            "max_abs_error": round(float(np.max(np.abs(scipy_out - base))), 7),
        }))
    except ImportError:
        print(json.dumps({"backend": "scipy_map_coordinates", "status": "SKIPPED", "reason": "SciPy is not installed"}))


def main():
    print("AI MEDIA LAB V2 — WARP BACKEND COMPARISON")
    print("No package installation; production warp is unchanged.")
    print(f"One warm-up + {REPEATS} measured runs per backend.")
    for label, (width, height) in SIZES.items():
        run_size(label, width, height)
    print("BACKEND COMPARISON COMPLETE")


if __name__ == "__main__":
    main()
