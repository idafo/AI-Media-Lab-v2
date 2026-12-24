# Safe rendering and workstation constraints

The original project recorded GPU driver instability (VIDEO_TDR_FAILURE on nvlddmkm.sys) during rendering. Until explicitly retested and approved, the project keeps a conservative CPU-only policy.

- Do not use CUDA/OptiX/NVENC or hardware decode/encode in the safe path.
- FFmpeg: software decode; libx264 encode.
- One render process at a time; bounded thread count and frame buffers.
- Preview defaults: 1280x720, 30 FPS, up to 3 seconds, at most 2 threads.
- Production profile: 1920x1080, 60 FPS, up to 10 seconds, at most 4 threads; requires separate explicit approval for each run.
- Do not run render scripts directly. Route through the audited safe entry point only.
- Before each render, show exact inputs, output, duration, resolution, FPS, threads, and expected resource use; wait for a fresh one-time approval.
- Never infer permission from a general instruction to continue the project.
- If the safe route or resource limits cannot be verified, stop and ask.

This policy can be changed only after a deliberate stability test and explicit user decision. Never silently weaken it.
