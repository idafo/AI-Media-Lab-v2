"""Native neural adapters. WAFT must run in its own upstream environment."""
import numpy as np

class TAPNextBackend:
    def __init__(self, checkpoint, device="cuda", resolution=512):
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        self.model = TAPNextPP.from_checkpoint(checkpoint, device=device,
                                               input_resolution=resolution)
        self.state = None

    def step(self, bgr, queries=None):
        if queries is not None:
            self.state = None
        xy, visible, self.state = self.model.track_frame(
            bgr, query_points_xy=queries, state=self.state)
        return np.asarray(xy), np.asarray(visible, dtype=bool)

class WAFTBackend:
    def __init__(self, config, checkpoint, device="cuda"):
        import torch
        from config.parser import json_to_args
        from model import fetch_model
        from utils.utils import load_ckpt
        self.torch = torch
        self.device = device
        args = json_to_args(config)
        args.gpus = [0]
        self.model = fetch_model(args)
        load_ckpt(self.model, checkpoint)
        self.model = self.model.to(device).eval()

    def flow(self, bgr0, bgr1):
        def tensor(frame):
            rgb = np.ascontiguousarray(frame[..., ::-1])
            return self.torch.from_numpy(rgb).permute(2,0,1)[None].float().to(self.device)
        if bgr0.shape != bgr1.shape:
            raise ValueError("frame shapes differ")
        with self.torch.inference_mode():
            result = self.model(tensor(bgr0), tensor(bgr1))
        flow = result["flow"][-1][0].permute(1,2,0).float().cpu().numpy()
        if flow.shape != (*bgr0.shape[:2], 2):
            raise ValueError("unexpected WAFT output shape")
        return flow
