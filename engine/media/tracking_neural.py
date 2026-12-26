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
        self.torch = torch
        self.device = device
        args = json_to_args(config)
        if args.algorithm != "waft-a1":
            raise ValueError("V8 expects WAFT A1 adaptation config")
        args.gpus = [0]
        self.model = fetch_model(args)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError("WAFT checkpoint is not a state dict")
        model_keys = set(self.model.state_dict())
        matched = len(model_keys.intersection(state))
        coverage = matched / max(1, len(model_keys))
        if coverage < 0.90:
            raise ValueError(f"WAFT checkpoint/config mismatch: {coverage:.1%} of model keys found")
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if len(missing) > max(10, int(.10 * len(model_keys))):
            raise ValueError(f"Too many missing WAFT checkpoint keys ({len(missing)})")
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
