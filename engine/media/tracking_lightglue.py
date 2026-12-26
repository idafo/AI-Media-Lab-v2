"""Optional neural feature matching backend; no model loads at import."""
import numpy as np

class LightGlueBackend:
    def __init__(self, device="cuda", max_keypoints=2048):
        import torch
        from lightglue import LightGlue, SuperPoint
        self.torch = torch
        self.device = torch.device(device)
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint").eval().to(self.device)

    def _image(self, rgb):
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("expected RGB uint8 HWC")
        return self.torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).float().div(255).to(self.device)

    def match(self, rgb0, rgb1):
        from lightglue.utils import rbd
        with self.torch.inference_mode():
            a = self.extractor.extract(self._image(rgb0))
            b = self.extractor.extract(self._image(rgb1))
            result = self.matcher({"image0": a, "image1": b})
            a, b, result = [rbd(x) for x in (a,b,result)]
            pairs = result["matches"]
            return (a["keypoints"][pairs[:,0]].cpu().numpy(),
                    b["keypoints"][pairs[:,1]].cpu().numpy(),
                    result["scores"].cpu().numpy())
