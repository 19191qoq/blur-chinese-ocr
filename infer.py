"""Inference for the continuous-blur Chinese character classifiers.

Two checkpoints are included, both with the same 3796-class vocabulary and the
same small CNN (Net, 3,509,972 parameters):

  * similar3_blur : general continuous-blur model (stage3_similar3, general r2)
  * heavy_run3    : heavy-blur specialist (重度模糊专项 heavy_run3)

Both models work on one character cell at a time. Given a grayscale screenshot
and cell centers/pitch (in original-image pixels), they extract 16x16 patches
with `grid_sample`, invert the grayscale (`(255 - gray) / 255`), and return
per-cell log-probabilities over the vocabulary.
"""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from net import Net

HERE = Path(__file__).resolve().parent
MODELS = {
    "similar3_blur": HERE / "models" / "similar3_blur",
    "heavy_run3": HERE / "models" / "heavy_run3",
}


class Reader:
    def __init__(self, weights="similar3_blur", device="cpu"):
        if isinstance(weights, str) and weights in MODELS:
            weights = MODELS[weights]
        self.weights = Path(weights)
        self.device = device
        meta = json.loads((self.weights / "model.json").read_text(encoding="utf-8"))
        self.vocab = meta["vocab"]
        self.model = Net(len(self.vocab))
        self.model.load_state_dict(load_file(str(self.weights / "model.safetensors")))
        self.model.to(device).eval()

    @torch.inference_mode()
    def scores(self, gray, centers, pitch, transforms=((0, 0, 1),), gain=1):
        """Return log-probabilities.

        gray:     HxW uint8/float grayscale array (dark text on light background).
        centers:  (N, 2) float array of character center x/y in pixels.
        pitch:    scalar or (N,) character pitch in pixels.
        transforms: iterable of (dx, dy, scale) alignment hypotheses; results are
                    returned for each transform, shape (T, N, vocab_size).
        """
        im = torch.as_tensor(np.asarray(gray, dtype=np.float32), device=self.device)[None, None]
        c = torch.as_tensor(np.asarray(centers), dtype=torch.float32, device=self.device)[:, None, None, :]
        wh = torch.tensor([gray.shape[1], gray.shape[0]], dtype=torch.float32, device=self.device)
        v = torch.arange(-15, 16, 2, dtype=torch.float32, device=self.device)
        yy, xx = torch.meshgrid(v, v, indexing="ij")
        xy = torch.stack([xx, yy], -1)[None]
        p = torch.tensor(np.broadcast_to(pitch, (len(c),)).copy(), device=self.device).float()[:, None, None, None]
        all_probs = []
        for dx, dy, sz in transforms:
            grid = c + (xy * sz + torch.tensor([dx, dy], device=self.device)) * p / 32
            patch = F.grid_sample(
                im.expand(len(c), -1, -1, -1),
                2 * (grid + 0.5) / wh - 1,
                padding_mode="border",
                align_corners=False,
            )
            logits = torch.cat([self.model((255.0 - v) * gain / 255.0) for v in patch.split(384)])
            all_probs.append(F.log_softmax(logits, dim=-1).cpu().numpy())
        return np.array(all_probs)

    @torch.inference_mode()
    def predict(self, gray, centers, pitch, topk=5):
        """Top-k candidates per cell: list of [(char, prob), ...] for each center."""
        logp = self.scores(gray, centers, pitch)[0]
        probs = np.exp(logp)
        out = []
        for row in probs:
            idx = np.argsort(-row)[:topk]
            out.append([(self.vocab[int(i)], float(row[i])) for i in idx])
        return out

    @torch.inference_mode()
    def predict_patch(self, gray_patch, topk=5):
        """Predict from a cropped single-character image (dark text on light background)."""
        import cv2

        g = np.asarray(gray_patch, dtype=np.float32)
        if g.ndim == 3:
            g = cv2.cvtColor(gray_patch.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy((255.0 - g) / 255.0).clamp(0, 1)[None, None].to(self.device)
        prob = self.model(x).softmax(-1)[0].cpu().numpy()
        idx = np.argsort(-prob)[:topk]
        return [(self.vocab[int(i)], float(prob[i])) for i in idx]


def read_gray(path):
    import cv2

    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f"cannot read image: {path}")
    return im
