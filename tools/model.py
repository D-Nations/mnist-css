"""Load the weights, make them short for CSS, and run the same network in NumPy."""
import json
import numpy as np
from data import ROOT

DIGITS = 2  # decimals for each weight in the CSS


def load_model(name):
    m = json.loads((ROOT / f"model/{name}.json").read_text())
    p = {k: np.array(v[t]) for k, v in m.items() for t in ("w", "b") if t == "w"}
    b = {k: np.array(v["b"]) for k, v in m.items()}
    # ReLU and max-pooling keep a positive scale. So we can scale each channel to
    # a largest weight of 1 and correct for it in the next layer. This makes two
    # decimals sufficient.
    for a, z in (("conv1", "conv2"), ("conv2", "fc")):
        s = np.abs(p[a]).max((1, 2, 3))
        p[a] /= s[:, None, None, None]; b[a] /= s
        p[z] *= s[None, :, None, None] if z == "conv2" else np.repeat(s, 16)[None]
    # Scale the scores to a largest weight of 1. The softmax puts the scale back.
    scale = np.abs(p["fc"]).max()
    p["fc"] /= scale; b["fc"] /= scale
    p = {k: v.round(DIGITS) for k, v in p.items()}
    b = {k: v.round(DIGITS + 1) for k, v in b.items()}
    return p, b, round(float(scale), 3)


def _conv(x, w, b):
    v = np.lib.stride_tricks.sliding_window_view(x, w.shape[2:], (2, 3))
    return np.maximum(0, np.einsum("nchwab,ocab->nohw", v, w, optimize=True) + b[None, :, None, None])


def predict(model, x14):
    p, b, _ = model
    out = []
    for i in range(0, len(x14), 1000):
        x = _conv(x14[i:i + 1000, None], p["conv1"], b["conv1"])
        n, c, h, w = x.shape
        x = x.reshape(n, c, h // 2, 2, w // 2, 2).max((3, 5))
        x = _conv(x, p["conv2"], b["conv2"]).reshape(n, -1)
        out.append(x @ p["fc"].T + b["fc"])
    return np.concatenate(out)
