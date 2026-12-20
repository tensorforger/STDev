"""Matched inputs for same-image translation."""

import random
from pathlib import Path

import cv2
import numpy as np


def render(path: str, h: int, w: int, seed: int) -> np.ndarray:
    """Aligned HWC RGB uint8 resize with random framing and shared JPEG augmentation."""
    rng = random.Random(seed)
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(path)
    height, width = bgr.shape[:2]
    scale = min(height / h, width / w)
    zoom = rng.uniform(1, min(scale, 1.8)) if scale > 1 else 1
    ch, cw = round(h * scale / zoom), round(w * scale / zoom)
    y, x = rng.randrange(height - ch + 1), rng.randrange(width - cw + 1)
    crop = bgr[y : y + ch, x : x + cw]
    image = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if cw > w else cv2.INTER_CUBIC)
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    if rng.random() < 0.2:
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(75, 98)])
        assert ok
        image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prepare_rgba(path: str, h: int, w: int, seed: int) -> np.ndarray:
    """Produce straight RGBA uint8 [H,W,4], resampling color premultiplied by alpha."""
    if Path(path).parts[-3] != "prism":
        return cv2.cvtColor(render(path, h, w, seed), cv2.COLOR_RGB2RGBA)
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError(path)
    rng = random.Random(seed)
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255
    image[:, :, :3] *= image[:, :, 3:]
    height, width = image.shape[:2]
    scale = min(h / height, w / width) * rng.uniform(0.72, 1.0)
    ch, cw = max(1, round(height * scale)), max(1, round(width * scale))
    image = cv2.resize(
        image, (cw, ch), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    image[:, :, :3] /= np.maximum(image[:, :, 3:], 1e-6)
    canvas = np.zeros((h, w, 4), np.uint8)
    y, x = rng.randrange(h - ch + 1), rng.randrange(w - cw + 1)
    canvas[y : y + ch, x : x + cw] = (image.clip(0, 1) * 255).round().astype(np.uint8)
    return canvas
