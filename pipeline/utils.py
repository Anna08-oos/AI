# pipeline/utils.py
from PIL import Image
import numpy as np


def detect_white_background(
    image: Image.Image,
    threshold: int = 240,
    border_ratio: float = 0.1,
    white_fraction: float = 0.9
) -> bool:
    """
    Простая эвристика определения белого фона:
    — берём рамку по краям
    — считаем долю очень светлых пикселей
    """
    img = image.convert("RGB")
    w, h = img.size
    border_w = max(1, int(w * border_ratio))
    border_h = max(1, int(h * border_ratio))

    top = img.crop((0, 0, w, border_h))
    bottom = img.crop((0, h - border_h, w, h))
    left = img.crop((0, 0, border_w, h))
    right = img.crop((w - border_w, 0, w, h))

    border_imgs = [top, bottom, left, right]
    pixels = np.concatenate([np.array(b).reshape(-1, 3) for b in border_imgs], axis=0)

    white_mask = (pixels[:, 0] > threshold) & (pixels[:, 1] > threshold) & (pixels[:, 2] > threshold)
    frac = white_mask.mean()
    return frac >= white_fraction