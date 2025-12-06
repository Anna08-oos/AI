# pipeline/quality.py
from typing import List, Tuple
from PIL import Image
import numpy as np


def _mean_color_object(obj_rgba: Image.Image) -> np.ndarray:
    arr = np.array(obj_rgba.convert("RGBA"))
    alpha = arr[:, :, 3]
    rgb = arr[:, :, :3]
    mask = alpha > 0
    if mask.sum() == 0:
        return rgb.reshape(-1, 3).mean(axis=0)
    return rgb[mask].mean(axis=0)


def _mean_color_center(img: Image.Image, crop_fraction: float = 0.3) -> np.ndarray:
    w, h = img.size
    cw = int(w * crop_fraction)
    ch = int(h * crop_fraction)
    left = (w - cw) // 2
    top = (h - ch) // 2
    crop = img.crop((left, top, left + cw, top + ch))
    arr = np.array(crop.convert("RGB"))
    return arr.reshape(-1, 3).mean(axis=0)


def filter_by_color_similarity(
    original_obj: Image.Image,
    generated_images: List[Image.Image],
    max_distance: float = 80.0
) -> List[Tuple[Image.Image, float]]:
    """
    Простейший контроль качества:
    - сравниваем средний цвет оригинального изделия с центральной областью
      на сгенерированном изображении
    - если разница слишком большая, отбрасываем
    """
    orig_color = _mean_color_object(original_obj)
    results: List[Tuple[Image.Image, float]] = []

    for img in generated_images:
        center_color = _mean_color_center(img)
        dist = float(np.linalg.norm(orig_color - center_color))
        if dist <= max_distance:
            results.append((img, dist))

    # Сортируем по "похожести" (меньше расстояние = лучше)
    results.sort(key=lambda x: x[1])
    return results