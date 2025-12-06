# pipeline/segmentation.py
from rembg import remove
from PIL import Image
import numpy as np
import io


def segment_product(image: Image.Image):
    """
    Сегментация товара:
    - вход: исходное изображение
    - выход:
      - obj_cropped: вырезанный объект RGBA
      - mask_cropped: маска (numpy, 0..255)
      - bbox: координаты bbox (min_x, min_y, max_x, max_y)
    """
    input_image = image.convert("RGBA")
    out_bytes = remove(input_image)  # возвращает PNG в байтах
    obj_rgba = Image.open(io.BytesIO(out_bytes)).convert("RGBA")

    alpha = obj_rgba.split()[-1]
    mask = np.array(alpha)

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        # На всякий случай — если сегментация не сработала
        bbox = (0, 0, obj_rgba.width, obj_rgba.height)
    else:
        min_x, max_x = xs.min(), xs.max()
        min_y, max_y = ys.min(), ys.max()
        bbox = (min_x, min_y, max_x, max_y)

    obj_cropped = obj_rgba.crop(bbox)
    mask_cropped = mask[min_y:max_y + 1, min_x:max_x + 1]

    return obj_cropped, mask_cropped, bbox