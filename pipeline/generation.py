# pipeline/generation.py
from typing import List
from PIL import Image, ImageFilter, ImageChops
import torch

from .config import inpaint_pipe, DEVICE
from .prompts import build_interior_prompt


def generate_catalog_image(
    object_rgba: Image.Image,
    canvas_size=(1024, 1024),
    bg_color=(255, 255, 255)
) -> Image.Image:
    """
    Простое "каталожное" изображение:
    - белый фон
    - центрированный объект
    - лёгкая тень под изделием
    """
    canvas = Image.new("RGB", canvas_size, bg_color)
    w, h = object_rgba.size

    max_obj_size = int(min(canvas_size) * 0.6)
    scale = min(max_obj_size / w, max_obj_size / h)
    new_w, new_h = int(w * scale), int(h * scale)
    obj_resized = object_rgba.resize((new_w, new_h), Image.LANCZOS)

    x = (canvas_size[0] - new_w) // 2
    y = (canvas_size[1] - new_h) // 2

    alpha = obj_resized.split()[-1]
    shadow = Image.new("RGBA", obj_resized.size, (0, 0, 0, 150))
    shadow.putalpha(alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=10))

    canvas_rgba = canvas.convert("RGBA")
    canvas_rgba.paste(shadow, (x + 5, y + 5), shadow)
    canvas_rgba.paste(obj_resized, (x, y), obj_resized)

    return canvas_rgba.convert("RGB")


def generate_interior_images(
    object_rgba: Image.Image,
    attrs,
    text_description: str,
    num_images: int = 3,
    canvas_size=(768, 768)
) -> List[Image.Image]:
    """
    Генерация интерьерных фото с помощью инпейнтинга:
    - вставляем объект в центр холста
    - маской говорим модели: фон можно менять, объект — нет
    """
    prompt = build_interior_prompt(attrs, text_description)

    canvas = Image.new("RGBA", canvas_size, (200, 200, 200, 255))
    w, h = object_rgba.size
    max_obj_size = int(min(canvas_size) * 0.5)
    scale = min(max_obj_size / w, max_obj_size / h)
    new_w, new_h = int(w * scale), int(h * scale)
    obj_resized = object_rgba.resize((new_w, new_h), Image.LANCZOS)

    x = (canvas_size[0] - new_w) // 2
    y = (canvas_size[1] - new_h) // 2

    # Вставляем объект
    canvas.paste(obj_resized, (x, y), obj_resized)

    # Маска: фон=255 (можно менять), объект=0 (нельзя трогать)
    mask = Image.new("L", canvas_size, 255)
    obj_mask = Image.new("L", canvas_size, 0)
    alpha = obj_resized.split()[-1]
    obj_mask.paste(alpha, (x, y))
    mask = ImageChops.subtract(mask, obj_mask)

    images: List[Image.Image] = []
    for i in range(num_images):
        generator = torch.Generator(device=DEVICE).manual_seed(1000 + i)
        with torch.autocast("cuda" if DEVICE == "cuda" else "cpu"):
            result = inpaint_pipe(
                prompt=prompt,
                image=canvas.convert("RGB"),
                mask_image=mask,
                num_inference_steps=30,
                guidance_scale=7.5,
                generator=generator,
            )
        images.append(result.images[0])

    return images