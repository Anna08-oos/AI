# pipeline/attributes.py
from typing import Dict
from PIL import Image
import numpy as np


def _category_from_text(text: str) -> str:
    t = text.lower()
    if "кольцо" in t or "ring" in t:
        return "ring"
    if "серьг" in t or "earring" in t or "пусет" in t or "гвоздик" in t:
        return "earring"
    if "кулон" in t or "подвеск" in t or "ожерель" in t or "колье" in t or "necklace" in t:
        return "necklace"
    return "jewelry"


def _metal_from_text(text: str) -> str:
    t = text.lower()
    if "золото" in t or "gold" in t:
        return "gold"
    if "серебро" in t or "silver" in t:
        return "silver"
    if "розов" in t and "золото" in t or "rose gold" in t:
        return "rose gold"
    return "unknown"


def _stone_from_text(text: str) -> str:
    t = text.lower()
    if "бриллиан" in t or "diamond" in t:
        return "diamond"
    if "изумруд" in t or "emerald" in t:
        return "emerald"
    if "сапфир" in t or "sapphire" in t:
        return "sapphire"
    if "без встав" in t or "no stone" in t:
        return "none"
    return "unknown"


def _metal_from_image(image: Image.Image, mask=None) -> str:
    """
    Очень грубая эвристика по среднему цвету.
    """
    img = image.convert("RGB")
    arr = np.array(img)
    if mask is not None:
        arr = arr[mask > 0]
        if arr.size == 0:
            arr = np.array(img).reshape(-1, 3)

    mean = arr.mean(axis=0)
    r, g, b = mean
    if r > 160 and g > 160 and b > 160:
        return "silver"
    if r > g + 15 and g > b:
        return "gold"
    if r > g and b > g:
        return "rose gold"
    return "unknown"


def extract_attributes(object_image: Image.Image, text_description: str, mask=None) -> Dict:
    """
    Извлекаем:
    - category: ring / earring / necklace / jewelry
    - metal: gold / silver / rose gold / unknown
    - stone: diamond / emerald / sapphire / none / unknown
    """
    category = _category_from_text(text_description)
    metal_text = _metal_from_text(text_description)
    stone = _stone_from_text(text_description)

    metal = metal_text
    if metal == "unknown":
        metal = _metal_from_image(object_image, mask)

    return {
        "category": category,
        "metal": metal,
        "stone": stone,
    }