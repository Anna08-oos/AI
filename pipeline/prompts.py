# pipeline/prompts.py
from typing import Dict


def build_catalog_prompt(attrs: Dict, text_description: str) -> str:
    metal = attrs.get("metal", "metal")
    category = attrs.get("category", "jewelry")
    stone = attrs.get("stone", "stone")

    stone_part = ""
    if stone not in ("unknown", "none"):
        stone_part = f" with a {stone}"
    if stone == "none":
        stone_part = " without any gemstones"

    base = (
        f"A highly detailed studio product photo of a {metal} {category}{stone_part}, "
        f"jewelry photography, 8k, sharp focus, on a pure white background, "
        f"centered, no model, no hands"
    )
    return base + f". Product description: {text_description}"


def build_interior_prompt(attrs: Dict, text_description: str) -> str:
    metal = attrs.get("metal", "metal")
    category = attrs.get("category", "jewelry")
    stone = attrs.get("stone", "stone")

    if category == "ring":
        context = "on a woman's hand with soft natural daylight, luxury jewelry store style"
    elif category == "earring":
        context = "on an elegant jewelry stand in a boutique"
    elif category == "necklace":
        context = "on a woman's neck in a studio with soft lighting"
    else:
        context = "inside an open jewelry box on a soft fabric"

    stone_part = ""
    if stone not in ("unknown", "none"):
        stone_part = f" with a {stone}"
    if stone == "none":
        stone_part = " without any gemstones"

    base = (
        f"A macro shot of a {metal} {category}{stone_part} placed {context}, "
        f"soft cinematic lighting, shallow depth of field, highly detailed, professional photography"
    )
    return base + f". Product description: {text_description}"