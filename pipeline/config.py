# pipeline/config.py
import torch
from diffusers import StableDiffusionInpaintPipeline

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def create_inpaint_pipe():
    """
    Загружает модель инпейнтинга Stable Diffusion.
    Первый запуск скачает веса (~4 ГБ).
    """
    model_id = "stabilityai/stable-diffusion-2-inpainting"
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    )
    pipe = pipe.to(DEVICE)
    pipe.enable_attention_slicing()
    return pipe


# Глобальный объект пайплайна, переиспользуем во всём приложении
inpaint_pipe = create_inpaint_pipe()