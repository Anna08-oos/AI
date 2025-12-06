# main.py
import gradio as gr
from PIL import Image

from pipeline.utils import detect_white_background
from pipeline.segmentation import segment_product
from pipeline.attributes import extract_attributes
from pipeline.generation import generate_catalog_image, generate_interior_images
from pipeline.quality import filter_by_color_similarity


def process(image: Image.Image, text_description: str, mode: str):
    """
    Основной конвейер:
    1) Сегментация
    2) Атрибуты
    3) Генерация каталожного и/или интерьерного изображения
    4) Контроль качества интерьерных
    """
    if image is None:
        return [], []

    # Можно логировать тип фона, если нужно
    _ = detect_white_background(image)

    # 1. Сегментация
    obj_rgba, mask, bbox = segment_product(image)

    # 2. Атрибуты
    attrs = extract_attributes(obj_rgba, text_description, mask)

    catalog_images = []
    interior_images = []

    # 3. Генерация каталожного фото
    if mode in ("catalog", "both"):
        catalog_img = generate_catalog_image(obj_rgba)
        catalog_images.append(catalog_img)

    # 4. Генерация интерьерных фото
    if mode in ("interior", "both"):
        interior_candidates = generate_interior_images(
            obj_rgba, attrs, text_description, num_images=4
        )
        # 5. Контроль качества по цвету
        filtered = filter_by_color_similarity(
            obj_rgba, interior_candidates, max_distance=90.0
        )
        if filtered:
            interior_images = [img for img, dist in filtered[:3]]
        else:
            interior_images = interior_candidates[:3]

    return catalog_images, interior_images


def main() -> None:
    with gr.Blocks() as demo:
        gr.Markdown("# AI-конвейер для генерации изображений ювелирных украшений")

        with gr.Row():
            with gr.Column():
                input_image = gr.Image(type="pil", label="Исходное изображение")
                text_desc = gr.Textbox(lines=3, label="Описание товара")
                mode = gr.Radio(
                    choices=["catalog", "interior", "both"],
                    value="both",
                    label="Тип генерации"
                )
                btn = gr.Button("Запустить конвейер")

            with gr.Column():
                gr.Markdown("### Обтравленные изображения (каталог)")
                gallery_catalog = gr.Gallery(label="Catalog images").style(
                    grid=3, height="auto"
                )
                gr.Markdown("### Интерьерные изображения (контекст)")
                gallery_interior = gr.Gallery(label="Interior images").style(
                    grid=3, height="auto"
                )

        btn.click(
            fn=process,
            inputs=[input_image, text_desc, mode],
            outputs=[gallery_catalog, gallery_interior]
        )

    demo.launch()


if __name__ == "__main__":
    main()