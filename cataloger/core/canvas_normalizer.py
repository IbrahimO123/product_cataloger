from io import BytesIO

from PIL import Image, ImageChops

RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1, 1),
    "4:5": (4, 5),
    "16:9": (16, 9),
}


def normalize_product_canvas(
    image_bytes: bytes,
    aspect_ratio: str = "1:1",
    target_size: int = 1000,
    padding_ratio: float = 0.1,
    bg_color: tuple[int, int, int, int] = (255, 255, 255, 255),
    transparent_bg: bool = False,
) -> bytes:
    """Trim outer margins, pad, and center the product on a normalized aspect-ratio canvas."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgba = img.convert("RGBA")
        alpha = rgba.getchannel("A")
        bbox = alpha.getbbox()
        if bbox is None:
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 0) if transparent_bg else bg_color)
            diff = ImageChops.difference(rgba, bg)
            bbox = diff.getbbox()
        cropped = rgba.crop(bbox) if bbox else rgba

        rw, rh = RATIOS.get(aspect_ratio, (1, 1))
        if rw >= rh:
            canvas_w = target_size
            canvas_h = max(1, int(round(target_size * (rh / rw))))
        else:
            canvas_h = target_size
            canvas_w = max(1, int(round(target_size * (rw / rh))))

        pad = max(0.0, min(0.45, padding_ratio))
        max_w = max(1, int(canvas_w * (1.0 - 2.0 * pad)))
        max_h = max(1, int(canvas_h * (1.0 - 2.0 * pad)))

        fitted = cropped.copy()
        fitted.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

        fill = (0, 0, 0, 0) if transparent_bg else bg_color
        canvas = Image.new("RGBA", (canvas_w, canvas_h), fill)
        offset_x = (canvas_w - fitted.width) // 2
        offset_y = (canvas_h - fitted.height) // 2
        canvas.paste(fitted, (offset_x, offset_y), fitted)

        out = BytesIO()
        if transparent_bg:
            canvas.save(out, format="PNG", optimize=True)
        else:
            canvas.convert("RGB").save(out, format="PNG", optimize=True)
        return out.getvalue()
