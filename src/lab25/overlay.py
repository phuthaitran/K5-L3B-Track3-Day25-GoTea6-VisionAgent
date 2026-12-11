"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    xmin, ymin, xmax, ymax = box
    return [round(xmin * img_w / 1000), round(ymin * img_h / 1000),
            round(xmax * img_w / 1000), round(ymax * img_h / 1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    width = max(3, min(w, h) // 150)  # nét tỉ lệ với kích thước ảnh
    font = ImageFont.load_default()
    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if box is None:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        draw.text((x1 + width, max(0, y1 - 12)), label, fill=color, font=font)
    if caption:
        x0, y0, x1, y1 = draw.textbbox((4, 4), caption, font=font)
        draw.rectangle([0, 0, x1 + 4, y1 + 4], fill=(0, 0, 0))
        draw.text((4, 4), caption, fill=(255, 255, 255), font=font)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
