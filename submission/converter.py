"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = None  # TODO: "norm1000" | "relative01" | "absolute_pixels"
INFERRED_ORDER = None  # TODO: "xyxy" | "yxyx"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE is None or INFERRED_ORDER is None:
        raise NotImplementedError("điền INFERRED_SCALE/INFERRED_ORDER theo convention_probe.json trước")
    a, b, c, d = map(float, raw_box)
    if INFERRED_ORDER == "yxyx":
        a, b, c, d = b, a, d, c
    sx, sy = {"norm1000": (1, 1), "relative01": (1000, 1000),
              "absolute_pixels": (1000 / img_w, 1000 / img_h)}[INFERRED_SCALE]
    x1, x2 = sorted((a * sx, c * sx))
    y1, y2 = sorted((b * sy, d * sy))
    return [min(1000.0, max(0.0, v)) for v in (x1, y1, x2, y2)]
