"""Vẽ ảnh bằng chứng có chữ tiếng Việt (cv2.putText chỉ hỗ trợ ASCII -> dùng Pillow)."""
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def _font(size):
    for p in [os.environ.get("OCRDATE_FONT")] + _FONT_CANDIDATES:
        if p and Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def _wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=font) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def render_evidence(crop_bgr, res):
    """Trả về ảnh BGR: viền xanh/đỏ + khối chữ trạng thái, ngày, lý do."""
    img = crop_bgr.copy()
    h, w = img.shape[:2]
    ok = res["status"] == "PASS"
    col = (0, 160, 0) if ok else (220, 0, 0)  # RGB
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), col[::-1], max(6, w // 120))

    photo = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    measure = ImageDraw.Draw(photo)
    big, small = _font(max(18, w // 22)), _font(max(14, w // 40))
    pad = max(8, w // 80)
    rows = [(("ĐẠT" if ok else "LỖI") + "  (" + res["status"] + ")", big)]
    rows.append((f"NSX: {res.get('nsx') or '—'}   HSD: {res.get('hsd') or '—'}", small))
    for r in res.get("reasons", [])[:6]:
        for ln in _wrap(measure, "• " + r, small, w - 2 * pad):
            rows.append((ln, small))

    # Dải chữ riêng phía trên ảnh -> không che vùng in trên nắp
    lh = [f.getbbox("Ấy")[3] + pad // 2 for _, f in rows]
    head = sum(lh) + 2 * pad
    canvas = Image.new("RGB", (w, head + h), (255, 255, 255))
    canvas.paste(photo, (0, head))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, head - 4, w, head], fill=col)
    y = pad
    for (t, f), dh in zip(rows, lh):
        draw.text((pad, y), t, font=f, fill=col)
        y += dh
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def save_evidence(crop_bgr, res, out_dir):
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{Path(res['video']).stem}_t{res['track']}_{res['status']}.jpg"
    ok, buf = cv2.imencode(".jpg", render_evidence(crop_bgr, res), [cv2.IMWRITE_JPEG_QUALITY, 92])
    p.write_bytes(buf.tobytes())  # imencode + write_bytes: an toàn với đường dẫn có dấu trên Windows
    return p
