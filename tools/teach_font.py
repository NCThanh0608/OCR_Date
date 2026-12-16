"""Dạy font cho OCV thuần XLA: template từng ký tự lấy từ ảnh ĐẠT (nắp đã định hướng) có nội dung in đã biết.

    python tools/teach_font.py --images "F:/AI_ML/_ocr_scratch/upright/pass*.png" \
        --nsx "220926 20:02" --hsd "220327 721" --out models/xla_font.npz

Mỗi hàng chỉ được dùng khi tách cột ra ĐÚNG số ký tự của chuỗi (ảnh mờ/nhòe tự bị loại).
Ký tự chưa có trong ảnh dạy (vd 4, 5, 8 với mẫu 220926/220327/721) -> OCV báo "font chưa dạy" (LỖI an toàn):
cần dạy thêm từ ảnh in chứa các chữ số đó (vd in thử 1 nắp "NSX:345678 18:45").
Vị trí nắp: <tên>.lid.json cạnh ảnh (tools/make_upright.py) hoặc Hough.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocrdate.lid import detect_lid  # noqa: E402
from ocrdate.xla import find_text_rows, ink_map, teach  # noqa: E402


def load_rows(path, cfg, roi):
    im = cv2.imread(path)
    sc = Path(path).with_suffix(".lid.json")
    lid = json.loads(sc.read_text()) if sc.exists() else None
    if lid is None:
        d = detect_lid(im, cfg["detection"])
        if d is None:
            return []
        lid = {"x": d[0], "y": d[1], "r": d[2]}
    return [ink_map(img, hc) for img, hc in find_text_rows(im, lid["x"], lid["y"], lid["r"], roi)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--nsx", required=True, help='phần sau "NSX:" in trên các ảnh dạy, vd "220926 20:02"')
    ap.add_argument("--hsd", required=True, help='phần sau "HSD:", vd "220327 721"')
    ap.add_argument("--out", default="models/xla_font.npz")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--include-burst", action="store_true", help="dùng cả ảnh _b1, _b2…")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    roi = cfg.get("ocv", {}).get("roi", [-1.15, -0.55, 1.15, 0.5])
    texts = ["NSX:" + a.nsx.strip(), "HSD:" + a.hsd.strip()]
    paths = sorted(p for pat in a.images for p in glob.glob(pat)
                   if a.include_burst or not re.search(r"_b\d+$", Path(p).stem))
    samples = []
    for p in paths:
        rows = load_rows(p, cfg, roi)
        if len(rows) != 2:
            print(f"{Path(p).name}: bỏ (tìm được {len(rows)} hàng)")
            continue
        samples += list(zip(rows, texts))
    font, used = teach(samples)
    if not font.templates:
        sys.exit("Không dạy được ký tự nào (không hàng nào tách đúng số ký tự)")
    font.save(a.out)
    print(f"Dạy từ {used}/{len(samples)} hàng của {len(paths)} ảnh -> {a.out}")
    print("Ký tự (số mẫu): " + ", ".join(f"'{c}'({n})" for c, n in sorted(font.n_samples.items())))
    print("Khe (px chuẩn): " + ", ".join(f"{k} {lo:.0f}–{hi:.0f}" for k, (lo, hi) in font.gaps.items())
          + f"; bước ký tự {font.pitch:.1f}")
    missing = [c for c in "0123456789" if c not in font.templates]
    if missing:
        print(f"CHÚ Ý: chưa có chữ số {missing} -> nội dung chứa chúng sẽ bị LỖI 'font chưa dạy'")


if __name__ == "__main__":
    main()
