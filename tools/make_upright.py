"""Xoay ảnh kích về cùng 1 hướng (chữ ngang, đúng chiều đọc) quanh tâm nắp -> giả lập nắp được định hướng sẵn.

Chỉ dùng để GIẢ LẬP dây chuyền có cơ cấu định hướng nắp. Góc chữ của từng ảnh mẫu là nhãn cố định trong
data/upright_angles.json ({tên ảnh: góc độ, null = không có chữ}) — chương trình kiểm tra không tự dò góc.
    python tools/make_upright.py --src <thư mục ảnh kích> --dst <thư mục ra> [--angles data/upright_angles.json]
Ảnh không có góc (không thấy chữ) được chép nguyên. Ghi kèm <tên>.lid.json = vị trí nắp (x, y, r).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocrdate.lid import detect_lid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--angles", default="data/upright_angles.json")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    ang = json.load(open(a.angles, encoding="utf-8"))
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(a.src).glob("*.png")):
        stem = p.stem.split("_b")[0]
        img = cv2.imread(str(p))
        g = ang.get(stem)
        d = detect_lid(img, cfg["detection"])
        if d is not None:
            # vị trí nắp đi kèm ảnh (giả lập cảm biến: nắp luôn ở vị trí biết trước -> OCV không cần Hough)
            (dst / f"{p.stem}.lid.json").write_text(json.dumps({"x": float(d[0]), "y": float(d[1]), "r": float(d[2])}))
        if g is not None and d is not None:
            # xoay cả khung quanh tâm nắp (xoay riêng đĩa nắp không được: tâm/bán kính Hough lệch vài %)
            M = cv2.getRotationMatrix2D((float(d[0]), float(d[1])), -g, 1.0)
            img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
        cv2.imwrite(str(dst / p.name), img)
        print(f"{p.name}: {'giữ nguyên' if g is None else f'xoay {-g:.1f}°'}")


if __name__ == "__main__":
    main()
