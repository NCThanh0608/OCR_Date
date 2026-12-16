"""Giả lập cảm biến quang: từ mỗi video lấy khung có tâm nắp gần tâm ảnh nhất -> 1 ảnh/nắp.

    python tools/simulate_trigger.py --videos "videos/*.mp4" --out F:/AI_ML/_ocr_scratch/trigger [--burst 2]

--burst N: lưu thêm N-1 khung kế tiếp (giả lập chụp liên tiếp khi cảm biến kích), tên <video>_b<k>.png.
"""
import argparse
import glob
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocrdate.lid import detect_lid  # noqa: E402
from ocrdate.video import iter_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos/*.mp4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--burst", type=int, default=1)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(glob.glob(a.videos)):
        frames, _ = iter_video(p)
        seq, best = [], None
        for idx, f in frames:
            seq.append(f)
            if len(seq) > 40:
                seq.pop(0)
            d = detect_lid(f, cfg["detection"])
            if d is not None:
                h, w = f.shape[:2]
                off = abs(d[0] - w / 2) / w + abs(d[1] - h / 2) / h
                if best is None or off < best[0]:
                    best = (off, idx, f.copy(), [])
            if best is not None and 0 < idx - best[1] < a.burst:
                best[3].append(f.copy())
        stem = Path(p).stem
        if best is None:
            # băng chuyền trống: cảm biến không kích -> vẫn lưu 1 khung giữa để kiểm tra trường hợp kích nhầm
            print(f"{stem}: không thấy nắp")
            continue
        cv2.imwrite(str(out / f"{stem}.png"), best[2])
        for k, f in enumerate(best[3], 1):
            cv2.imwrite(str(out / f"{stem}_b{k}.png"), f)
        print(f"{stem}: khung {best[1]} (lệch tâm {best[0]:.3f})")


if __name__ == "__main__":
    main()
