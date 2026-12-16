"""Trích khung hình từ video MP4 để khảo sát dữ liệu.

    python tools/extract_frames.py --videos videos/*.mp4 --out frames --step 1
    python tools/extract_frames.py --videos videos/pass1.mp4 --out frames --step 3 --scale 0.5
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocrdate.video import iter_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=["videos/*.mp4"])
    ap.add_argument("--out", default="frames")
    ap.add_argument("--step", type=int, default=1, help="lấy 1 khung mỗi N khung")
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()

    paths = sorted({p for pat in a.videos for p in glob.glob(pat)})
    report = {}
    for p in paths:
        frames, fps = iter_video(p)
        sub = Path(a.out) / Path(p).stem
        sub.mkdir(parents=True, exist_ok=True)
        n = saved = 0
        h = w = 0
        for i, img in frames:
            n += 1
            h, w = img.shape[:2]
            if i % a.step:
                continue
            if a.scale != 1.0:
                img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(sub / f"f{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
        info = {"fps": fps, "width": w, "height": h, "frames": n, "saved": saved,
                "duration_s": round(n / fps, 1) if fps else None}
        report[p] = info
        print(p, json.dumps(info))
    Path(a.out).mkdir(exist_ok=True)
    (Path(a.out) / "video_info.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
