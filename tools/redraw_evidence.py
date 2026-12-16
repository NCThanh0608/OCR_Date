"""Vẽ lại ảnh bằng chứng từ results.json mà không chạy lại OCR.

    python tools/redraw_evidence.py --results output/results.json --out output --videos-dir videos
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ocrdate.lid import LidObs, crop_lid, detect_lid  # noqa: E402
from ocrdate.ocr import rotate_bound  # noqa: E402
from ocrdate.video import read_frame  # noqa: E402
from ocrdate.viz import save_evidence  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="output/results.json")
    ap.add_argument("--out", default="output")
    ap.add_argument("--videos-dir", default="videos")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))

    for res in json.loads(Path(a.results).read_text(encoding="utf-8")):
        idx = res.get("evidence_frame")
        if idx is None:
            continue
        frame = read_frame(Path(a.videos_dir) / res["video"], idx)
        det = detect_lid(frame, cfg["detection"]) if frame is not None else None
        if det is None:
            print("bỏ qua", res["video"], idx)
            continue
        crop = crop_lid(frame, LidObs(idx, *det), cfg["ocr"]["crop_max_side"], cfg["ocr"].get("crop_radius", 1.0))
        print("->", save_evidence(rotate_bound(crop, -(res.get("evidence_angle") or 0)), res, a.out))


if __name__ == "__main__":
    main()
