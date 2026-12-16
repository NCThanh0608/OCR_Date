"""Chạy kiểm tra NSX/HSD trên video MP4.

    python run.py videos/*.mp4                          # ngày sản xuất = hôm nay
    python run.py videos/*.mp4 --ref-date 2026-09-22    # video mẫu in NSX 22/09/2026
    python run.py videos/*.mp4 --ref-date 2026-09-22 --eval   # so với nhãn trong tên file (pass* = ĐẠT)
"""
import argparse
import glob
import json
import re
import time
from pathlib import Path

import yaml

from ocrdate.ocr import OCREngine
from ocrdate.pipeline import process_video


def video_verdict(tracks):
    """Video ĐẠT khi có ít nhất 1 nắp và mọi nắp đều ĐẠT."""
    real = [t for t in tracks if t.get("track") is not None]
    return "PASS" if real and all(t["status"] == "PASS" for t in real) else "FAIL"


def print_eval(per_video, pattern):
    rx = re.compile(pattern, re.I)
    tp = tn = fp = fn = 0
    print("\n=== Đánh giá theo nhãn tên file (ĐẠT nếu khớp /%s/) ===" % pattern)
    for name, (pred, tracks) in per_video.items():
        exp = "PASS" if rx.search(name) else "FAIL"
        ok = pred == exp
        tp += ok and exp == "PASS"; tn += ok and exp == "FAIL"
        fp += (not ok) and pred == "PASS"; fn += (not ok) and pred == "FAIL"
        why = "" if ok else "  <-- SAI: " + "; ".join(r for t in tracks for r in t["reasons"][:2])
        print(f"  {'OK ' if ok else 'XX '} {name:14s} mong đợi {exp:4s} dự đoán {pred}{why}")
    n = tp + tn + fp + fn
    print(f"Đúng {tp + tn}/{n}  |  ĐẠT đúng {tp}, LỖI đúng {tn}, "
          f"để lọt lỗi (FP) {fp}, loại nhầm hàng đạt (FN) {fn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="output")
    ap.add_argument("--ref-date", help="ngày sản xuất tham chiếu YYYY-MM-DD")
    ap.add_argument("--no-nsx-today", action="store_true")
    ap.add_argument("--det-model")
    ap.add_argument("--rec-model")
    ap.add_argument("--engine", choices=["paddle", "onnxruntime"])
    ap.add_argument("--device", choices=["cpu", "gpu"], help="onnxruntime chạy CPU hay GPU (CUDA)")
    ap.add_argument("--eval", action="store_true", help="so kết quả với nhãn trong tên file")
    ap.add_argument("--pass-pattern", default=r"^pass", help="regex tên file của video ĐẠT")
    ap.add_argument("-q", "--quiet", action="store_true", help="không in từng khung OCR")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if a.ref_date:
        cfg["reference_date"] = a.ref_date
    if a.det_model:
        cfg["ocr"]["det_model"] = a.det_model
    if a.rec_model:
        cfg["ocr"]["rec_model"] = a.rec_model
    if a.engine:
        cfg["ocr"]["engine"] = a.engine
    if a.no_nsx_today:
        cfg["rules"]["check_nsx_vs_today"] = False

    o = cfg["ocr"]
    engine = OCREngine(o["lang"], o.get("det_model"), o.get("rec_model"), o.get("engine", "onnxruntime"),
                       o.get("threads"), o.get("angle_det_side", 512), o.get("det_blur", 7),
                       a.device or o.get("device", "cpu"), o.get("gpu_lib_dirs"))
    paths = sorted({p for pat in a.videos for p in glob.glob(pat)}, key=lambda s: Path(s).name)
    log = (lambda *_: None) if a.quiet else print
    allres, per_video = [], {}
    for p in paths:
        print(f"== {p}", flush=True)
        # xóa ảnh bằng chứng cũ của video này (tên có trạng thái nên _PASS mới không ghi đè _FAIL cũ)
        for old in Path(a.out).glob(f"{glob.escape(Path(p).stem)}_t*_*.jpg"):
            old.unlink()
        t0 = time.time()
        res = process_video(p, engine, cfg, out_dir=a.out, log=log)
        if not res:
            res = [{"video": Path(p).name, "track": None, "status": "FAIL", "frames_ocr": [],
                    "nsx": None, "hsd": None, "nsx_raw": None, "nsx_time": None, "hsd_raw": None,
                    "hsd_lot": None, "reasons": ["Không phát hiện nắp/sản phẩm nào trong video"]}]
        for r in res:
            print(f"  -> {r['status']}  NSX={r['nsx']} {r['nsx_time'] or ''}  HSD={r['hsd']} {r['hsd_lot'] or ''}")
            for why in r["reasons"]:
                print(f"     - {why}")
        print(f"  ({time.time() - t0:.0f}s)", flush=True)
        per_video[Path(p).name] = (video_verdict(res), res)
        allres += res
    Path(a.out).mkdir(exist_ok=True)
    (Path(a.out) / "results.json").write_text(json.dumps(allres, indent=2, ensure_ascii=False), encoding="utf-8")
    nv = sum(v[0] == "PASS" for v in per_video.values())
    print(f"\nVideo ĐẠT {nv}/{len(per_video)}. Chi tiết: {a.out}/results.json")
    if a.eval:
        print_eval(per_video, a.pass_pattern)


if __name__ == "__main__":
    main()
