"""Đánh giá OCV thuần XLA không rò rỉ dữ liệu (leave-one-out).

Ảnh ĐẠT i được kiểm tra bằng font dạy từ các ảnh ĐẠT KHÁC; ảnh LỖI kiểm tra bằng font dạy từ mọi ảnh ĐẠT.
(Font trong models/ dạy từ chính các ảnh mẫu -> chạy ocv_run.py trên các ảnh đó sẽ lạc quan hơn thực tế.)

    python tools/eval_xla_loo.py --dir F:/AI_ML/_ocr_scratch/upright --nsx "220926 20:02" --hsd "220327 721"
    python tools/eval_xla_loo.py --dir ... --nsx "220926 20:03" --hsd "220327 721"   # mong đợi sai -> phải LỖI hết
    python tools/eval_xla_loo.py --dir F:/AI_ML/_ocr_scratch/upright --test-dir F:/AI_ML/_ocr_scratch/trigger --orient auto
        # dạy font trên ảnh đã định hướng, kiểm tra trên ảnh GỐC (hướng bất kỳ, nắp tìm bằng Hough) -> đo dò góc 360°
"""
import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocrdate.xla import XlaVerifier, find_text_rows, ink_map, teach  # noqa: E402

for s in (sys.stdout,):
    try:
        s.reconfigure(encoding="utf-8")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="thư mục ảnh đã định hướng + <tên>.lid.json (dạy font)")
    ap.add_argument("--test-dir", help="thư mục ảnh kiểm tra (mặc định = --dir)")
    ap.add_argument("--orient", choices=["auto", "upright"], default="upright")
    ap.add_argument("--nsx", default="220926 20:02", help="nội dung in THẬT trên ảnh ĐẠT (để dạy)")
    ap.add_argument("--hsd", default="220327 721")
    ap.add_argument("--expect-nsx", help="chuỗi mong đợi khi kiểm tra (mặc định = --nsx)")
    ap.add_argument("--expect-hsd")
    ap.add_argument("--pass-pattern", default=r"^pass")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    cfg.setdefault("ocv", {})["orient"] = a.orient
    roi = cfg.get("ocv", {}).get("roi", [-1.15, -0.55, 1.15, 0.5])
    truth = ["NSX:" + a.nsx, "HSD:" + a.hsd]
    exp = {"NSX": "NSX:" + (a.expect_nsx or a.nsx), "HSD": "HSD:" + (a.expect_hsd or a.hsd)}
    rx = re.compile(a.pass_pattern)
    def load(d, rows=True):
        out = {}
        for f in sorted(glob.glob(str(Path(d) / "*.png"))):
            if re.search(r"_b\d+$", Path(f).stem):
                continue
            im = cv2.imread(f)
            sc = Path(f).with_suffix(".lid.json")
            lid = json.loads(sc.read_text()) if sc.exists() else None
            rr = find_text_rows(im, lid["x"], lid["y"], lid["r"], roi) if lid and rows else []
            out[Path(f).stem] = (im, lid, [ink_map(i, h) for i, h in rr])
        return out

    data = load(a.dir)
    test = load(a.test_dir, rows=False) if a.test_dir else data
    passes = [n for n in data if rx.search(n)]

    def font_from(names):
        return teach([(ink, t) for n in names for ink, t in zip(data[n][2], truth) if len(data[n][2]) == 2])[0]

    full = font_from(passes)
    tp = tn = fp = fn = 0
    times = []
    for n, (im, lid, _) in test.items():
        v = XlaVerifier(font_from([p for p in passes if p != n]) if n in passes else full, cfg)
        t = time.perf_counter()
        st, rs, info = v.verify_frame(im, exp, lid)
        times.append(time.perf_counter() - t)
        want = "PASS" if rx.search(n) else "FAIL"
        ok = st == want
        tp += ok and want == "PASS"
        tn += ok and want == "FAIL"
        fp += (not ok) and want == "FAIL"
        fn += (not ok) and want == "PASS"
        mins = " ".join(f"{k}={d['min_score']:.2f}" for k, d in info.get("fields", {}).items())
        print(f"{'OK ' if ok else 'SAI'} {n:10s} {st} {1000 * times[-1]:4.0f} ms  góc {info.get('angle')}  min {mins}"
              + ("" if st == "PASS" else f"  | {rs[0] if rs else ''}"))
    print(f"\nĐúng {tp + tn}/{len(test)} | ĐẠT đúng {tp}, LỖI đúng {tn}, để lọt lỗi (FP) {fp}, loại nhầm (FN) {fn}"
          f" | TB {1000 * np.mean(times):.0f} ms, max {1000 * max(times):.0f} ms (CPU)")


if __name__ == "__main__":
    main()
