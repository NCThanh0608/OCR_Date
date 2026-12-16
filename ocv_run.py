"""OCV: kiểm tra ảnh nắp do cảm biến quang kích chụp có in ĐÚNG nội dung mong đợi.

Thuần xử lý ảnh, không mạng nơ-ron (ocrdate/xla.py) + font dạy bằng tools/teach_font.py.
Nắp quay tùy ý: dò góc chữ 360° (ocv.orient: auto). Nắp đã định hướng sẵn: --upright (nhanh hơn).

Chuỗi mong đợi — chọn 1 trong 2 cách:
  1) chỉ định thẳng (lấy từ máy in):   --expect-nsx "220926 20:02" --expect-hsd "220327 721"
  2) tự sinh theo ca sản xuất:          --lot 721 [--time 20:02 | --time now] [--ref-date 2026-09-22]
     NSX = ngày sản xuất (rules.production_day), HSD = NSX + ocv.shelf_life_months tháng,
     giờ = --time ± ocv.time_window_min phút.

Ảnh vào: mỗi lần kích 1 ảnh `<tên>.png`; chụp loạt thì thêm `<tên>_b1.png`, `<tên>_b2.png`...
Giả lập từ video: tools/simulate_trigger.py (chụp khi nắp giữa khung) -> tools/make_upright.py (xoay về 1 hướng)

    python ocv_run.py "F:/AI_ML/_ocr_scratch/upright/*.png" --lot 721 --time 20:02 --ref-date 2026-09-22 --eval
"""
import argparse
import glob
import json
import re
import sys
import time
import warnings
from collections import OrderedDict
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from ocrdate.expect import add_months, expected_strings, time_window, verify_burst  # noqa: E402
from ocrdate.rules import production_day  # noqa: E402
from ocrdate.viz import render_evidence  # noqa: E402
from ocrdate.xla import Font, XlaVerifier  # noqa: E402

for s in (sys.stdout, sys.stderr):
    try:
        s.reconfigure(encoding="utf-8")
    except Exception:
        pass


def build_expected(a, cfg):
    if a.expect_nsx and a.expect_hsd:
        return {"NSX": "NSX:" + a.expect_nsx.strip(), "HSD": "HSD:" + a.expect_hsd.strip()}
    oc = cfg.get("ocv", {})
    lot = a.lot or oc.get("lot")
    if not lot:
        sys.exit("Thiếu mã lô: dùng --lot (hoặc --expect-nsx/--expect-hsd)")
    nsx = production_day(cfg)
    hsd = add_months(nsx, oc.get("shelf_life_months", 6))
    tz = ZoneInfo(cfg.get("timezone", "Asia/Ho_Chi_Minh"))
    t = a.time or "now"
    center = datetime.now(tz) if t == "now" else datetime.combine(date.today(), datetime.strptime(t, "%H:%M").time())
    return expected_strings(nsx, time_window(center, oc.get("time_window_min", 2)), hsd, lot, cfg["date_format"])


def group_bursts(paths):
    g = OrderedDict()
    for p in sorted(paths, key=lambda s: Path(s).name):
        stem = re.sub(r"_b\d+$", "", Path(p).stem)
        g.setdefault(stem, []).append(p)
    for k in g:   # ảnh chính trước, rồi _b1, _b2...
        g[k].sort(key=lambda s: (re.search(r"_b(\d+)$", Path(s).stem) is not None, s))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="output_ocv")
    ap.add_argument("--expect-nsx", help='phần sau "NSX:", vd "220926 20:02"')
    ap.add_argument("--expect-hsd", help='phần sau "HSD:", vd "220327 721"')
    ap.add_argument("--lot", help="mã lô (tự sinh chuỗi mong đợi)")
    ap.add_argument("--time", help="giờ in HH:MM hoặc 'now' (tự sinh)")
    ap.add_argument("--ref-date", help="ngày sản xuất YYYY-MM-DD (mặc định hôm nay)")
    ap.add_argument("--burst", type=int, default=0, help="số ảnh tối đa/lần kích (0 = dùng hết)")
    ap.add_argument("--upright", action="store_true", help="nắp đã định hướng sẵn (chữ ngang, đúng chiều): bỏ dò góc")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--pass-pattern", default=r"^pass")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.ref_date:
        cfg["reference_date"] = a.ref_date
    if a.upright:
        cfg.setdefault("ocv", {})["orient"] = "upright"
    fp = Path(cfg.get("ocv", {}).get("font", "models/xla_font.npz"))
    if not fp.exists():
        sys.exit(f"Thiếu font {fp}: chạy tools/teach_font.py trên ảnh ĐẠT trước")
    font = Font.load(fp)
    ver = XlaVerifier(font, cfg)
    expected = build_expected(a, cfg)
    print(f"Font {fp} ({''.join(sorted(font.templates))}). Mong đợi: NSX {expected['NSX'] if isinstance(expected['NSX'], str) else expected['NSX'][0] + ' … ' + expected['NSX'][-1][-5:]}"
          f" | {expected['HSD']}")

    paths = [p for pat in a.images for p in glob.glob(pat)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results, times = [], []
    for stem, fs in group_bursts(paths).items():
        fs = fs[:a.burst] if a.burst else fs
        frames = [cv2.imread(f) for f in fs]
        # vị trí nắp biết trước (giả lập cảm biến, tools/make_upright.py ghi <tên>.lid.json)
        lids = [json.loads(Path(f).with_suffix(".lid.json").read_text()) if Path(f).with_suffix(".lid.json").exists()
                else None for f in fs]
        t = time.perf_counter()
        st, reasons, info = verify_burst(ver, frames, expected, lids)
        dt = time.perf_counter() - t
        times.append(dt)
        fl = info.get("fields", {})
        res = {"image": stem, "status": st, "reasons": reasons, "time_ms": round(1000 * dt),
               "burst_used": info.get("burst_index", 0) + 1, "burst_total": len(frames), "angle": info.get("angle"),
               "fields": fl}
        results.append(res)
        print(f"{stem:12s} {'ĐẠT' if st == 'PASS' else 'LỖI'}  {1000 * dt:5.0f} ms  ảnh {res['burst_used']}/{len(frames)}"
              + (f"  góc {res['angle']:.1f}°" if res["angle"] is not None else "")
              + ("" if a.quiet else "  " + " | ".join(f"{k}: NCC_min={d['min_score']:.2f}" for k, d in fl.items()))
              + ("" if st == "PASS" else f"\n    - " + "\n    - ".join(reasons[:4])))
        if info.get("rows"):
            img = np.vstack([cv2.resize(r, (800, max(1, int(800 * r.shape[0] / r.shape[1])))) for r in info["rows"]])
        else:
            img = frames[info.get("burst_index", 0)]
        ev = {"status": st, "reasons": reasons,
              **{k.lower(): f"{fl[k]['expected']} (NCC_min {fl[k]['min_score']:.2f})" for k in ("NSX", "HSD") if k in fl}}
        for old in out.glob(f"{glob.escape(stem)}_*.jpg"):
            old.unlink()
        ok, buf = cv2.imencode(".jpg", render_evidence(img, ev), [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / f"{stem}_{st}.jpg").write_bytes(buf.tobytes())

    (out / "ocv_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    if times:
        ts = sorted(times)
        print(f"\n{len(times)} lần kích, thời gian TB {1000 * sum(ts) / len(ts):.0f} ms, "
              f"trung vị {1000 * ts[len(ts) // 2]:.0f} ms, max {1000 * ts[-1]:.0f} ms. Kết quả: {out / 'ocv_results.json'}")
    if a.eval:
        rx = re.compile(a.pass_pattern)
        tp = tn = fp = fn = 0
        for r in results:
            exp_pass = bool(rx.search(r["image"]))
            got = r["status"] == "PASS"
            tp += exp_pass and got
            tn += (not exp_pass) and (not got)
            fp += (not exp_pass) and got
            fn += exp_pass and (not got)
            if exp_pass != got:
                print(f"  SAI {r['image']}: mong đợi {'PASS' if exp_pass else 'FAIL'}, ra {r['status']}")
        print(f"Đúng {tp + tn}/{len(results)} | ĐẠT đúng {tp}, LỖI đúng {tn}, để lọt lỗi (FP) {fp}, loại nhầm (FN) {fn}")


if __name__ == "__main__":
    main()
