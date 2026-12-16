"""Quy trình: video -> nắp -> góc chữ -> OCR các khung tốt nhất -> bỏ phiếu -> quy tắc -> kết quả."""
from collections import Counter
from pathlib import Path

from .lid import LidTracker, crop_lid, detect_lid, is_well_framed
from .ocr import rotate_bound
from .parse import Field, parse_lines
from .rules import evaluate
from .video import iter_video
from .viz import save_evidence

LABELS = ("NSX", "HSD")


def _score(fields):
    return sum(1 + 2 * bool(f.digits) + bool(f.extra) + f.conf for f in fields.values())


def _complete(fields):
    return all(k in fields and fields[k].digits and fields[k].extra for k in LABELS)


def ocr_frame(engine, crop, cands, exhaustive=False):
    """Nắn theo từng góc trong `cands` rồi OCR, giữ góc cho điểm cao nhất.

    exhaustive=False: dừng ngay khi đọc đủ cả 2 trường. -> (angle, fields, lines, img)."""
    best = None
    for a in cands:
        img = rotate_bound(crop, -a)
        lines = engine.read(img)
        fields = parse_lines(lines)
        sc = _score(fields)
        if best is None or sc > best[0]:
            best = (sc, a, fields, lines, img)
        if not exhaustive and _complete(fields):
            break
    return best[1:]


def _vote(reads, label, cfg):
    """-> (digits|None, extra|None, info). Ngày và phần sau (giờ/mã lô) bỏ phiếu riêng."""
    need = cfg["rules"]["min_frames_agree"]
    seen = [r[label] for r in reads if label in r]
    good = [f for f in seen if f.digits and f.conf >= cfg["rules"]["min_char_conf"]]
    cnt = Counter(f.digits for f in good)
    info = {"frames_with_label": len(seen), "frames_with_digits": len(good), "votes": dict(cnt)}
    if not cnt:
        return None, None, info
    val, n = cnt.most_common(1)[0]
    info["agree"] = n
    if n < need:
        return None, None, info
    ex = Counter(f.extra for f in good if f.digits == val and f.extra)
    info["extra_votes"] = dict(ex)
    extra = ex.most_common(1)[0][0] if ex and ex.most_common(1)[0][1] >= need else None
    return val, extra, info


def _decided(reads, cfg):
    fl = [r["fields"] for r in reads]
    for k in LABELS:
        d, e, _ = _vote(fl, k, cfg)
        if not d or not e:
            return False
    return True


def analyze_track(tid, cands, engine, cfg, video, log):
    """cands: list[(frame_idx, crop, offcenter)].

    Góc chữ ước lượng trên khung gần tâm nhất; nếu khung đó không thấy dòng chữ (mờ/che/không in) thì
    ước lượng lại ở khung kế tiếp, tối đa `max_angle_tries` khung. Không khung nào thấy dòng chữ -> dừng,
    kết luận LỖI (trước đây thử mù 8 góc x 6 khung, mất 35–54 s cho nắp không có chữ)."""
    K = cfg["ocr"].get("max_frames_per_lid", 6)
    tries_left = cfg["ocr"].get("max_angle_tries", 3)
    order = sorted(cands, key=lambda c: c[2])[:K]
    # Góc ước lượng chỉ đúng modulo 180° và bộ phân loại hướng dòng của PaddleOCR lật sai nhiều với
    # font chấm -> khung đầu tiên đọc được thử cả a và a+180, khóa chiều tốt hơn cho các khung sau.
    locked, angle, reads, no_text = None, None, [], 0
    for idx, crop, _ in order:
        if locked is None:
            if tries_left <= 0:
                break
            tries_left -= 1
            angle = engine.estimate_angle(crop)
            log(f"  [nắp {tid}] f{idx:04d} góc chữ ước lượng: {'không thấy dòng chữ' if angle is None else f'{angle:.1f}°'}")
            if angle is None:
                no_text += 1
                reads.append({"frame": idx, "angle": 0, "fields": {}, "img": crop, "lines": []})
                continue
            a, fields, lines, img = ocr_frame(engine, crop, [angle, angle + 180], True)
            if fields:
                locked = angle = a
        else:
            a, fields, lines, img = ocr_frame(engine, crop, [locked], False)
        reads.append({"frame": idx, "angle": a, "fields": fields, "img": img,
                      "lines": [(t, round(c, 3)) for t, c, _, _ in lines]})
        log(f"  f{idx:04d} rot={a:7.1f} " + " | ".join(f"{t}({c:.2f})" for t, c, _, _ in lines))
        if _decided(reads, cfg):
            break
    angle = locked

    fl = [r["fields"] for r in reads]
    nsx_d, nsx_t, nsx_i = _vote(fl, "NSX", cfg)
    hsd_d, hsd_l, hsd_i = _vote(fl, "HSD", cfg)
    fmt = cfg["date_format"]
    nsx = Field("NSX", "", nsx_d, None, 1).to_date(fmt) if nsx_d else None
    hsd = Field("HSD", "", hsd_d, None, 1).to_date(fmt) if hsd_d else None
    r = cfg["rules"]
    q = {"reasons": []}
    if no_text and all(not x["lines"] for x in reads):
        q["reasons"].append(f"Không phát hiện dòng chữ in nào trên nắp ({no_text} khung)")
    if nsx_i["frames_with_label"] == 0:
        q["reasons"].append("Không thấy nhãn NSX (thiếu, bị che hoặc mờ)")
    if hsd_i["frames_with_label"] == 0:
        q["reasons"].append("Không thấy nhãn HSD (thiếu, bị che hoặc mờ)")
    if nsx_d and r.get("require_time", True) and not nsx_t:
        q["reasons"].append("NSX: thiếu hoặc không đọc được giờ sản xuất (HH:MM)")
    if hsd_d and r.get("require_lot", True) and not hsd_l:
        q["reasons"].append("HSD: thiếu hoặc không đọc được mã lô")
    status, reasons, today = evaluate(nsx, hsd, cfg, q)
    res = {"video": Path(video).name, "track": tid, "angle": None if angle is None else round(angle, 1),
           "frames_seen": len(cands), "frames_ocr": [x["frame"] for x in reads],
           "nsx_raw": nsx_d, "nsx_time": nsx_t, "hsd_raw": hsd_d, "hsd_lot": hsd_l,
           "nsx": nsx.isoformat() if nsx else None, "hsd": hsd.isoformat() if hsd else None,
           "production_day": today.isoformat(), "status": status, "reasons": reasons,
           "vote_nsx": nsx_i, "vote_hsd": hsd_i,
           "per_frame": [{"frame": x["frame"], "angle": x["angle"], "lines": x["lines"]} for x in reads]}
    return res, reads


def process_video(path, engine, cfg, out_dir=None, log=print):
    frames, _ = iter_video(path)
    dcfg = cfg["detection"]
    tracker = LidTracker(dcfg)
    pending, last_seen, results = {}, {}, []

    def flush(tid):
        res, reads = analyze_track(tid, pending.pop(tid), engine, cfg, path, log)
        if out_dir and reads:
            mid = reads[len(reads) // 2]
            res["evidence_frame"], res["evidence_angle"] = mid["frame"], mid["angle"]
            save_evidence(mid["img"], res, out_dir)
        results.append(res)

    for idx, frame in frames:
        tr = tracker.update(idx, detect_lid(frame, dcfg))
        if tr is not None:
            last_seen[tr.id] = idx
            ob = tr.last
            if is_well_framed(ob, frame.shape, dcfg):
                h, w = frame.shape[:2]
                off = abs(ob.x - w / 2) / w + abs(ob.y - h / 2) / h
                pending.setdefault(tr.id, []).append(
                    (idx, crop_lid(frame, ob, cfg["ocr"]["crop_max_side"], cfg["ocr"].get("crop_radius", 1.0)), off))
        for tid in [t for t in pending if idx - last_seen[t] > dcfg["max_gap_frames"]]:
            flush(tid)
    for tid in list(pending):
        flush(tid)
    return results
