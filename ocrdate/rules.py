"""Bộ quy tắc ĐẠT/LỖI cho NSX/HSD."""
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo


def production_day(cfg, now=None):
    if cfg.get("reference_date"):
        return date.fromisoformat(str(cfg["reference_date"]))
    now = now or datetime.now(ZoneInfo(cfg.get("timezone", "Asia/Ho_Chi_Minh")))
    if now.hour < cfg.get("shift_start_hour", 0):
        now -= timedelta(days=1)
    return now.date()


def evaluate(nsx, hsd, cfg, quality):
    """nsx/hsd: date | None. quality: dict(nsx_ok, hsd_ok, reasons...) từ bước OCR.

    Trả về (status 'PASS'|'FAIL', list lý do)."""
    r = cfg["rules"]
    reasons = list(quality.get("reasons", []))
    today = production_day(cfg)

    if nsx is None:
        reasons.append("NSX: không đọc được / thiếu / mờ hoặc ngày không hợp lệ")
    if hsd is None:
        reasons.append("HSD: không đọc được / thiếu / mờ hoặc ngày không hợp lệ")

    if nsx and hsd:
        if hsd <= nsx:
            reasons.append(f"HSD ({hsd}) không lớn hơn NSX ({nsx})")
        sl = r.get("shelf_life_days")
        if sl:
            diff = (hsd - nsx).days
            if abs(diff - sl) > r.get("shelf_life_tolerance_days", 0):
                reasons.append(f"HSD - NSX = {diff} ngày, kỳ vọng {sl}±{r.get('shelf_life_tolerance_days', 0)}")
    if nsx and r.get("check_nsx_vs_today", True):
        lo = today - timedelta(days=r["nsx_tolerance_before_days"])
        hi = today + timedelta(days=r["nsx_tolerance_after_days"])
        if not (lo <= nsx <= hi):
            reasons.append(f"NSX ({nsx}) ngoài khoảng [{lo}, {hi}] so với ngày sản xuất {today}")
    if hsd and today > hsd + timedelta(days=r["hsd_grace_days"]):
        reasons.append(f"Đã quá hạn: hôm nay {today} > HSD {hsd} + {r['hsd_grace_days']} ngày")

    return ("PASS" if not reasons else "FAIL"), reasons, today
