"""Ngày sản xuất theo ca (dùng để tự sinh chuỗi NSX/HSD mong đợi)."""
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo


def production_day(cfg, now=None):
    if cfg.get("reference_date"):
        return date.fromisoformat(str(cfg["reference_date"]))
    now = now or datetime.now(ZoneInfo(cfg.get("timezone", "Asia/Ho_Chi_Minh")))
    if now.hour < cfg.get("shift_start_hour", 0):
        now -= timedelta(days=1)
    return now.date()
