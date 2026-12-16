"""Chuỗi mong đợi cho OCV + gộp ảnh chụp loạt."""
import calendar
from datetime import date, timedelta


def add_months(d, n):
    """Cộng n tháng lịch; ngày vượt cuối tháng -> ngày cuối tháng (31/08 + 6 tháng = 28/02)."""
    y, m = divmod(d.month - 1 + n, 12)
    y, m = d.year + y, m + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def expected_strings(nsx_date, nsx_times, hsd_date, lot, fmt="DMY"):
    """-> {'NSX': [chuỗi...], 'HSD': chuỗi} theo mẫu `NSX:DDMMYY HH:MM` / `HSD:DDMMYY LLL`.

    nsx_times: 1 chuỗi 'HH:MM' hoặc list ứng viên (cửa sổ quanh giờ chụp)."""
    f = (lambda d: d.strftime("%d%m%y")) if fmt == "DMY" else (lambda d: d.strftime("%y%m%d"))
    times = [nsx_times] if isinstance(nsx_times, str) else list(nsx_times)
    return {"NSX": [f"NSX:{f(nsx_date)} {t}" for t in times], "HSD": f"HSD:{f(hsd_date)} {lot}"}


def time_window(center, minutes):
    """datetime -> list 'HH:MM' trong [center - minutes, center + minutes] (máy in in giờ lúc in, camera chụp
    sau vài giây–vài phút tùy khoảng cách máy in -> camera)."""
    return [(center + timedelta(minutes=k)).strftime("%H:%M") for k in range(-minutes, minutes + 1)]


def verify_burst(verifier, frames, expected, lids=None):
    """Chụp loạt khi cảm biến kích: ĐẠT nếu có 1 ảnh qua mọi kiểm tra (lỗi in là cố định trên nắp, còn
    lóa/nhòe chuyển động thì thay đổi giữa các ảnh). LỖI -> trả lý do của ảnh có điểm tốt nhất."""
    best = None
    for i, f in enumerate(frames):
        st, rs, info = verifier.verify_frame(f, expected, lids[i] if lids else None)
        info["burst_index"] = i
        if st == "PASS":
            return st, rs, info
        key = sum(d.get("min_score", 0.0) for d in info.get("fields", {}).values())
        if best is None or key > best[0]:
            best = (key, st, rs, info)
    return best[1:]
