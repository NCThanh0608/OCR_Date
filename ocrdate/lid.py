"""Phát hiện nắp tròn (Hough + lọc viền tối)."""
import cv2
import numpy as np


def detect_lid(frame, cfg):
    h, w = frame.shape[:2]
    ww = cfg["work_width"]
    s = ww / w
    g = cv2.cvtColor(cv2.resize(frame, (ww, int(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.medianBlur(g, 5)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.5, ww // 3, param1=120, param2=60,
                         minRadius=int(cfg["min_radius_ratio"] * ww),
                         maxRadius=int(cfg["max_radius_ratio"] * ww))
    if c is None:
        return None
    # Nắp có viền đen; vệt lóa trên băng chuyền thì sáng -> chọn ứng viên có viền tối nhất
    best = None
    for x, y, r in c[0][:8]:
        p = rim_darkness(g, x, y, r)
        if best is None or p < best[0]:
            best = (p, x, y, r)
    p, x, y, r = best
    if p > cfg.get("max_rim_p10", 65):
        return None
    return x / s, y / s, r / s


def rim_darkness(gray, x, y, r):
    """Phân vị 10% độ sáng trong vành [0.93r, 1.04r]."""
    m = np.zeros_like(gray)
    cv2.circle(m, (int(x), int(y)), int(r * 1.04), 255, -1)
    cv2.circle(m, (int(x), int(y)), int(r * 0.93), 0, -1)
    v = gray[m > 0]
    return float(np.percentile(v, 10)) if v.size else 255.0
