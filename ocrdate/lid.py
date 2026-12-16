"""Phát hiện nắp tròn và gom các khung liên tiếp thành từng sản phẩm."""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class LidObs:
    frame_idx: int
    x: float
    y: float
    r: float


@dataclass
class Track:
    id: int
    obs: list = field(default_factory=list)

    @property
    def last(self):
        return self.obs[-1]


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


class LidTracker:
    """Nắp trôi theo một hướng; khung mới thuộc track cũ nếu gần về thời gian và vị trí."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = []
        self._next = 0

    def update(self, idx, det):
        if det is None:
            return None
        x, y, r = det
        ob = LidObs(idx, x, y, r)
        for t in reversed(self.tracks):
            if idx - t.last.frame_idx <= self.cfg["max_gap_frames"] and abs(x - t.last.x) < 2.0 * r:
                t.obs.append(ob)
                return t
        t = Track(self._next, [ob])
        self._next += 1
        self.tracks.append(t)
        return t


def is_well_framed(ob, frame_shape, cfg):
    h, w = frame_shape[:2]
    m = cfg["center_margin_ratio"] * ob.r
    return m <= ob.x <= w - m and m <= ob.y <= h - m


def crop_lid(frame, ob, max_side, radius=1.0):
    """Cắt vùng nắp (phần nằm trong khung), tô ngoài đường tròn bằng màu nền để giảm nhiễu.

    Thu nhỏ TRƯỚC rồi mới tô mặt nạ (trước đây tô trên ảnh 2592 px rồi mới thu nhỏ: ~50 ms -> ~10 ms)."""
    h, w = frame.shape[:2]
    r = int(ob.r * radius)
    x0, y0 = max(0, int(ob.x - r)), max(0, int(ob.y - r))
    x1, y1 = min(w, int(ob.x + r)), min(h, int(ob.y + r))
    crop = frame[y0:y1, x0:x1]
    sc = min(1.0, max_side / max(crop.shape[:2]))
    if sc < 1:
        crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    else:
        crop = crop.copy()
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.circle(mask, (int((ob.x - x0) * sc), int((ob.y - y0) * sc)), int(r * sc), 255, -1)
    crop[mask == 0] = (200, 200, 200)
    return crop
