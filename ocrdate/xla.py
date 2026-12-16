"""OCV thuần xử lý ảnh (XLA) — không dùng mạng nơ-ron.

Dành cho ảnh do cảm biến quang kích chụp, biết (hoặc tìm bằng Hough) vị trí nắp; nắp quay tùy ý (dò góc 360°) hoặc đã định hướng.

1. `find_text_rows`: ROI quanh tâm nắp -> blackhat (giữ chấm mực tối nhỏ) -> profile theo hàng -> 2 dải chữ.
2. `ink_map`: chuẩn hóa mỗi hàng về chiều cao chữ H_N = 32 px, bản đồ mực = blackhat / phân vị 99,5.
3. Dạy font (`teach`): trên ảnh ĐẠT, tách ký tự theo profile cột (chấm cùng ký tự được nối bằng phép đóng),
   số đoạn phải bằng số ký tự của chuỗi đã biết -> trung bình các mẫu thành template từng ký tự + thống kê khe.
4. Kiểm tra (`match_row`): KHÔNG tách ký tự. Quy hoạch động đặt lần lượt template của chuỗi MONG ĐỢI dọc hàng
   (điểm = NCC `cv2.matchTemplate` TM_CCOEFF_NORMED, ràng buộc khe giữa ký tự / khoảng trắng đã học) ->
   điểm từng ký tự. LỖI khi: điểm < ngưỡng (che/mờ/thiếu), một ký tự khác khớp tốt hơn ký tự mong đợi tại
   chỗ đó (in sai số), hoặc còn mực thừa ngoài các ký tự đã khớp (thừa ký tự/vết mực).
NCC chuẩn hóa độ sáng/tương phản -> mực nhạt đều vẫn khớp; vết che làm mất chấm -> điểm tụt.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

H_N = 32          # chiều cao chữ sau chuẩn hóa (px)
MARGIN = 8        # lề trên/dưới của ảnh hàng chuẩn hóa (hàng cao H_N + 2*MARGIN)
T_PAD_Y = 3       # template lấy thêm 3 px trên/dưới vùng chữ -> trượt dọc được ±(MARGIN - T_PAD_Y)
T_PAD_X = 2
W_REF = 26        # độ rộng ký tự chuẩn (px) sau chuẩn hóa ngang. Máy in phun: chữ co giãn ngang theo tốc độ băng tải


def stretch(ink, f):
    """Co giãn ngang bản đồ mực theo hệ số f."""
    return cv2.resize(ink, (max(8, int(round(ink.shape[1] * f))), ink.shape[0]), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- hàng chữ
def find_text_rows(frame, cx, cy, r, roi=(-1.15, -0.55, 1.15, 0.5)):
    """-> list[(ảnh hàng BGR độ phân giải gốc, chiều cao chữ px gốc)] trên xuống dưới; [] nếu không thấy mực.

    Ảnh hàng có lề 0,25 x chiều cao chữ trên/dưới và nới ngang 2,5 x chiều cao chữ (chữ in tràn sát mép nắp)."""
    H, W = frame.shape[:2]
    x0, y0 = int(max(0, cx + roi[0] * r)), int(max(0, cy + roi[1] * r))
    x1, y1 = int(min(W, cx + roi[2] * r)), int(min(H, cy + roi[3] * r))
    reg = frame[y0:y1, x0:x1]
    if reg.size == 0:
        return []
    s = 640 / reg.shape[1]
    g = cv2.cvtColor(cv2.resize(reg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    rs = r * s
    k = max(5, int(0.07 * rs)) | 1                            # ~1/2 chiều cao chữ: giữ chấm mực, bỏ nền
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    disk = np.zeros_like(g)                                    # bỏ viền nắp tối
    cv2.circle(disk, (int((cx - x0) * s), int((cy - y0) * s)), int(0.93 * rs), 255, -1)
    bh[disk == 0] = 0
    thr = max(12.0, 0.35 * float(np.percentile(bh[disk > 0], 99.5)))
    ink = (bh > thr).astype(np.float32)
    prof = cv2.blur(ink.sum(1, keepdims=True), (1, 5)).ravel()
    if prof.max() < 3:
        return []
    on = prof > 0.25 * prof.max()
    segs, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append([start, i])
            start = None
    merged = []                                                # nối khe nhỏ (chấm rời của font chấm)
    for a, b in segs:
        if merged and a - merged[-1][1] <= 2:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    merged = [m for m in merged if m[1] - m[0] >= 0.04 * rs]
    if not merged:
        return []
    ink_of = lambda m: prof[m[0]:m[1]].sum()
    if len(merged) >= 2:
        i = max(range(len(merged) - 1), key=lambda i: ink_of(merged[i]) + ink_of(merged[i + 1]))
        bands = [merged[i], merged[i + 1]]
    else:
        a, b = merged[0]                                       # 2 hàng dính nhau: tách tại đáy profile
        lo, hi = a + int(0.3 * (b - a)), a + int(0.7 * (b - a))
        if hi - lo < 2:
            return []
        m = lo + int(np.argmin(prof[lo:hi]))
        bands = [[a, m], [m, b]]
    rows = []
    for a, b in bands:
        h = b - a
        xs = np.where(ink[a:b].sum(0) > 0)[0]
        if not len(xs):
            return []
        ca, cb = max(0, xs[0] - int(2.5 * h)), min(ink.shape[1], xs[-1] + int(2.5 * h))
        ya, yb = max(0, a - int(0.25 * h)), min(ink.shape[0], b + int(0.25 * h))
        rows.append((reg[int(ya / s):int(math.ceil(yb / s)), int(ca / s):int(math.ceil(cb / s))], h / s))
    return rows


def _blackhat(g, s):
    g = cv2.resize(g, (max(8, int(round(g.shape[1] * s))), max(8, int(round(g.shape[0] * s)))),
                   interpolation=cv2.INTER_AREA)
    k = int(0.6 * H_N) | 1
    return cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))).astype(np.float32)


def _text_extent(bh):
    """Dải dọc chứa chữ: các hàng có mực > 30% hàng đậm nhất (profile đã làm trơn) -> (top, bottom)."""
    p = cv2.blur(bh.sum(1).reshape(-1, 1), (1, 3)).ravel()
    on = np.where(p > 0.3 * p.max())[0]
    return (int(on[0]), int(on[-1]) + 1) if len(on) else (0, len(p))


def ink_map(row, hc):
    """Ảnh hàng + chiều cao chữ (ước lượng) -> bản đồ mực float [0, 1], cao H_N + 2*MARGIN, chữ nằm giữa.

    Chuẩn hóa 2 lần: dải hàng từ `find_text_rows` lệch ±15% -> đo lại chiều cao chữ thật bằng profile dọc
    rồi phóng lại để chữ cao đúng H_N (template matching nhạy với tỉ lệ)."""
    g = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY) if row.ndim == 3 else row
    s = H_N / max(1.0, hc)
    bh = _blackhat(g, s)
    t, b = _text_extent(bh)
    ht = b - t
    if 0.5 * H_N < ht < 2.0 * H_N:
        s *= H_N / ht
        bh = _blackhat(g, s)
        t, b = _text_extent(bh)
    c = (t + b) // 2
    top = c - H_N // 2 - MARGIN
    out = np.zeros((H_N + 2 * MARGIN, bh.shape[1]), np.float32)
    ya, yb = max(0, top), min(bh.shape[0], top + out.shape[0])
    if yb > ya:
        out[ya - top:yb - top] = bh[ya:yb]
    hi = float(np.percentile(out, 99.5))
    return np.clip(out / max(hi, 1e-3), 0, 1)


def segment(ink):
    """Tách ký tự theo profile cột (chỉ dùng khi DẠY font trên ảnh tốt) -> list[(x0, x1)]."""
    b = (ink > 0.35).astype(np.uint8)
    pitch = H_N / 7.0                                          # font chấm 5x7: khoảng cách chấm ~ H_N/7
    kk = max(3, int(round(1.2 * pitch)))
    m = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kk, kk)))
    band = m[MARGIN - 2:MARGIN + H_N + 2]
    col = band.sum(0) > 0
    segs, st = [], None
    for i, c in enumerate(np.append(col, False)):
        if c and st is None:
            st = i
        elif not c and st is not None:
            ys = np.where(band[:, st:i].sum(1) > 0)[0]
            if i - st >= 2 and len(ys) and ys[-1] - ys[0] >= 0.35 * H_N:   # bỏ nhiễu nhỏ/thấp
                segs.append((st, i))
            st = None
    # bỏ đoạn ở 2 đầu hàng nằm tách xa phần chữ (mép viền nắp / bóng ở vùng nới ngang)
    while len(segs) > 2:
        med = float(np.median([b - a for a, b in segs]))
        if segs[1][0] - segs[0][1] > 1.2 * med and (segs[0][1] - segs[0][0] < 0.8 * med or segs[0][0] <= 1):
            segs.pop(0)
        elif segs[-1][0] - segs[-2][1] > 1.2 * med and (segs[-1][1] - segs[-1][0] < 0.8 * med
                                                           or segs[-1][1] >= ink.shape[1] - 1):
            segs.pop()
        else:
            break
    return segs


# ---------------------------------------------------------------- font
GAP_KINDS = ("char", "colon", "space")     # khe thường | khe sát dấu ':' | khe có khoảng trắng


def _gap_kinds(text):
    """'NSX:220926 20:02' -> (ký tự, loại khe TRƯỚC mỗi ký tự từ ký tự thứ 2)."""
    chars, kinds, prev_space = [], [], False
    for c in text:
        if c == " ":
            prev_space = True
            continue
        if chars:
            kinds.append("space" if prev_space else "colon" if ":" in (c, chars[-1]) else "char")
        chars.append(c)
        prev_space = False
    return chars, kinds


@dataclass
class Font:
    templates: dict                    # ký tự -> template float (cao H_N + 2*T_PAD_Y), độ rộng chuẩn W_REF
    gaps: dict                         # loại khe -> (min, max) px ở tỉ lệ chuẩn
    n_samples: dict = field(default_factory=dict)
    pitch: float = 34.0                # bước lặp ký tự (mép trái -> mép trái, khe thường) ở tỉ lệ chuẩn

    def save(self, path):
        cs = sorted(self.templates)
        np.savez_compressed(path, chars=np.array(cs), n=np.array([self.n_samples.get(c, 0) for c in cs]),
                            gaps=np.array([self.gaps[k] for k in GAP_KINDS]), pitch=np.array(self.pitch),
                            **{f"t{i}": self.templates[c] for i, c in enumerate(cs)})

    @staticmethod
    def load(path):
        z = np.load(path)
        cs = [str(c) for c in z["chars"]]
        return Font({c: z[f"t{i}"] for i, c in enumerate(cs)},
                    {k: tuple(map(float, g)) for k, g in zip(GAP_KINDS, z["gaps"])},
                    {c: int(n) for c, n in zip(cs, z["n"])}, float(z["pitch"]))


def teach(samples):
    """samples: list[(ink_map, chuỗi đúng có khoảng trắng, vd 'NSX:220926 20:02')] -> (Font, số hàng dùng được).

    Chỉ dùng hàng tách được ĐÚNG số ký tự; mỗi hàng chuẩn hóa ngang để ký tự rộng trung vị = W_REF."""
    patches, gaps, used, pitches = {}, {k: [] for k in GAP_KINDS}, 0, []
    for ink, text in samples:
        chars, kinds = _gap_kinds(text)
        segs = segment(ink)
        if len(segs) != len(chars):
            continue
        wide = [b - a for (a, b), c in zip(segs, chars) if c not in ":1I"]
        ink = stretch(ink, W_REF / float(np.median(wide)))
        segs = segment(ink)
        if len(segs) != len(chars):
            continue
        used += 1
        for i, (c, (a, b)) in enumerate(zip(chars, segs)):
            pa, pb = max(0, a - T_PAD_X), min(ink.shape[1], b + T_PAD_X)
            patches.setdefault(c, []).append(ink[MARGIN - T_PAD_Y:MARGIN + H_N + T_PAD_Y, pa:pb])
            if i:
                gaps[kinds[i - 1]].append(a - segs[i - 1][1])
                if kinds[i - 1] == "char":
                    pitches.append(a - segs[i - 1][0])
    tmpl = {}
    for c, ps in patches.items():
        w = int(np.median([p.shape[1] for p in ps]))
        tmpl[c] = np.mean([cv2.resize(p, (w, p.shape[0]), interpolation=cv2.INTER_AREA) for p in ps], 0)
    default = {"char": (2.0, 12.0), "colon": (4.0, 20.0), "space": (15.0, 50.0)}
    rng = {k: ((max(1.0, min(v) - 3), max(v) + 3) if v else default[k]) for k, v in gaps.items()}
    return Font(tmpl, rng, {c: len(ps) for c, ps in patches.items()},
                float(np.median(pitches)) if pitches else 34.0), used


# ---------------------------------------------------------------- kiểm tra
@dataclass
class CharScore:
    char: str
    x: int
    score: float
    rival: str
    rival_score: float


def _ncc(ink, font, chars):
    """-> {ký tự: điểm NCC theo vị trí mép trái template (max theo dịch dọc ±(MARGIN-T_PAD_Y) px)}."""
    out = {}
    for c in chars:
        t = font.templates.get(c)
        if t is not None and t.shape[1] < ink.shape[1]:
            out[c] = np.nan_to_num(cv2.matchTemplate(ink, t, cv2.TM_CCOEFF_NORMED).max(0), nan=-1.0)
    return out


def _dp(S, chars, kinds, font, W):
    """Quy hoạch động: vị trí x từng ký tự, tổng NCC lớn nhất với ràng buộc khe -> (tổng, list x) | None."""
    NEG = -1e9
    best = np.full(W, NEG)
    s0 = S[chars[0]]
    best[:len(s0)] = s0
    backs = []
    for i in range(1, len(chars)):
        wp = font.templates[chars[i - 1]].shape[1]
        lo, hi = font.gaps[kinds[i - 1]]
        dlo = max(1, wp - 2 * T_PAD_X + int(math.floor(lo)))
        dhi = wp - 2 * T_PAD_X + int(math.ceil(hi))
        if dlo >= W:
            return None
        # cand[x] = max_{d in [dlo, dhi]} best[x - d]: cửa sổ trượt trên best đã đệm (1 phép tính thay vòng lặp khe)
        n = dhi - dlo + 1
        pad = np.concatenate([np.full(dhi, NEG), best])
        win = np.lib.stride_tricks.sliding_window_view(pad, n)[:W]     # win[x, j] = best[x - dhi + j]
        j = win.argmax(1)
        cand = win[np.arange(W), j]
        arg = np.arange(W) - dhi + j
        si = S[chars[i]]
        nb = np.full(W, NEG)
        nb[:len(si)] = cand[:len(si)] + si[:W]
        best = nb
        backs.append(arg)
    xe = int(np.argmax(best))
    if best[xe] <= NEG / 2:
        return None
    xs = [xe]
    for arg in reversed(backs):
        xs.append(int(arg[xs[-1]]))
    return float(best[xe]), xs[::-1]


def _details(ink, S, chars, xs, font):
    """Điểm từng ký tự + đối thủ tốt nhất (ký tự khác khớp ngay tại đó) + tỉ lệ mực thừa."""
    rivals = _ncc(ink, font, [c for c in font.templates])
    res = []
    for c, x in zip(chars, xs):
        wc = font.templates[c].shape[1]
        rv, rs = "", -1.0
        for d, sd in rivals.items():
            if d == c:
                continue
            xd = int(round(x + (wc - font.templates[d].shape[1]) / 2))   # căn tâm
            a, b = max(0, xd - 3), min(len(sd), xd + 4)
            if a < b and sd[a:b].max() > rs:
                rv, rs = d, float(sd[a:b].max())
        res.append(CharScore(c, x, float(S[c][x]), rv, rs))
    b = (ink[MARGIN - 2:MARGIN + H_N + 2] > 0.5).astype(np.uint8)
    cover = np.zeros(b.shape[1], bool)
    for r in res:
        cover[max(0, r.x):r.x + font.templates[r.char].shape[1]] = True
    lo = max(0, xs[0] - font.templates[chars[0]].shape[1])
    hi = min(b.shape[1], xs[-1] + 2 * font.templates[chars[-1]].shape[1])
    zone = np.zeros(b.shape[1], bool)
    zone[lo:hi] = True
    extra = b[:, zone & ~cover].sum() / max(1.0, b[:, cover].sum())
    return res, float(extra)


def estimate_scale(ink, font):
    """Tỉ lệ ngang từ tự tương quan profile cột mực: đỉnh trong khoảng bước ký tự hợp lệ (0,68–1,45 x chuẩn)
    -> f sao cho bước ký tự x f = font.pitch. None nếu không có đỉnh rõ."""
    col = ink[MARGIN:MARGIN + H_N].sum(0)
    col = col - col.mean()
    n = len(col)
    lo, hi = int(font.pitch / 1.45), int(math.ceil(font.pitch / 0.68))
    if hi >= n // 2:
        return None
    ac = np.correlate(col, col, "full")[n - 1:]
    ac = ac / max(ac[0], 1e-6)
    lag = lo + int(np.argmax(ac[lo:hi + 1]))
    if ac[lag] < 0.15:
        return None
    return round(round(font.pitch / lag / 0.05) * 0.05, 2)


def match_row(ink, texts, font, search=True):
    """Đặt chuỗi mong đợi lên hàng. texts: 1 chuỗi hoặc list ứng viên (vd giờ ±2 phút).

    1. Tìm tỉ lệ ngang (máy in phun co giãn chữ theo tốc độ băng tải): thô 0,70–1,40 bước 0,1 rồi tinh ±0,05,
       chỉ với ứng viên đầu (các ứng viên chỉ khác vài chữ số cuối).
    2. Ở tỉ lệ đó, chạy quy hoạch động cho mọi ứng viên, chọn tổng NCC lớn nhất.
    search=False: chỉ dùng tỉ lệ từ tự tương quan (không có thì 1,0), bỏ dò thô — bước nhanh khi thử nhiều hướng.
    -> (chuỗi chọn, list[CharScore], mực thừa, lỗi|None, tỉ lệ)."""
    texts = [texts] if isinstance(texts, str) else list(texts)
    ok = [t for t in texts if all(c in font.templates for c in t if c != " ")]
    if not ok:
        miss = sorted({c for t in texts for c in t if c != " " and c not in font.templates})
        return texts[0], [], 0.0, f"font chưa dạy ký tự {miss}", 1.0
    need = sorted({c for t in ok for c in t if c != " "})
    cache = {}

    def run(f, t):
        if f not in cache:
            st = stretch(ink, f)
            cache[f] = (st, _ncc(st, font, need))
        st, S = cache[f]
        chars, kinds = _gap_kinds(t)
        if any(c not in S for c in chars):
            return None
        r = _dp(S, chars, kinds, font, st.shape[1])
        return None if r is None else (r[0], r[1], chars)

    def best_f(fs):
        sc = [(run(f, ok[0]), f) for f in fs]
        sc = [(r[0], f) for r, f in sc if r]
        return max(sc)[1] if sc else None

    f0 = estimate_scale(ink, font)
    if not search:
        f = best_f([f0 or 1.0])
    else:
        f = best_f([f0] if f0 else [round(x, 2) for x in np.arange(0.70, 1.41, 0.10)])
    if f is None and f0 and search:
        f = best_f([round(x, 2) for x in np.arange(0.70, 1.41, 0.10)])
    if f is None:
        return ok[0], [], 0.0, "hàng quá ngắn so với chuỗi mong đợi", 1.0
    f = best_f([round(f + d, 2) for d in (-0.05, 0.0, 0.05)])
    best = None
    for t in ok:
        r = run(f, t)
        if r and (best is None or r[0] > best[0]):
            best = (r[0], r[1], r[2], t)
    _, xs, chars, t = best
    st, S = cache[f]
    res, extra = _details(st, S, chars, xs, font)
    return t, res, extra, None, f


# ---------------------------------------------------------------- dò góc chữ 360°
A_R = 160          # bán kính nắp khi dò góc (px)
A_HC = 0.105       # chiều cao chữ / bán kính nắp (đo trên 6 nắp ĐẠT: 0,101–0,111)


def _angle_ink(frame, cx, cy, r):
    """Bản đồ mực nhị phân của đĩa nắp, thu về bán kính A_R, tâm nắp ở (A_R, A_R)."""
    H, W = frame.shape[:2]
    s = A_R / r
    M = np.float32([[s, 0, A_R - cx * s], [0, s, A_R - cy * s]])
    g = cv2.warpAffine(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame, M,
                       (2 * A_R + 1, 2 * A_R + 1), flags=cv2.INTER_AREA, borderValue=128)
    k = int(0.07 * A_R) | 1
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    disk = np.zeros_like(g)
    cv2.circle(disk, (A_R, A_R), int(0.93 * A_R), 255, -1)
    bh[disk == 0] = 0
    thr = max(12.0, 0.35 * float(np.percentile(bh[disk > 0], 99.5)))
    return (bh > thr).astype(np.uint8)


def _band_score(m, ang):
    """Xoay bản đồ mực `ang` độ (chiều cv2) -> điểm "2 hàng chữ dài song song": độ phủ ngang của 2 dải cao bằng
    chiều cao chữ, cách nhau 1,15–1,9 lần chiều cao, trừ độ phủ 2 dải sát bên ngoài (chữ thật thì bên ngoài trống;
    vân lóa / viền nắp phủ cả hai bên)."""
    hc = int(round(A_HC * A_R))
    w = cv2.warpAffine(m, cv2.getRotationMatrix2D((A_R, A_R), ang, 1.0), m.shape[::-1], flags=cv2.INTER_NEAREST)
    cs = np.vstack([np.zeros((1, w.shape[1]), np.int32), np.cumsum(w, 0, dtype=np.int32)])
    band = ((cs[hc:] - cs[:-hc]) > 0).astype(np.uint8)
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (int(0.7 * hc) | 1, 1)))
    cov = band.sum(1, dtype=np.float32) / (2 * A_R)
    n, g = len(cov), hc + 2
    best = -9.0
    for p in range(int(1.15 * hc), int(1.9 * hc)):
        if n - p - 2 * g <= 0:
            break
        y = np.arange(g, n - p - g)
        best = max(best, float((cov[y] + cov[y + p] - cov[y - g] - cov[y + p + g]).max()))
    return best


def _sharpness(xs, ys, angs):
    """Độ sắc profile chiếu (tổng bình phương histogram) theo các góc -> tinh chỉnh góc quanh ứng viên."""
    t = np.deg2rad(np.asarray(angs))[:, None]
    v = ys[None] * np.cos(t) - xs[None] * np.sin(t)     # tọa độ y sau khi xoay cv2 `ang` độ
    nb = A_R + 1
    idx = np.clip(((v + A_R) / 2).astype(int), 0, nb - 1)
    out = []
    for i in range(len(angs)):
        h = np.convolve(np.bincount(idx[i], minlength=nb).astype(np.float32), np.ones(3) / 3, "same")
        out.append(float((h ** 2).sum()))
    return np.array(out)


def text_angles(frame, cx, cy, r, k=3, step=3.0):
    """-> list góc ứng viên (độ, chiều cv2.getRotationMatrix2D, mod 180) làm hàng chữ nằm ngang, tốt nhất trước.

    Chưa phân biệt a / a + 180 (chữ ngược) — việc đó do khớp font quyết định."""
    m = _angle_ink(frame, cx, cy, r)
    angs = np.arange(0.0, 180.0, step)
    sc = np.array([_band_score(m, a) for a in angs])
    peaks = []
    for i in np.argsort(-sc):
        if all(abs((angs[i] - b + 90) % 180 - 90) > 8 for b in peaks):
            peaks.append(float(angs[i]))
        if len(peaks) == k:
            break
    ys, xs = np.nonzero(m)
    xs, ys = xs.astype(np.float32) - A_R, ys.astype(np.float32) - A_R
    out = []
    for a in peaks:
        fine = np.arange(a - step - 1, a + step + 1.01, 0.5)
        out.append(float(fine[int(np.argmax(_sharpness(xs, ys, fine)))] % 180))
    return out


def rotate_lid(frame, cx, cy, r, ang, roi=(-1.15, -0.55, 1.15, 0.5)):
    """Xoay ảnh `ang` độ quanh tâm nắp, chỉ tính vùng ROI (+ lề) -> (ảnh, cx, cy mới). Ngoài khung: xám 128."""
    x0, y0 = (roi[0] - 0.05) * r, (roi[1] - 0.05) * r
    w, h = int((roi[2] - roi[0] + 0.1) * r), int((roi[3] - roi[1] + 0.1) * r)
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), ang, 1.0)
    M[0, 2] += -cx - x0
    M[1, 2] += -cy - y0
    img = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(128, 128, 128))
    return img, -x0, -y0


class XlaVerifier:
    """OCV thuần XLA. cfg['ocv']: min_score, min_margin, max_extra_ink, roi, lid."""

    def __init__(self, font, cfg):
        self.font = font
        self.cfg = cfg
        o = cfg.get("ocv", {})
        self.min_score = o.get("min_score", 0.5)
        self.min_margin = o.get("min_margin", 0.0)
        self.max_extra = o.get("max_extra_ink", 0.08)
        self.roi = o.get("roi", [-1.15, -0.55, 1.15, 0.5])
        self.lid_fixed = o.get("lid")
        self.orient = o.get("orient", "auto")            # auto: dò góc 360° | upright: nắp đã định hướng sẵn
        self.angle_candidates = o.get("angle_candidates", 3)
        self.angle_stop = o.get("angle_stop_score", 0.6)

    def _check(self, label, ink, texts, search=True):
        t, res, extra, err, f = match_row(ink, texts, self.font, search)
        if err:
            return t, [f"{label}: {err}"], res, extra, f
        reasons = []
        for i, r in enumerate(res):
            if r.score < self.min_score:
                reasons.append(f"{label}: ký tự '{r.char}' (vị trí {i + 1}) mờ/thiếu/bị che, điểm {r.score:.2f}")
            elif r.score - r.rival_score < self.min_margin:
                reasons.append(f"{label}: ký tự '{r.char}' (vị trí {i + 1}) giống '{r.rival}' hơn "
                               f"({r.rival_score:.2f} >= {r.score:.2f})")
        if extra > self.max_extra:
            reasons.append(f"{label}: mực thừa ngoài các ký tự mong đợi ({100 * extra:.0f}%)")
        return t, reasons, res, extra, f

    def _verify_upright(self, frame, cx, cy, r, expected, search=True):
        rows = find_text_rows(frame, cx, cy, r, self.roi)
        if len(rows) != 2:
            return "FAIL", ["Không tách được 2 hàng chữ trong vùng in (thiếu dòng/không có chữ)"], \
                {"rows": [img for img, _ in rows], "score": -1.0}
        inks = [ink_map(img, hc) for img, hc in rows]
        reasons, fields, allsc = [], {}, []
        for (k, v), ink in zip(expected.items(), inks):       # hàng trên = NSX, hàng dưới = HSD
            c, rs, res, extra, f = self._check(k, ink, v, search)
            reasons += rs
            allsc += [x.score for x in res] or [0.0]
            fields[k] = {"expected": c, "min_score": round(min((x.score for x in res), default=0.0), 3),
                         "extra_ink": round(extra, 3), "scale_x": f,
                         "chars": [(x.char, round(x.score, 3), x.rival, round(x.rival_score, 3)) for x in res]}
        info = {"fields": fields, "inks": inks, "rows": [img for img, _ in rows], "score": float(np.mean(allsc))}
        return ("PASS" if not reasons else "FAIL"), reasons, info

    def verify_frame(self, frame, expected, lid=None):
        """expected: {'NSX': chuỗi | list ứng viên, 'HSD': chuỗi}; lid: (x, y, r) | dict | None (Hough).

        orient=auto: thử nhanh (không dò tỉ lệ đầy đủ) các góc ứng viên (text_angles) theo cả 2 chiều a / a+180,
        dừng khi ĐẠT hoặc điểm khớp trung bình >= angle_stop_score (góc sai đo được <= 0,53); rồi kiểm tra đầy đủ
        ở hướng có điểm cao nhất."""
        from .lid import detect_lid
        lid = lid or self.lid_fixed
        if lid is None:
            lid = detect_lid(frame, self.cfg["detection"])
            if lid is None:
                return "FAIL", ["Không phát hiện nắp trong ảnh"], {}
        cx, cy, r = (lid["x"], lid["y"], lid["r"]) if isinstance(lid, dict) else lid
        if self.orient == "upright":
            st, rs, info = self._verify_upright(frame, cx, cy, r, expected)
            info["angle"] = 0.0
            return st, rs, info
        best = None
        for a in text_angles(frame, cx, cy, r, self.angle_candidates):
            for ang in (a, (a + 180) % 360):
                img, ncx, ncy = rotate_lid(frame, cx, cy, r, ang, self.roi)
                st, rs, info = self._verify_upright(img, ncx, ncy, r, expected, search=False)   # bước nhanh
                info["angle"] = round(ang, 1)
                if st == "PASS":
                    return st, rs, info
                if best is None or info["score"] > best[1]:
                    best = ((img, ncx, ncy, ang), info["score"])
                if info["score"] >= self.angle_stop:     # đủ chắc đúng hướng
                    break
            if best[1] >= self.angle_stop:
                break
        if best is None:
            return "FAIL", ["Không tìm được hướng chữ"], {}
        (img, ncx, ncy, ang), _ = best
        st, rs, info = self._verify_upright(img, ncx, ncy, r, expected)          # kiểm tra đầy đủ ở hướng tốt nhất
        info["angle"] = round(ang, 1)
        return st, rs, info
