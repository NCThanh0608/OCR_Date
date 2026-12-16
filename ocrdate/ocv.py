"""OCV (Optical Character Verification): kiểm tra ảnh in có ĐÚNG chuỗi mong đợi hay không.

Khác OCR (đọc mù rồi đoán nghĩa): ta biết trước nội dung máy in phải in, ví dụ
    NSX:220926 20:02
    HSD:220327 721
nên với mỗi hàng chữ ta lấy ma trận xác suất CTC của bộ nhận dạng (T khung x 18710 ký tự) và **căn cưỡng bức**
(CTC forced alignment, Viterbi) chuỗi mong đợi vào đó -> xác suất của TỪNG ký tự mong đợi tại đúng vị trí của nó.
Ký tự bị che/mờ/sai -> xác suất thấp -> LỖI, kèm chỉ rõ ký tự nào.

Thêm kiểm tra chéo: chuỗi đọc tham lam (argmax) sau chuẩn hóa phải trùng chuỗi mong đợi -> bắt được ký tự THỪA
(căn cưỡng bức bỏ qua ký tự thừa) và chống "bịa" (OCR đọc 2002 khi '0:' bị che: ':' mong đợi sẽ có xác suất thấp).

Đầu vào: 1 ảnh/nắp do cảm biến quang kích chụp khi nắp ở giữa khung (không cần theo dõi, bỏ phiếu nhiều khung).
"""
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from .lid import LidObs, crop_lid, detect_lid
from .ocr import MODELS_DIR, rotate_bound

# Tập ký tự chấp nhận cho mỗi ký tự mong đợi (font chấm hay bị đọc nhầm CHỮ <-> SỐ; nhầm SỐ <-> SỐ thì vẫn LỖI).
_EQUIV = {
    "N": "NWMn", "S": "S5$s", "X": "XKx", "H": "Hh", "D": "D0Oo",
    ":": ":;.", "0": "0OoDQ", "1": "1Il|i", "2": "2Zz", "5": "5Ss", "6": "6Gb", "8": "8B", "9": "9gq",
    "7": "7T", "4": "4A", "3": "3", " ": " ",
    "\u00a7": ":;.1",   # '§' = dấu ':' ngay sau nhãn, hay bị đọc thành '1' (':' giữa giờ thì KHÔNG cho '1')
}
_NORM = {c: k for k, v in _EQUIV.items() for c in v if k not in "NSXHD\u00a7"}  # chuẩn hóa vùng số


def _norm_digits(s):
    return "".join(_NORM.get(c, c) for c in s if not c.isspace())


@dataclass
class FieldCheck:
    label: str
    expected: str
    read: str = ""                 # chuỗi đọc tham lam của hàng
    char_probs: list = field(default_factory=list)   # [(ký tự, xác suất)]
    ok: bool = False
    reasons: list = field(default_factory=list)

    @property
    def min_prob(self):
        return min((p for _, p in self.char_probs), default=0.0)


class Verifier:
    def __init__(self, engine, cfg):
        """engine: OCREngine (dùng det + estimate_angle); rec chạy trực tiếp bằng onnxruntime để lấy xác suất."""
        import onnxruntime as ort
        self.engine, self.cfg = engine, cfg
        rec_name = cfg["ocr"].get("rec_model") or "PP-OCRv6_medium_rec"
        y = yaml.safe_load(open(MODELS_DIR / rec_name / "inference.yml", encoding="utf-8"))
        chars = ["blank"] + list(y["PostProcess"]["character_dict"]) + [" "]
        self.chars = chars
        self.idx = {c: i for i, c in enumerate(chars)}
        prov = ["CPUExecutionProvider"]
        opts = [{}]
        if getattr(engine, "device", "cpu") == "gpu":
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            opts = [{"cudnn_conv_algo_search": "HEURISTIC"}, {}]
        self.sess = ort.InferenceSession(str(MODELS_DIR / rec_name / "inference.onnx"),
                                         providers=prov, provider_options=opts)
        self.in_name = self.sess.get_inputs()[0].name
        oc = cfg.get("ocv", {})
        self.min_char_prob = oc.get("min_char_prob", 0.5)
        self.row_extend = oc.get("row_extend", 4.0)
        self.crop_radius = oc.get("crop_radius", 1.1)
        self.clahe = cv2.createCLAHE(clipLimit=float(oc["clahe"]), tileGridSize=(4, 4)) if oc.get("clahe") else None
        self.upright = bool(oc.get("upright", False))
        self.rec_bucket = 320 if getattr(engine, "device", "cpu") == "gpu" else 0
        engine.det_fixed_side = int(oc.get("det_side", 0) or 0)
        self.fast = bool(oc.get("fast", True)) and self.upright   # đường nhanh chỉ khi nắp đã định hướng
        self.fallback_det = bool(oc.get("fallback_det", True))
        self.roi = oc.get("roi", [-1.15, -0.55, 1.15, 0.5])        # vùng chữ (x0, y0, x1, y1) theo bán kính nắp
        self.lid_fixed = oc.get("lid")                              # [x, y, r] khi cảm biến cố định vị trí nắp
        if oc.get("warmup", True):
            self._warmup()

    def _warmup(self):
        """Chạy thử để GPU tạo sẵn kế hoạch cuDNN cho các cỡ hay gặp -> nắp thật đầu tiên không chậm ~2 s."""
        for B, W in ((2, 320), (2, 640), (2, 960), (1, 1280)):
            self.sess.run(None, {self.in_name: np.zeros((B, 3, 48, W), np.float32)})
        if self.engine.det_fixed_side:
            self.engine.detect(np.full((self.engine.det_fixed_side,) * 2 + (3,), 200, np.uint8))

    # ---------- nhận dạng: ma trận xác suất ----------
    def _rec_probs(self, imgs):
        """Nhận dạng 1 lô ảnh hàng -> list ma trận xác suất (T, C) đã softmax.

        Cả lô đệm 0 về cùng chiều rộng, làm tròn lên bội số 320 px: GPU chỉ gặp vài cỡ đầu vào cố định
        (mỗi cỡ mới cuDNN phải lập kế hoạch lại ~50–100 ms). Đệm 0 = cách PaddleX ghép lô, phần đệm ra blank."""
        H = 48
        rws = [min(3200, int(math.ceil(H * im.shape[1] / im.shape[0]))) for im in imgs]
        if not self.rec_bucket:   # CPU: đệm rộng chỉ tốn thêm phép tính -> chạy từng hàng
            out = []
            for im, rw in zip(imgs, rws):
                W = max(320, rw)
                x = np.zeros((1, 3, H, W), np.float32)
                x[0, :, :, :rw] = (cv2.resize(im, (rw, H)).astype(np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
                out.append(self.sess.run(None, {self.in_name: x})[0][0])
            return out
        W = min(3200, max(320, -(-max(rws) // self.rec_bucket) * self.rec_bucket))
        if W > 1120 and len(imgs) > 1:
            # onnxruntime-gpu 1.30: lô >= 2 ảnh rộng 1280 lỗi "CUDA illegal memory access" (Reduce) -> chạy từng ảnh
            return [p for im in imgs for p in self._rec_probs([im])]
        batch = np.zeros((len(imgs), 3, H, W), np.float32)
        for i, (im, rw) in enumerate(zip(imgs, rws)):
            x = cv2.resize(im, (rw, H)).astype(np.float32).transpose(2, 0, 1) / 255.0
            batch[i, :, :, :rw] = (x - 0.5) / 0.5
        out = self.sess.run(None, {self.in_name: batch})[0]
        T = out.shape[1]
        # cắt phần khung ứng với vùng đệm (giữ thêm 2 khung đệm cho CTC kết thúc)
        return [out[i, :min(T, int(math.ceil(T * rw / W)) + 2)] for i, rw in enumerate(rws)]

    def _greedy(self, P):
        a = P.argmax(1)
        out, prev = [], 0
        for k in a:
            if k != prev and k != 0:
                out.append(self.chars[k])
            prev = k
        return "".join(out)

    def _align(self, P, target):
        """Viterbi CTC: -> (log-score trung bình, [(ký tự, xác suất lớn nhất tại các khung gán cho nó)])."""
        T = P.shape[0]
        L = len(target)
        if L == 0 or T < L:
            return -1e9, [(c, 0.0) for c in target]
        # xác suất mỗi ký tự mong đợi = tổng xác suất các ký tự tương đương
        cp = np.stack([P[:, [self.idx[c] for c in _EQUIV.get(t, t) if c in self.idx]].sum(1) for t in target], 1)
        blank = P[:, 0]
        S = 2 * L + 1
        lp = np.full((T, S), -np.inf)
        e = np.empty((T, S))
        e[:, 0::2] = np.log(blank + 1e-12)[:, None]
        e[:, 1::2] = np.log(cp + 1e-12)
        back = np.zeros((T, S), np.int8)
        lp[0, 0], lp[0, 1] = e[0, 0], e[0, 1]
        for t in range(1, T):
            prev = lp[t - 1]
            c0 = prev
            c1 = np.concatenate([[-np.inf], prev[:-1]])
            c2 = np.concatenate([[-np.inf, -np.inf], prev[:-2]])
            # bỏ qua blank chỉ khi 2 ký tự liền kề khác nhau
            skip_ok = np.zeros(S, bool)
            skip_ok[3::2] = np.array([target[i] != target[i - 1] for i in range(1, L)])
            c2 = np.where(skip_ok, c2, -np.inf)
            st = np.stack([c0, c1, c2])
            b = st.argmax(0)
            lp[t] = st[b, np.arange(S)] + e[t]
            back[t] = b
        end = S - 1 if lp[-1, S - 1] >= lp[-1, S - 2] else S - 2
        score = lp[-1, end] / T
        s, best = end, np.zeros(L)
        for t in range(T - 1, -1, -1):
            if s % 2 == 1:
                best[s // 2] = max(best[s // 2], cp[t, s // 2])
            s -= back[t, s]
        return float(score), [(c, float(p)) for c, p in zip(target, best)]

    # ---------- hàng chữ ----------
    def _rows(self, img):
        polys = [np.asarray(p, np.float32).reshape(-1, 2) for p in self.engine.detect(img)]
        if not polys:
            return []
        hs = np.median([np.ptp(p[:, 1]) for p in polys])
        polys.sort(key=lambda p: p[:, 1].mean())
        rows, cur = [], [polys[0]]
        for p in polys[1:]:
            if abs(p[:, 1].mean() - np.mean([q[:, 1].mean() for q in cur])) < 0.6 * hs:
                cur.append(p)
            else:
                rows.append(cur)
                cur = [p]
        rows.append(cur)
        out = []
        H, W = img.shape[:2]
        for r in rows:
            pts = np.concatenate(r)
            x0, y0 = np.floor(pts.min(0)).astype(int)
            x1, y1 = np.ceil(pts.max(0)).astype(int)
            # biết trước độ dài chuỗi -> nới ngang để lấy cả cụm mực nhạt mà det bỏ sót (vd mã lô "721")
            m, mx = max(2, int(0.15 * (y1 - y0))), int(self.row_extend * (y1 - y0))
            ya, yb = max(0, y0 - m), min(H, y1 + m)
            if x1 - x0 > 8 and yb - ya > 4:
                # 2 phương án cắt: sát hộp det, và nới ngang -> chọn phương án căn khớp tốt hơn
                vs = [img[ya:yb, max(0, x0 - m):min(W, x1 + m)], img[ya:yb, max(0, x0 - mx):min(W, x1 + mx)]]
                if self.clahe is not None:   # mực nhạt: thêm phương án tăng tương phản cục bộ
                    vs += [cv2.cvtColor(self.clahe.apply(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)), cv2.COLOR_GRAY2BGR)
                           for v in vs]
                out.append(vs)
        return out

    @staticmethod
    def _target(label, expected):
        t = expected.replace(" ", "")
        if t.startswith(label + ":"):
            t = label + "\u00a7" + t[len(label) + 1:]
        return t

    def _check(self, label, expected, P, read):
        fc = FieldCheck(label, expected, read)
        tgt = self._target(label, expected)
        _, cps = self._align(P, tgt)
        fc.char_probs = [(":" if c == "\u00a7" else c, p) for c, p in cps]
        tgt = tgt.replace("\u00a7", ":")
        bad = [(i, c, p) for i, (c, p) in enumerate(fc.char_probs) if p < self.min_char_prob]
        for i, c, p in bad:
            fc.reasons.append(f"{label}: ký tự '{c}' (vị trí {i + 1} trong '{tgt}') mờ/thiếu/sai, p={p:.2f}")
        # kiểm tra chéo bằng chuỗi đọc tham lam: phần sau nhãn phải đúng y chuỗi mong đợi (không thừa ký tự)
        lab = len(label)
        exp_val = _norm_digits(tgt[lab + 1:])
        got = _norm_digits(read)
        k = got.find(exp_val)
        if k < 0:
            fc.reasons.append(f"{label}: đọc được '{read}', không khớp '{expected}'")
        else:
            tail = got[k + len(exp_val):]
            if tail:
                fc.reasons.append(f"{label}: thừa ký tự '{tail}' sau '{expected}'")
        fc.ok = not fc.reasons
        return fc

    # ---------- 1 ảnh ----------
    def verify_crop(self, crop, expected):
        """crop: ảnh nắp. expected: {'NSX': 'NSX:220926 20:02', 'HSD': 'HSD:220327 721'}; mỗi giá trị có thể là
        list ứng viên (vd giờ in trong cửa sổ ±2 phút quanh giờ chụp) -> chọn ứng viên căn khớp nhất.

        -> (status, reasons, info)."""
        # upright: nắp đã được định hướng sẵn (chữ ngang, đúng chiều) -> bỏ dò góc và thử chiều 180°
        angle = 0.0 if self.upright else self.engine.estimate_angle(crop)
        if angle is None:
            return "FAIL", ["Không phát hiện dòng chữ in nào trên nắp"], {"angle": None}
        best = None
        img0 = rotate_bound(crop, -angle)
        rows0 = self._rows(img0)   # det chạy 1 lần; chiều a+180 chỉ cần xoay 180° từng ảnh hàng
        if not rows0:
            return "FAIL", ["Không phát hiện dòng chữ in nào trên nắp"], {"angle": round(float(angle) % 360, 1)}
        for a, flip in ((angle, False),) + (() if self.upright else ((angle + 180, True),)):
            img = cv2.rotate(img0, cv2.ROTATE_180) if flip else img0
            flat = [cv2.rotate(c, cv2.ROTATE_180) if flip else c for vs in rows0 for c in vs]
            Ps = iter(self._rec_probs(flat))
            rows = [[(P, self._greedy(P)) for P in (next(Ps) for _ in vs)] for vs in rows0]
            # mỗi hàng, mỗi trường: chọn phương án cắt cho điểm căn cao nhất
            sc, pick = {}, {}
            for k, v in expected.items():
                cands = v if isinstance(v, (list, tuple)) else [v]
                sc[k], pick[k] = [], []
                for vs in rows:
                    ss = [(self._align(P, self._target(k, c))[0], j, c) for j, (P, _) in enumerate(vs)
                          for c in cands]
                    s_, j, c = max(ss)
                    sc[k].append(s_)
                    pick[k].append((vs[j], c))
            # gán mỗi trường vào hàng cho điểm căn cao nhất (2 trường phải ở 2 hàng khác nhau)
            assign, total = {}, 0.0
            used = set()
            for k in sorted(expected, key=lambda k: -max(sc[k], default=-1e9)):
                cand = [(s, i) for i, s in enumerate(sc[k]) if i not in used]
                if cand:
                    s, i = max(cand)
                    assign[k] = i
                    used.add(i)
                    total += s
                else:
                    total += -1e9
            if best is None or total > best[0]:
                best = (total, a, img, pick, assign)
        _, a, img, pick, assign = best
        checks = {}
        for k, v in expected.items():
            if k not in assign:
                checks[k] = FieldCheck(k, v if isinstance(v, str) else v[0], reasons=[f"Không thấy hàng {k}"])
                continue
            (P, read), c = pick[k][assign[k]]
            checks[k] = self._check(k, c, P, read)
        reasons = [r for c in checks.values() for r in c.reasons]
        status = "PASS" if all(c.ok for c in checks.values()) else "FAIL"
        info = {"angle": round(float(a) % 360, 1), "img": img,
                "fields": {k: {"expected": c.expected, "read": c.read, "min_prob": round(c.min_prob, 3),
                               "char_probs": [(ch, round(p, 3)) for ch, p in c.char_probs]}
                           for k, c in checks.items()}}
        return status, reasons, info

    # ---------- đường nhanh: nắp đã định hướng, vị trí biết trước ----------
    def _text_rows(self, frame, cx, cy, r):
        """Cắt 2 hàng chữ trong ROI quanh tâm nắp bằng profile mực theo hàng (không chạy det).

        -> list ảnh hàng (độ phân giải gốc), trên xuống dưới; [] nếu không thấy mực."""
        H, W = frame.shape[:2]
        x0, y0 = int(max(0, cx + self.roi[0] * r)), int(max(0, cy + self.roi[1] * r))
        x1, y1 = int(min(W, cx + self.roi[2] * r)), int(min(H, cy + self.roi[3] * r))
        roi = frame[y0:y1, x0:x1]
        if roi.size == 0:
            return []
        s = 640 / roi.shape[1]
        g = cv2.cvtColor(cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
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
            # 2 hàng: cặp đoạn liền kề có nhiều mực nhất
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
            col = ink[a:b].sum(0)
            xs = np.where(col > 0)[0]
            if not len(xs):
                return []
            # nới 2,5x chiều cao chữ: chữ in tràn sát mép nắp bị mặt nạ đĩa cắt (pass2 mất '2' cuối của "20:02")
            ca, cb = max(0, xs[0] - int(2.5 * h)), min(ink.shape[1], xs[-1] + int(2.5 * h))
            ya, yb = max(0, a - int(0.25 * h)), min(ink.shape[0], b + int(0.25 * h))
            rows.append(roi[int(ya / s):int(math.ceil(yb / s)), int(ca / s):int(math.ceil(cb / s))])
        return rows

    def _pick_candidate(self, label, cands, read):
        """Chuỗi đọc tham lam khớp đúng 1 ứng viên -> chỉ căn ứng viên đó (bỏ 4 lần căn thừa)."""
        got = _norm_digits(read)
        hit = [c for c in cands if _norm_digits(self._target(label, c).replace("\u00a7", ":")[len(label) + 1:]) in got]
        return hit[:1] or cands

    def verify_fast(self, frame, expected, lid=None):
        """Nắp đã định hướng (chữ ngang, đúng chiều) + biết vị trí nắp: ROI -> 2 hàng -> rec 1 lô -> căn CTC.

        Không ước lượng góc, không det, không thử 180°. LỖI ở đường nhanh -> kiểm tra lại bằng đường det
        (`fallback_det`) để chắc không phải do cắt hàng hụt; ĐẠT thì trả ngay."""
        lid = lid or self.lid_fixed
        if lid is None:
            det = detect_lid(frame, self.cfg["detection"])
            if det is None:
                return "FAIL", ["Không phát hiện nắp trong ảnh (cảm biến kích nhưng camera không thấy nắp)"], {}
            lid = det
        cx, cy, r = (lid["x"], lid["y"], lid["r"]) if isinstance(lid, dict) else lid
        rows = self._text_rows(frame, cx, cy, r)
        checks = {}
        if len(rows) == 2:
            Ps = self._rec_probs(rows)
            for (k, v), P in zip(expected.items(), Ps):             # hàng trên = NSX, hàng dưới = HSD
                read = self._greedy(P)
                cands = self._pick_candidate(k, v if isinstance(v, (list, tuple)) else [v], read)
                best = max(cands, key=lambda c: self._align(P, self._target(k, c))[0])
                checks[k] = self._check(k, best, P, read)
        if checks and all(c.ok for c in checks.values()):
            info = {"angle": 0.0, "path": "fast", "img": np.vstack([cv2.resize(rw, (800, int(800 * rw.shape[0] / rw.shape[1])))
                                                                   for rw in rows]),
                    "fields": {k: {"expected": c.expected, "read": c.read, "min_prob": round(c.min_prob, 3),
                                   "char_probs": [(ch, round(p, 3)) for ch, p in c.char_probs]}
                               for k, c in checks.items()}}
            return "PASS", [], info
        if self.fallback_det:
            ob = LidObs(0, cx, cy, r)
            crop = crop_lid(frame, ob, self.cfg["ocr"]["crop_max_side"], self.crop_radius)
            st, rs, info = self.verify_crop(crop, expected)
            info["path"] = "fast->det"
            info["crop"] = crop
            return st, rs, info
        reasons = [x for c in checks.values() for x in c.reasons] or ["Không tách được 2 hàng chữ trong vùng in"]
        info = {"angle": 0.0, "path": "fast",
                "fields": {k: {"expected": c.expected, "read": c.read, "min_prob": round(c.min_prob, 3),
                               "char_probs": [(ch, round(p, 3)) for ch, p in c.char_probs]} for k, c in checks.items()}}
        return "FAIL", reasons, info

    def verify_frame(self, frame, expected, lid=None):
        if self.fast:
            return self.verify_fast(frame, expected, lid)
        """frame: ảnh đầy đủ do cảm biến kích chụp (nắp ở giữa)."""
        det = lid or self.lid_fixed or detect_lid(frame, self.cfg["detection"])
        if isinstance(det, dict):
            det = (det["x"], det["y"], det["r"])
        if det is None:
            return "FAIL", ["Không phát hiện nắp trong ảnh (cảm biến kích nhưng camera không thấy nắp)"], {}
        ob = LidObs(0, *det)
        crop = crop_lid(frame, ob, self.cfg["ocr"]["crop_max_side"], self.crop_radius)
        status, reasons, info = self.verify_crop(crop, expected)
        info["crop"] = crop
        return status, reasons, info


def verify_burst(verifier, frames, expected, lids=None):
    """Chụp loạt khi cảm biến kích: ĐẠT nếu có 1 ảnh qua mọi kiểm tra (lỗi in là cố định trên nắp, còn
    lóa/nhòe chuyển động thì thay đổi giữa các ảnh). LỖI -> trả lý do của ảnh có điểm tốt nhất."""
    best = None
    for i, f in enumerate(frames):
        st, rs, info = verifier.verify_frame(f, expected, lids[i] if lids else None)
        info["burst_index"] = i
        if st == "PASS":
            return st, rs, info
        key = sum(d["min_prob"] for d in info.get("fields", {}).values())
        if best is None or key > best[0]:
            best = (key, st, rs, info)
    return best[1:]


def add_months(d, n):
    """Cộng n tháng lịch; ngày vượt cuối tháng -> ngày cuối tháng (31/08 + 6 tháng = 28/02)."""
    import calendar
    from datetime import date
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
    from datetime import timedelta
    return [(center + timedelta(minutes=k)).strftime("%H:%M") for k in range(-minutes, minutes + 1)]
