"""OCR chữ in phun trên nắp: phát hiện dòng (PP-OCRv6 det) + nhận dạng (PP-OCRv6 rec), tự ghép.

Không dùng pipeline `PaddleOCR` vì trên video MP4 (H.264) nó trả về rỗng ở phần lớn khung:
vân giấy bạc + nhiễu nén làm bản đồ xác suất của bộ phát hiện lan ra cả mặt nắp -> hộp khổng lồ
hoặc không có hộp. Cách xử lý:
- bộ phát hiện chạy trên ảnh làm mờ Gauss (`det_blur`, mặc định 7x7) để xóa vân nhỏ;
- bộ nhận dạng đọc từng dòng cắt từ ảnh GỐC (nét hơn).
Đo trên 14 khung khó: pipeline PaddleOCR 4/28 trường, tự ghép không làm mờ 1/28, có làm mờ 22/28.

Hướng chữ trên nắp tùy ý (0–360°):
1. `estimate_angle`: chạy bộ phát hiện trên ảnh 512 px xoay trước 0/90/45/135° (dừng sớm khi chữ gần ngang), chọn lần có tổng chiều dài
   hộp chữ dài (tỉ lệ ≥ 3) lớn nhất, lấy trung bình góc các hộp (trên vòng 180°) rồi trừ góc xoay trước.
2. Góc chỉ đúng modulo 180° -> pipeline thử cả a và a+180 ở khung đầu, khóa chiều đọc tốt hơn.
   (Bộ phân loại hướng dòng PP-LCNet lật sai nhiều với font chấm nên không dùng.)
"""
import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_DET, DEFAULT_REC = "PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"


def rotate_bound(img, deg, border=(200, 200, 200)):
    """Xoay ngược chiều kim đồng hồ `deg` độ, nới khung để không mất góc ảnh."""
    if abs(deg) % 360 < 1e-3:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=border)


def crop_poly(img, pts):
    """Cắt và nắn phẳng một hộp chữ 4 điểm (thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    if w < 2 or h < 2:
        return None
    M = cv2.getPerspectiveTransform(pts, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)


def _long_box_angles(polys, min_aspect=3.0):
    out = []
    for p in polys:
        (_, _), (bw, bh), a = cv2.minAreaRect(np.asarray(p, np.float32).reshape(-1, 2))
        L, S = max(bw, bh), min(bw, bh)
        if S < 1 or L / S < min_aspect:
            continue
        ang = a if bw >= bh else a + 90   # góc cạnh dài, trục y hướng xuống (chiều kim đồng hồ)
        out.append((-ang, L))              # đổi sang ngược chiều kim đồng hồ
    return out


def _add_gpu_dlls(dirs):
    """Nạp DLL CUDA/cuDNN (cài bằng pip --target ra ngoài site-packages) trước khi tạo phiên onnxruntime."""
    import glob
    for pat in dirs or []:
        for d in glob.glob(os.path.expandvars(pat)):
            if os.path.isdir(d):
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    import onnxruntime as ort
    ort.set_default_logger_severity(3)  # bỏ hàng trăm cảnh báo "Removing initializer" của mô hình chuyển đổi
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("device=gpu nhưng onnxruntime không có CUDAExecutionProvider — cài onnxruntime-gpu")


def _session_providers(obj, depth=0, seen=None):
    """Tìm InferenceSession bên trong đối tượng PaddleX, trả về danh sách provider đang dùng."""
    import onnxruntime as ort
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth > 8:
        return []
    seen.add(id(obj))
    if isinstance(obj, ort.InferenceSession):
        return obj.get_providers()
    for v in getattr(obj, "__dict__", {}).values():
        p = _session_providers(v, depth + 1, seen)
        if p:
            return p
    return []


class OCREngine:
    """engine: 'onnxruntime' (cần models/<tên>/inference.onnx, tạo bằng tools/export_onnx.py) | 'paddle'."""

    def __init__(self, lang="en", det_model=None, rec_model=None, engine="onnxruntime", threads=None,
                 angle_det_side=512, det_blur=7, device="cpu", gpu_lib_dirs=None):
        if device == "gpu":
            _add_gpu_dlls(gpu_lib_dirs)
        from paddleocr import TextDetection, TextRecognition
        det, rec = det_model or DEFAULT_DET, rec_model or DEFAULT_REC
        if engine == "onnxruntime":
            for n in (det, rec):
                if not (MODELS_DIR / n / "inference.onnx").exists():
                    raise FileNotFoundError(f"Thiếu {MODELS_DIR / n / 'inference.onnx'} — chạy tools/export_onnx.py")
            ec = {}
            if threads:
                ec["intra_op_num_threads"] = int(threads)
            if device == "gpu":
                ec["providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                # ảnh xoay có kích thước thay đổi -> EXHAUSTIVE (mặc định) dò lại thuật toán conv mỗi cỡ mới
                ec["provider_options"] = [{"cudnn_conv_algo_search": "HEURISTIC"}, {}]
            extra = {"engine": "onnxruntime", **({"engine_config": ec} if ec else {})}
            self.det = TextDetection(model_name=det, model_dir=str(MODELS_DIR / det), **extra)
            self.rec = TextRecognition(model_name=rec, model_dir=str(MODELS_DIR / rec), **extra)
        else:  # oneDNN lỗi PIR trên Windows (Paddle 3.3) -> tắt
            self.det = TextDetection(model_name=det, enable_mkldnn=False)
            self.rec = TextRecognition(model_name=rec, enable_mkldnn=False)
        self.engine = engine
        self.device = device
        if device == "gpu" and engine == "onnxruntime":
            prov = _session_providers(self.det)
            if "CUDAExecutionProvider" not in prov:  # onnxruntime lùi về CPU âm thầm khi thiếu DLL
                raise RuntimeError(f"device=gpu nhưng phiên det chạy {prov} — thiếu DLL CUDA 13/cuDNN 9 "
                                   "(xem log onnxruntime ở trên) hoặc gpu_lib_dirs sai")
        self.angle_det_side = angle_det_side
        self.det_blur = int(det_blur) | 1 if det_blur else 0

    def _det_input(self, img):
        return cv2.GaussianBlur(img, (self.det_blur, self.det_blur), 0) if self.det_blur > 1 else img

    det_fixed_side = 0   # >0: det chạy trên khung vuông cố định (OCV/GPU), tọa độ hộp quy về ảnh gốc

    def detect(self, img):
        S = self.det_fixed_side
        if not S:
            return list(next(iter(self.det.predict(self._det_input(img))))["dt_polys"])
        # cỡ đầu vào cố định -> GPU không phải lập kế hoạch cuDNN lại cho mỗi ảnh xoay có cỡ khác nhau
        h, w = img.shape[:2]
        s = S / max(h, w)
        small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        sq = cv2.copyMakeBorder(small, 0, S - small.shape[0], 0, S - small.shape[1], cv2.BORDER_CONSTANT,
                                value=(200, 200, 200))
        polys = next(iter(self.det.predict(self._det_input(sq))))["dt_polys"]
        return [np.asarray(p, np.float32) / s for p in polys]

    # ---------- góc dòng chữ ----------
    def estimate_angle(self, img, pre_rotations=(0, 90, 45, 135), early_deg=22.5):
        """Góc dòng chữ (độ, ngược chiều kim đồng hồ, trong [-90, 90)) hoặc None nếu không thấy dòng chữ.

        Dừng sớm khi một lần xoay trước đã cho chữ gần nằm ngang (|góc dư| <= early_deg, >= 2 hộp dài):
        bộ phát hiện đọc tốt nhất ở gần 0°, các góc xoay trước còn lại không cải thiện (đo: 2,5 lần
        thay vì 4 lần chạy det, góc trùng cách cũ trên 20/20 nắp)."""
        s = self.angle_det_side / max(img.shape[:2])
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        best = None
        for pre in pre_rotations:
            lb = _long_box_angles(self.detect(rotate_bound(small, pre)))
            tot = sum(L for _, L in lb)
            if lb and (best is None or tot > best[0]):
                a = np.array([x for x, _ in lb])
                w = np.array([L for _, L in lb])
                z = np.sum(w * np.exp(2j * np.radians(a)))
                resid = float(np.degrees(np.angle(z)) / 2)
                best = (tot, resid - pre)
                if early_deg and abs(resid) <= early_deg and len(lb) >= 2:
                    break
        if best is None:
            return None
        return (best[1] + 90) % 180 - 90

    # ---------- nhận dạng ----------
    def read(self, img):
        """-> list[(text, conf, poly 4x2, flipped=False)]."""
        polys = self.detect(img)
        crops, keep = [], []
        for p in polys:
            c = crop_poly(img, p)
            if c is not None:
                crops.append(c)
                keep.append(np.asarray(p))
        if not crops:
            return []
        out = []
        for r, p in zip(self.rec.predict(crops), keep):
            t = r["rec_text"]
            if t.strip():
                out.append((t, float(r["rec_score"]), p, False))
        return out
