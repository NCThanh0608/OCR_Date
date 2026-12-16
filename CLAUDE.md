# CLAUDE.md

Hướng dẫn cho Claude Code khi làm việc trong repo này. Tài liệu cho người dùng: [README.md](README.md).

## Dự án

OCR ngày in phun (font chấm) trên nắp sản phẩm từ video MP4 camera băng chuyền → mỗi nắp ĐẠT/LỖI kèm lý do.
Mẫu in: `NSX:DDMMYY HH:MM` / `HSD:DDMMYY LLL` (vd `NSX:220926 20:02`, `HSD:220327 721`).
Ngôn ngữ làm việc với người dùng: **tiếng Việt**.

## Lệnh thường dùng

```
python run.py "videos/*.mp4" --ref-date 2026-09-22 --eval -q     # đánh giá toàn bộ (~2 phút GPU, ~3,5 phút --device cpu)
python run.py videos/pass1.mp4 --ref-date 2026-09-22             # 1 video, log từng khung
python tools/redraw_evidence.py --results output/results.json --out output
python tools/simulate_trigger.py --out F:/AI_ML/_ocr_scratch/trigger --burst 2               # ảnh "cảm biến kích" từ video
python ocv_run.py "F:/AI_ML/_ocr_scratch/trigger/*.png" --lot 721 --time 20:02 --ref-date 2026-09-22 --eval -q   # OCV
```

PowerShell: đặt `$env:PYTHONWARNINGS="ignore"` và `2>$null`; glob phải để trong nháy (`"videos/*.mp4"`).
Kiểm tra chuẩn = `--eval`: hiện **21/21** đúng (FP 0, FN 0). Mọi thay đổi ở ocr/parse/pipeline phải chạy lại và
giữ FP = 0 (để lọt lỗi nguy hiểm hơn loại nhầm). Kiểm tra nhanh parser bằng `parse_row("NSX:220926 20:02", 0.9)`.

## Dữ liệu

- `videos/*.mp4` (21 file, giải nén từ `drive-download-20261216T013811Z-1-001.zip`). Nhãn trong tên:
  `pass*` = ĐẠT; `e*`, `er*`, `erro*`, `errro7`, `kcohsd` = LỖI; `e12` = băng chuyền trống (không có nắp).
- Mỗi video 1 nắp, ~12 khung có nắp. Video in NSX 22/09/2026 → luôn dùng `--ref-date 2026-09-22`.
- Dữ liệu AVI cũ và bộ đọc AVI raw đã bị xóa theo yêu cầu người dùng (16/12/2026).

## Cấu trúc

- `run.py` — CLI, `--eval`, ghi `output/results.json` (+ entry `track: null` cho video không có nắp).
- `ocrdate/video.py` — `cv2.VideoCapture`; `read_frame` đọc tuần tự (seek H.264 không chính xác).
- `ocrdate/lid.py` — Hough circle + lọc viền tối, tracker, `crop_lid(radius=1.0)`.
- `ocrdate/ocr.py` — `OCREngine` (device cpu/gpu): `TextDetection` + `TextRecognition` tự ghép (KHÔNG dùng pipeline `PaddleOCR`),
  `estimate_angle`, `rotate_bound`, `crop_poly`.
- `ocrdate/parse.py` — `group_rows` (ghép hộp thành hàng), `parse_row` (regex mẫu đầy đủ), `parse_lines`.
- `ocrdate/pipeline.py` — góc 1 lần/nắp, khung đầu thử a/a+180 rồi khóa, bỏ phiếu ngày + giờ/lô, gọi rules.
- `ocrdate/ocv.py` + `ocv_run.py` — **OCV** 1 ảnh/nắp (cảm biến quang): căn CTC cưỡng bức chuỗi mong đợi lên
  ma trận xác suất rec (ONNX chạy trực tiếp), p từng ký tự + kiểm tra chéo chuỗi argmax. Hiện 19/20, FP 0, 0,35–0,45 s GPU.
- `ocrdate/rules.py` — quy tắc ngày; `ocrdate/viz.py` — ảnh bằng chứng tiếng Việt (Pillow).
- `models/` — ONNX PP-OCRv6_medium det/rec (+ textline_ori không còn dùng).

## Quyết định kỹ thuật (đã đo, đừng đảo ngược khi chưa đo lại)

- **Pipeline `PaddleOCR` hỏng trên MP4**: vân giấy + nhiễu H.264 làm det ra hộp khổng lồ/rỗng. Tự ghép det+rec,
  **det chạy trên ảnh Gauss 7×7** (`det_blur`), rec đọc ảnh gốc. 14 khung khó: pipeline 4/28, không blur 1/28, blur 22/28.
  Chỉnh ngưỡng det (`thresh/box_thresh/unclip/limit_side_len`), median, bilateral, erode: không giúp.
- **Hướng chữ tùy ý**: thử 4 góc vuông không đủ (nhiều nắp chéo 45°). PCA và projection-profile trên chấm mực sai
  ~1/3 nắp. Cách đang dùng: det ở 4 góc xoay trước, góc trung bình hộp dài, **trừ** góc xoay trước, nắn bằng `-a`.
  Ảnh 512 px + dừng sớm khi |góc dư| ≤ 22,5° (0,8 s thay 3,3 s, góc trùng bản 736/4 lần trên 20/20 nắp).
- Không thấy chữ: ước lượng góc lại ở tối đa `max_angle_tries`=3 khung rồi LỖI ngay (đã bỏ thử mù 8 góc × 6 khung).
- **GPU**: `onnxruntime-gpu` 1.30 cần CUDA **13** + cuDNN 9 (DLL ở `F:/AI_ML/_gpu_libs`, `ocr.gpu_lib_dirs`). Thiếu DLL
  thì ORT lùi CPU âm thầm → `OCREngine` kiểm tra provider. `cudnn_conv_algo_search=HEURISTIC` (DEFAULT chậm 5×).
  Đệm ảnh det về cỡ cố định: không nhanh hơn, đổi kết quả → bỏ.
- **Bộ phân loại hướng dòng PP-LCNet lật sai** font chấm → bỏ; chiều 180° chọn ở khung đầu (thử cả hai).
- **`:` giữa giờ bắt buộc** (đọc ra `:` hoặc `1`): khi vết che rơi vào `0:`, OCR bịa `2002` (erro3 từng bị ĐẠT nhầm).
- Ngày fallback (khi giờ/lô hỏng) phải là 1 cụm 6 số liền — không nối chữ số qua khoảng trắng.

- **OCV**: `det_fixed_side` 736 (khung vuông cố định, tọa độ quy về ảnh gốc) chỉ bật trong OCV; chế độ video chưa đo lại.
  Sai chuỗi mong đợi (ngày/lô/giờ) phải LỖI cả 6 nắp pass — kiểm tra lại sau mỗi thay đổi ở `ocv.py`.
  `_EQUIV` chỉ cho nhầm chữ↔số; '§' = ':' sau nhãn (cho '1'); `_NORM` phải loại '§' (từng gây loại nhầm pass2/3).

- **OCV `--upright` + đường nhanh** (`verify_fast`): ROI quanh tâm nắp, profile mực tách 2 hàng, không det, ĐẠT ~30 ms GPU;
  LỖI -> kiểm tra lại bằng det (`fallback_det`). Ảnh giả lập: `tools/make_upright.py` (ghi `<tên>.lid.json`).
  ORT-gpu 1.30 lỗi CUDA với lô ≥2 ảnh rộng 1280 -> `_rec_probs` chạy từng ảnh khi W > 1120. `crop_lid` thu nhỏ trước khi tô
  mặt nạ (video vẫn 21/21).

- **Yêu cầu người dùng (16/12/2026): chỉ dùng XLA (xử lý ảnh), không AI.** Nhánh `ocv-xla`: `ocrdate/xla.py` +
  `ocv_run.py --method xla` — template font chấm (dạy bằng `tools/teach_font.py`) + quy hoạch động NCC, CPU ~70 ms,
  LOO 19/20 FP 0. Đánh giá chuẩn = `tools/eval_xla_loo.py` (font trong models/ dạy từ chính ảnh mẫu). Thiếu chữ số 4/5/8.
  Phần AI (PaddleOCR det/rec) còn ở chế độ video và `--method ai` — chưa bỏ, chờ người dùng quyết.

## Quy tắc nghiệp vụ (đừng đổi khi chưa hỏi người dùng)

- `hsd_grace_days` (x) = **0** (Luật ATTP 55/2010 Điều 10). NSX: `today − 1 ≤ NSX ≤ today`.
- `shelf_life_days` 181 ± 3 suy ra từ mẫu — **chưa được người dùng xác nhận**.
- Định dạng **DDMMYY**. Thiếu nhãn/chữ số/giờ/mã lô → LỖI. Cần ≥ 2 khung đồng ý.

## Bẫy môi trường (Windows, Python 3.13)

- Ổ C gần đầy: tải/cài gói lớn đặt `TMP`/`TEMP` sang F, `--no-cache-dir`, `--target F:/...`.
- PaddleOCR cài kèm `opencv-contrib-python` 4.10 đè OpenCV 5.1; MP4 đọc bình thường.
- Engine `paddle`: Paddle 3.3 + oneDNN lỗi PIR → `enable_mkldnn=False`.
- `paddle2onnx` không chạy trên Windows; chuyển ONNX trong WSL Ubuntu venv `~/p2o`, gọi `wsl` qua Bash tool:
  `wsl -e bash -lc 'cd /mnt/f/AI_ML/Prj/OCR_Date && ~/p2o/bin/python tools/export_onnx.py --src /mnt/c/Users/THANH/.paddlex/official_models --dst models'`
- `cv2.putText` không vẽ tiếng Việt → `ocrdate/viz.py`. Mạng tải gói rất chậm → cài nền, có `--timeout`.

## Việc còn mở

- Cần dữ liệu lớn hơn (nhiều nắp/video, nhiều ngày in, mực nhạt/nhòe) để đo độ chính xác thật.
- Tốc độ GPU 2–8 s/nắp (cả bộ 114 s), CPU 4–13 s (210 s). GPU còn chậm do cuDNN lập kế hoạch lại mỗi cỡ ảnh mới.
- Chưa có bộ phát hiện "vết che" riêng; phần trích NĐ 43/2017 & 111/2021 chưa đối chiếu văn bản gốc.
