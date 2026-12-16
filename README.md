# OCR_Date — Kiểm tra NSX/HSD trên nắp sản phẩm từ video camera

Đầu vào: video MP4 (H.264, 2592×1944, 14–15 fps) từ camera quay băng chuyền từ trên xuống, mỗi video thường 1 nắp.
Đầu ra: mỗi nắp → **ĐẠT / LỖI** kèm lý do, ảnh bằng chứng (đã nắn chữ ngang) và `output/results.json`.

Mẫu in trên nắp (máy in phun, font chấm):

```
NSX:220926 20:02      -> NSX 22/09/2026, giờ 20:02
HSD:220327 721        -> HSD 22/03/2027, mã lô 721
```

## Cài đặt

```
pip install opencv-python paddlepaddle paddleocr pyyaml pillow onnxruntime-gpu
```

Mô hình ONNX đã có sẵn trong `models/` (PP-OCRv6_medium_det, PP-OCRv6_medium_rec). Engine mặc định `onnxruntime`.

**GPU (mặc định `ocr.device: gpu`).** `onnxruntime-gpu` 1.30 cần **CUDA 13** + cuDNN 9 (không phải CUDA 12; driver ≥ 580).
Ổ C gần đầy nên DLL được cài ra ổ F bằng `--target`, `config.yaml → ocr.gpu_lib_dirs` trỏ tới đó:

```
pip install --no-deps --target F:/AI_ML/_gpu_libs nvidia-cuda-runtime==13.* nvidia-cublas==13.* nvidia-cufft==12.* nvidia-cudnn-cu13==9.*
```

Thiếu DLL thì onnxruntime **âm thầm** chạy CPU; `OCREngine` kiểm tra provider và báo lỗi ngay.
Máy không có GPU: `--device cpu` (gói `onnxruntime-gpu` vẫn chạy CPU được) hoặc đặt `device: cpu`.

## Chạy

```
python run.py "videos/*.mp4"                                  # ngày sản xuất = hôm nay
python run.py "videos/*.mp4" --ref-date 2026-09-22 --eval     # video mẫu in NSX 22/09/2026, so với nhãn tên file
python run.py videos/pass1.mp4 --ref-date 2026-09-22          # 1 video, in chi tiết từng khung
python run.py "videos/*.mp4" -q                               # không in từng khung OCR
python run.py "videos/*.mp4" --device cpu                     # ép chạy CPU
python tools/extract_frames.py --videos "videos/*.mp4" --out frames --step 3
python tools/redraw_evidence.py --results output/results.json --out output   # vẽ lại ảnh, không OCR lại
```

`--eval` coi video có tên bắt đầu bằng `pass` là ĐẠT, còn lại là LỖI (đổi bằng `--pass-pattern`).
Một video ĐẠT khi có ít nhất 1 nắp và mọi nắp đều ĐẠT; video không có nắp → LỖI "không phát hiện sản phẩm".

## Chế độ OCV — 1 ảnh/nắp do cảm biến quang kích chụp (`ocv_run.py`)

Khi dây chuyền có cảm biến quang (chụp khi nắp ở giữa) và biết trước nội dung máy in phải in, dùng **OCV**
(kiểm tra) thay cho OCR (đọc mù):

```
python ocv_run.py "anh/*.png" --expect-nsx "220926 20:02" --expect-hsd "220327 721"   # chuỗi lấy từ máy in
python ocv_run.py "anh/*.png" --lot 721 --time now                                    # tự sinh theo ca sản xuất
python tools/simulate_trigger.py --out F:/AI_ML/_ocr_scratch/trigger --burst 2        # giả lập ảnh kích từ video
python ocv_run.py "F:/AI_ML/_ocr_scratch/trigger/*.png" --lot 721 --time 20:02 --ref-date 2026-09-22 --eval
```

Tự sinh: NSX = ngày sản xuất, HSD = NSX + `ocv.shelf_life_months` (6) tháng lịch, giờ = `--time` ± `time_window_min` (2) phút.
Chụp loạt: `<tên>.png`, `<tên>_b1.png`… → ĐẠT nếu 1 ảnh qua hết kiểm tra (lỗi in cố định trên nắp; lóa/nhòe thì thay đổi).

**Cách kiểm tra** (`ocrdate/ocv.py`): nắp → góc chữ → det (khung vuông cố định 736) → gom hàng, cắt 2 phương án
(sát hộp / nới ngang 4× chiều cao chữ để lấy cụm mực nhạt det bỏ sót) → rec ONNX trả **ma trận xác suất CTC** →
**căn cưỡng bức** (Viterbi) chuỗi mong đợi → xác suất TỪNG ký tự. LỖI khi:
- một ký tự mong đợi có p < `min_char_prob` (0,5) → báo đúng ký tự, vị trí (vd `ký tự ':' vị trí 13 … p=0.00`);
- chuỗi đọc tham lam (sau chuẩn hóa nhầm chữ↔số của font chấm) không chứa đúng chuỗi mong đợi hoặc **thừa** ký tự.
Nhầm số↔số (0↔8, 2↔7) vẫn LỖI; `:` sau nhãn được phép đọc thành `1`, `:` giữa giờ thì không.

Kết quả trên 20 ảnh giả lập (khung nắp gần tâm nhất của mỗi video; e12 không có nắp → cảm biến không kích):

| | 1 ảnh/lần kích | chụp loạt 2 ảnh |
|---|---|---|
| Đúng | 19/20, **FP 0**, FN 1 (pass10) | 19/20, FP 0, FN 1 |
| Thời gian GPU (TB / trung vị / max) | **0,43 / 0,38 / 1,3 s** | 0,65 / 0,58 / 1,9 s |
| Thời gian CPU (TB) | ~2,2 s | — |

- Chuỗi mong đợi sai (NSX 23/09, lô 722, giờ 20:10) → cả 6 nắp ĐẠT đều bị LỖI: OCV không chấp nhận "đọc gần đúng".
- pass10: mực rất nhạt (chữ `H`, dấu `:` giờ gần mất, p 0,24–0,36). Chế độ video nhiều khung vẫn ĐẠT nhờ bỏ phiếu;
  OCV 1 ảnh coi là in mờ. Tăng tương phản CLAHE (`ocv.clahe`) không cứu được → cần cải thiện chiếu sáng/mực.
- Đã đo: căn CTC 1 lần det cho cả a/a+180 (xoay ảnh hàng), ghép lô rec đệm bội số 320 px, det khung cố định 736:
  GPU 1,3 → 0,35 s/ảnh, kết quả không đổi.

### Nắp đã định hướng sẵn (`--upright`) + đường nhanh

Khi cơ cấu băng tải xoay nắp về cùng hướng chữ và cảm biến cố định vị trí nắp (`ocv.lid: [x, y, r]`):
bỏ Hough, bỏ dò góc, bỏ thử 180°, **bỏ det** — cắt ROI quanh tâm nắp, tách 2 hàng bằng profile mực (blackhat),
rec 1 lô 2 hàng (hàng trên = NSX, dưới = HSD), đọc tham lam chọn trước 1 ứng viên giờ rồi mới căn CTC.
Đường nhanh ra LỖI → kiểm tra lại bằng det (`fallback_det`) để không loại nhầm vì cắt hàng hụt.

```
python tools/make_upright.py --results <out>/ocv_results.json --src <ảnh kích> --dst <ra>   # giả lập + <tên>.lid.json
python ocv_run.py "<ra>/*.png" --upright --lot 721 --time 20:02 --ref-date 2026-09-22 --eval
```

| GPU RTX 4050, 20 ảnh | Dò góc + det | `--upright` (det) | `--upright` + đường nhanh |
|---|---|---|---|
| Nắp ĐẠT | ~0,4–0,6 s | ~0,27 s | **~30–35 ms** (~100 ms nếu GPU vừa rảnh > 1 s) |
| Nắp LỖI | ~0,4–0,6 s | ~0,27 s | ~0,3 s (đường nhanh + kiểm tra lại bằng det) |
| Kết quả | 19/20, FP 0 | 19/20, FP 0 | 19/20, FP 0; sai ngày/lô/giờ mong đợi → LỖI cả 6 nắp |

Đường nhanh 30 ms = tách hàng ~5 ms + rec ~20 ms + căn CTC ~5 ms. Giả lập: `make_upright.py` xoay cả khung
quanh tâm nắp (đệm xám; `BORDER_REPLICATE` tạo vệt sọc làm Hough lệch, xoay riêng đĩa nắp thì lệch do tâm Hough sai vài %).
Lưu ý GPU laptop hạ xung sau ~1 s rảnh → lần kế ~100 ms; nắp đến < 1 s/nắp thì không ảnh hưởng.
onnxruntime-gpu 1.30 lỗi "CUDA illegal memory access" với lô ≥ 2 ảnh rộng 1280 → rộng > 1120 chạy từng ảnh.

### OCV thuần xử lý ảnh — không dùng AI (`--method xla`)

`ocrdate/xla.py`, không có mạng nơ-ron nào (chỉ OpenCV/NumPy), chạy CPU. Cần nắp đã định hướng + biết vị trí nắp.

1. **Tách 2 hàng**: ROI quanh tâm nắp → blackhat (giữ chấm mực nhỏ, bỏ nền giấy bạc) → profile theo hàng.
2. **Chuẩn hóa**: mỗi hàng về chiều cao chữ 32 px (2 lần: đo lại chiều cao thật bằng profile dọc).
3. **Dạy font** (`tools/teach_font.py`, 1 lần): trên ảnh ĐẠT có nội dung đã biết, tách ký tự theo profile cột
   (phép đóng nối các chấm cùng ký tự), chỉ nhận hàng tách ra **đúng** số ký tự → chuẩn hóa ngang → trung bình
   thành template từng ký tự + khoảng khe (thường / sát `:` / khoảng trắng) → `models/xla_font.npz`.
4. **Kiểm tra** — không tách ký tự: quy hoạch động đặt lần lượt template của chuỗi MONG ĐỢI dọc hàng
   (NCC `TM_CCOEFF_NORMED`, ràng buộc khe đã học). Máy in phun co giãn chữ theo tốc độ băng tải → tỉ lệ ngang
   ước lượng bằng tự tương quan profile cột, tinh ±5%. LỖI khi: NCC một ký tự < 0,6 (che/mờ/thiếu); ký tự khác khớp
   tốt hơn tại chỗ đó (in sai số); mực thừa ngoài các ký tự > 8%.

```
python tools/teach_font.py --images "F:/AI_ML/_ocr_scratch/upright/pass*.png" --nsx "220926 20:02" --hsd "220327 721"
python ocv_run.py "F:/AI_ML/_ocr_scratch/upright/*.png" --method xla --lot 721 --time 20:02 --ref-date 2026-09-22 --eval
python tools/eval_xla_loo.py --dir F:/AI_ML/_ocr_scratch/upright        # đánh giá không rò rỉ (leave-one-out)
```

Kết quả **leave-one-out** (ảnh ĐẠT kiểm tra bằng font dạy từ 5 ảnh ĐẠT còn lại), 20 ảnh, CPU:

| | XLA (không AI) | AI đường nhanh (GPU) |
|---|---|---|
| Đúng | 19/20, **FP 0**, FN 1 (pass10) | 19/20, FP 0, FN 1 (pass10) |
| Thời gian | **TB ~70 ms, max ~140 ms (CPU)** | ĐẠT ~30 ms, LỖI ~0,3 s (GPU) |
| NCC thấp nhất của nắp ĐẠT | 0,83–0,91 | — |
| NCC thấp nhất của trường bị lỗi | ≤ 0,41 | — |

- Mong đợi sai (NSX 23/09, lô 722/712/127, giờ 20:03/20:10) → LỖI cả 6 nắp ĐẠT.
- Lý do cụ thể: `ký tự '0' (vị trí 7) mờ/thiếu/bị che, điểm 0.14`, `ký tự '2' giống '7' hơn (0.67 >= 0.66)`.
- **Hạn chế**: font chỉ có các ký tự xuất hiện trong ảnh dạy (`0 1 2 3 6 7 9 : D H N S X`) — **thiếu 4, 5, 8**:
  nội dung chứa chúng bị LỖI "font chưa dạy" (an toàn) cho tới khi dạy thêm từ 1 nắp in thử có các chữ số đó.
  Font trong `models/` dạy từ chính các ảnh mẫu → `ocv_run.py` trên các ảnh đó lạc quan; số liệu chuẩn là LOO.
- Chưa có bước xoay thuần XLA cho nắp chưa định hướng (PCA/projection từng sai ~1/3 nắp).

## Kết quả trên bộ mẫu (21 video, `--ref-date 2026-09-22`)

**21/21 đúng** — 6/6 ĐẠT đúng, 15/15 LỖI đúng, 0 để lọt lỗi, 0 loại nhầm (cả GPU và CPU).

Thời gian (Ryzen 7 7435HS / RTX 4050 Laptop, đo 16/12/2026):

| | Trước tối ưu (CPU) | CPU | GPU |
|---|---|---|---|
| Cả bộ 21 video (`--eval -q`, gồm nạp mô hình) | 364 s | 210 s | **114 s** |
| Nắp ĐẠT, trung bình (min–max) | 8,6 s (6,1–11,8) | 6,7 s (4,2–10,0) | **2,9 s** (1,9–3,9) |
| Nắp LỖI, trung bình (max) | ~11,5 s (54 s) | 8,3 s (13,2 s) | **4,7 s** (7,5 s) |
| Ước lượng góc / 1 nắp | 3,3 s | 0,8 s | 0,7 s |
| 1 lần OCR ảnh nắp | 1,2 s | 1,3 s | 0,6 s (0,14 s khi cùng cỡ ảnh) |

Ngoài ra mỗi khung tốn ~25 ms giải mã + 10 ms tìm nắp; nạp mô hình 10 s (1 lần). Nắp LỖI chậm hơn vì phải đọc hết
6 khung mới kết luận không đủ phiếu. GPU chưa đạt tốc độ tối đa: mỗi ảnh xoay có cỡ khác nhau, cuDNN lập kế hoạch lại
(~0,3–1 s); thử đệm ảnh về vài cỡ cố định không giúp và làm đổi kết quả phát hiện → không dùng.

| Nhóm | Video | Lý do LỖI hệ thống đưa ra |
|---|---|---|
| ĐẠT | pass1, 2, 3, 4, 5, 10 | — |
| Vết che chữ số NSX | er21, e9, e10, e11 | NSX không đủ 6 chữ số |
| Vết che chữ số HSD | e8, erro6, errro7 | HSD không đủ 6 chữ số |
| Vết che giờ `20:02` | erro3, erro4, erro5 | thiếu giờ sản xuất (hoặc mất cả nhãn) |
| Vết che chữ cái nhãn | erro1, erro2 | không thấy nhãn NSX/HSD |
| Mờ / không có mã | er20, kcohsd | không thấy nhãn / không đọc được |
| Không có nắp | e12 (băng chuyền trống) | không phát hiện sản phẩm |

## Quy trình

1. **Đọc khung** (`ocrdate/video.py`): OpenCV `VideoCapture`.
2. **Tìm nắp** (`ocrdate/lid.py`): Hough circle trên ảnh thu nhỏ, chỉ nhận vòng có **viền tối**
   (lọc vệt lóa băng chuyền). Gom khung liên tiếp thành track; chỉ OCR khi nắp gần trọn trong khung.
3. **Góc chữ** (`OCREngine.estimate_angle`): chữ in theo hướng bất kỳ. Chạy bộ phát hiện chữ trên ảnh nắp 512 px xoay trước
   0/90/45/135°, chọn lần có nhiều hộp dòng dài nhất, lấy góc trung bình các hộp; **dừng sớm** khi một lần xoay đã cho
   chữ gần ngang (|góc dư| ≤ 22,5°) — trung bình 2,5 thay vì 4 lần det, góc trùng bản 736 px/4 lần trên 20/20 nắp.
   Nếu khung gần tâm nhất không thấy dòng chữ (hoặc đọc không ra trường nào) thì ước lượng lại ở khung kế tiếp, tối đa
   `max_angle_tries` = 3 khung; không khung nào thấy chữ → LỖI "Không phát hiện dòng chữ in nào trên nắp"
   (trước đây thử mù 8 góc × 6 khung, 35–54 s/nắp).
4. **Chiều đọc**: góc chỉ đúng modulo 180° → khung đầu thử cả `a` và `a+180°`, khóa chiều đọc tốt hơn.
5. **OCR** (`ocrdate/ocr.py`): bộ phát hiện chạy trên ảnh **làm mờ Gauss 7×7**, bộ nhận dạng đọc dòng cắt từ ảnh gốc.
6. **Tách trường** (`ocrdate/parse.py`): ghép hộp chữ thành hàng theo tọa độ, khớp đúng mẫu
   `NSX:DDMMYY HH:MM` / `HSD:DDMMYY LLL`; chịu nhầm N→W, S→5, I→1, `:`→`1`. Dấu `:` giữa giờ là bắt buộc.
7. **Bỏ phiếu** (`ocrdate/pipeline.py`): ≥ 2 khung phải đọc cùng ngày và cùng giờ/mã lô; dừng sớm khi đủ.
8. **Quy tắc** (`ocrdate/rules.py`) → ĐẠT/LỖI.

### Vì sao không dùng thẳng pipeline `PaddleOCR`

Trên MP4 (H.264), vân giấy bạc + nhiễu nén làm bộ phát hiện kích hoạt cả mặt nắp → trả hộp khổng lồ hoặc không có hộp.
Đo trên 14 khung khó: pipeline PaddleOCR đọc đủ 4/28 trường; tự ghép det+rec không làm mờ 1/28; **làm mờ cho det 22/28**.
Bộ phân loại hướng dòng (PP-LCNet textline_ori) lật sai nhiều với font chấm → bỏ, xử lý 180° ở mức cả ảnh.

## Quy tắc ĐẠT

| # | Điều kiện | Tham số (`config.yaml`) |
|---|---|---|
| 1 | Đọc đủ nhãn + ngày 6 số + giờ `HH:MM` (NSX) + mã lô 3 số (HSD), ≥ 2 khung đồng ý | `require_time`, `require_lot`, `min_frames_agree` |
| 2 | HSD > NSX | — |
| 3 | `today − 1 ≤ NSX ≤ today` | `nsx_tolerance_before_days=1`, `nsx_tolerance_after_days=0` |
| 4 | `today ≤ HSD + x` | `hsd_grace_days` (**x = 0**) |
| 5 | `HSD − NSX` khớp hạn dùng SKU ± dung sai | `shelf_life_days=181`, `shelf_life_tolerance_days=3` |

`today` là **ngày sản xuất**: múi giờ `Asia/Ho_Chi_Minh`, trước `shift_start_hour` tính là ngày hôm trước.
Video mẫu in NSX 22/09/2026 nên phải chạy với `--ref-date 2026-09-22`; chạy với ngày thật thì mọi nắp sẽ LỖI theo quy tắc 3.

### Vì sao x = 0

- Luật An toàn thực phẩm 55/2010/QH12, Điều 10: cấm sản xuất, kinh doanh thực phẩm quá thời hạn sử dụng — không có ân hạn.
- EU 1169/2011 (Điều 24) và Codex CXS 1-1985 cũng không có ân hạn sau "use by".
- Trên dây chuyền, hàng vừa in luôn có `today ≤ HSD`; x > 0 chỉ che lỗi in sai.

Dung sai cần đặt ở **NSX** (ca đêm qua 0h, lệch đồng hồ máy in): mặc định 1 ngày. Con số này là đề xuất kỹ thuật.
Kiểm tra mạnh nhất là **so khớp hạn dùng SKU** (quy tắc 5). `shelf_life_days=181` suy ra từ mẫu, **cần xác nhận**.

Quy định ghi nhãn (NĐ 43/2017/NĐ-CP, sửa đổi bởi NĐ 111/2021/NĐ-CP): ngày theo thứ tự ngày-tháng-năm, viết tắt NSX, HSD/HD.
*Phần trích nghị định chưa đối chiếu được với văn bản gốc.*

## Engine và mô hình

| Engine | Ghi chú |
|---|---|
| `onnxruntime` (mặc định) | `models/*/inference.onnx`; `device: gpu` (CUDA, `cudnn_conv_algo_search=HEURISTIC`) hoặc `cpu` |
| `paddle` | chậm ~6×; Paddle 3.3 trên Windows phải tắt oneDNN (lỗi `ConvertPirAttribute2RuntimeAttribute`) |

Tạo lại ONNX khi đổi mô hình: `paddle2onnx` bản Windows không chạy với Paddle chính thức (thiếu export `pir::`),
nên chuyển trong WSL/Linux:

```
# WSL Ubuntu: venv có paddlepaddle==3.3.1 paddle2onnx==2.1.0 onnx packaging setuptools
cd /mnt/f/AI_ML/Prj/OCR_Date
~/p2o/bin/python tools/export_onnx.py --src /mnt/c/Users/<user>/.paddlex/official_models --dst models
```

## Hạn chế / việc tiếp theo

- 21 video, mỗi video 1 nắp, cùng một mẫu in → kết quả 21/21 chưa đủ để kết luận độ chính xác thực tế.
  Cần thêm video nhiều nắp liên tiếp, nhiều ngày in, nhiều kiểu lỗi (mực nhạt, nhòe, in lệch).
- Tham số phát hiện nắp (bán kính, ngưỡng viền) đang khớp với camera/nắp hiện tại; đổi sản phẩm phải chỉnh lại.
- Tốc độ GPU 2–8 s/nắp (CPU 4–13 s): đủ cho băng chuyền chậm. Hướng tiếp: cố định cỡ ảnh det/rec để cuDNN không
  lập kế hoạch lại (TensorRT với profile cỡ cố định), giảm `max_frames_per_lid`, chạy OCR song song với giải mã video.
- Chưa có phát hiện riêng cho "vết che" — hiện dựa vào việc OCR không đọc ra đủ mẫu. Lỗi nguy hiểm nhất là OCR bịa ký tự
  bị che (đã gặp ở erro3: đọc `2002` thay vì `2■02`) → giữ mẫu khớp chặt và yêu cầu ≥ 2 khung đồng ý.
