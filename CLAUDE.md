# CLAUDE.md

Hướng dẫn cho Claude Code khi làm việc trong repo này. Tài liệu cho người dùng: [README.md](README.md).

## Dự án

OCV ngày in phun (font chấm) trên nắp sản phẩm: cảm biến quang kích chụp 1 ảnh/nắp → kiểm tra in đúng chuỗi mong đợi
→ ĐẠT/LỖI kèm lý do. Mẫu in: `NSX:DDMMYY HH:MM` / `HSD:DDMMYY LLL` (vd `NSX:220926 20:02`, `HSD:220327 721`).
Ngôn ngữ làm việc với người dùng: **tiếng Việt**.

**Yêu cầu người dùng (16/12/2026): chỉ dùng XLA (xử lý ảnh cổ điển), KHÔNG AI/mạng nơ-ron.** Toàn bộ phần AI
(PaddleOCR det/rec ONNX, chế độ video `run.py`/`pipeline.py`, OCV căn CTC `ocv.py`) đã bị xóa — còn trong lịch sử git
(commit `aba69f2` trở về trước) nếu cần tham khảo. Đừng thêm lại mô hình học sâu.

## Lệnh thường dùng

```
python tools/eval_xla_loo.py --dir F:/AI_ML/_ocr_scratch/upright                     # đánh giá chuẩn (LOO), nắp xoay sẵn
python tools/eval_xla_loo.py --dir F:/AI_ML/_ocr_scratch/upright --test-dir F:/AI_ML/_ocr_scratch/trigger --orient auto
python ocv_run.py "F:/AI_ML/_ocr_scratch/trigger/*.png" --lot 721 --time 20:02 --ref-date 2026-09-22 --eval -q   # dò góc
python ocv_run.py "F:/AI_ML/_ocr_scratch/upright/*.png" --upright --lot 721 --time 20:02 --ref-date 2026-09-22 --eval -q
python tools/teach_font.py --images "F:/AI_ML/_ocr_scratch/upright/pass*.png" --nsx "220926 20:02" --hsd "220327 721"
python tools/simulate_trigger.py --out F:/AI_ML/_ocr_scratch/trigger --burst 2       # ảnh "cảm biến kích" từ video
python tools/make_upright.py --src F:/AI_ML/_ocr_scratch/trigger --dst F:/AI_ML/_ocr_scratch/upright
```

Bash trên Windows: đặt `PYTHONIOENCODING=utf-8` (in tiếng Việt qua pipe), `PYTHONWARNINGS=ignore`; glob để trong nháy.
Kiểm tra chuẩn = LOO: hiện **19/20** (FP 0, FN 1 = pass10 mực mờ) ở cả 2 chế độ; upright ~70 ms, dò góc ĐẠT ~0,15 s /
LỖI ~0,4 s CPU. Mọi thay đổi ở `xla.py` phải chạy lại,
giữ FP = 0 (để lọt lỗi nguy hiểm hơn loại nhầm), và thử chuỗi mong đợi sai (lô 722, giờ 20:03, NSX 230926…) phải LỖI
cả 6 nắp pass.

## Dữ liệu

- `videos/*.mp4` (21 file, không đưa lên git). Nhãn trong tên: `pass*` = ĐẠT; `e*`, `er*`, `erro*`, `errro7`, `kcohsd`
  = LỖI; `e12` = băng chuyền trống. Mỗi video 1 nắp. Video in NSX 22/09/2026 → luôn dùng `--ref-date 2026-09-22`.
- Ảnh kích giả lập ở `F:/AI_ML/_ocr_scratch/trigger` (2 ảnh/nắp), đã xoay ở `.../upright` (+ `.lid.json`).
- `data/upright_angles.json`: góc chữ cố định của 20 ảnh mẫu (nhãn giả lập cơ cấu định hướng; trước đây đo bằng AI,
  giờ chỉ là dữ liệu tĩnh).

## Cấu trúc

- `ocv_run.py` — CLI OCV, `--eval`, chụp loạt `_b<k>`, đọc `<tên>.lid.json`.
- `ocrdate/xla.py` — `text_angles` + `rotate_lid` (dò góc 360°), `find_text_rows` (blackhat + profile), `ink_map` (chuẩn hóa cao 32 px), `teach`/`Font`,
  `estimate_scale` (tự tương quan), `match_row` (DP + NCC), `XlaVerifier`.
- `ocrdate/expect.py` — chuỗi mong đợi (`expected_strings`, `add_months`, `time_window`), `verify_burst`.
- `ocrdate/lid.py` — Hough circle + lọc viền tối. `ocrdate/rules.py` — `production_day`. `ocrdate/viz.py` — ảnh bằng
  chứng tiếng Việt (Pillow). `ocrdate/video.py` — đọc MP4 (chỉ cho tools giả lập).
- `models/xla_font.npz` — font dạy từ 6 ảnh pass: `0 1 2 3 6 7 9 : D H N S X`, **thiếu 4/5/8**.

## Quyết định kỹ thuật (đã đo, đừng đảo ngược khi chưa đo lại)

- Dò góc (`orient: auto`): độ phủ 2 dải trừ dải bên ngoài (bước 3°, 3 ứng viên) -> tinh bằng độ sắc profile ->
  chiều a/a+180 do khớp font. Chỉ độ sắc profile/PCA: sai ~1/4 (nhầm cột, vân lóa). Thử nhanh mỗi hướng với
  `match_row(search=False)` (dò tỉ lệ đầy đủ ở hướng sai tốn ~60% thời gian), dừng khi điểm TB >= 0,6 (hướng sai
  <= 0,53), kiểm tra đầy đủ ở hướng tốt nhất. Dạy font vẫn cần ảnh đã định hướng.
- Kiểm tra KHÔNG tách ký tự (chấm rời, dính nhau); chỉ lúc dạy mới tách, và chỉ nhận hàng tách đúng số ký tự.
- Chữ in phun giãn ngang theo tốc độ băng tải → chuẩn hóa ngang + ước lượng tỉ lệ (tự tương quan, lùi về dò 0,7–1,4).
- Chuẩn hóa chiều cao 2 lần (lần 1 theo cao ước lượng của hàng, lần 2 theo profile dọc thật).
- Ứng viên chứa ký tự chưa dạy bị bỏ qua (từng chọn nhầm `20:04`); khe theo loại (char/colon/space) — từng có bug gộp.
- Hàng cắt nới ngang 2,5×h (pass2 từng bị mặt nạ đĩa cắt ký tự cuối).
- `make_upright`: đệm xám hằng (BORDER_REPLICATE làm Hough lạc nắp er20/erro1); xoay cả khung quanh tâm nắp.

## Quy tắc nghiệp vụ (đừng đổi khi chưa hỏi người dùng)

- `hsd_grace_days` (x) = **0** (Luật ATTP 55/2010 Điều 10). NSX mong đợi = ngày sản xuất (`shift_start_hour`).
- HSD = NSX + 6 tháng lịch (`ocv.shelf_life_months`) — suy ra từ mẫu, **chưa được người dùng xác nhận**.
- Định dạng **DDMMYY**. Giờ chấp nhận ± 2 phút. Thiếu nhãn/chữ số/giờ/mã lô → LỖI.

## Bẫy môi trường (Windows, Python 3.13)

- Ổ C gần đầy: tải/cài gói lớn đặt `TMP`/`TEMP` sang F, `--no-cache-dir`.
- `cv2.putText` không vẽ tiếng Việt → `ocrdate/viz.py`. `cv2.imwrite` với đường dẫn có dấu: dùng `imencode` + ghi bytes.

## Việc còn mở

- Dạy thêm chữ số 4/5/8 (cần ảnh nắp in thử có các số đó).
- Dò góc: chậm với nắp LỖI (~0,4 s/ảnh); chưa thử ảnh trải phẳng toạ độ cực; `A_HC` (cỡ chữ/bán kính) đang cố định.
- Cần dữ liệu lớn hơn (nhiều nắp, nhiều ngày in, mực nhạt/nhòe) để đo độ chính xác thật; pass10 (mực mờ) bị loại nhầm.
- Phần trích NĐ 43/2017 & 111/2021 chưa đối chiếu văn bản gốc.
