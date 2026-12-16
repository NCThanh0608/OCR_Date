# OCR_Date — Kiểm tra NSX/HSD in phun trên nắp sản phẩm (thuần xử lý ảnh)

**OCV** (Optical Character Verification): cảm biến quang kích camera chụp khi nắp tới giữa khung, chương trình kiểm tra
nắp có in **đúng** chuỗi mong đợi hay không → **ĐẠT / LỖI** kèm lý do + ảnh bằng chứng.
**Chỉ dùng xử lý ảnh cổ điển (OpenCV/NumPy), không dùng mạng nơ-ron / AI**, chạy CPU.

Mẫu in trên nắp (máy in phun, font chấm):

```
NSX:220926 20:02      -> NSX 22/09/2026, giờ 20:02
HSD:220327 721        -> HSD 22/03/2027, mã lô 721
```

## Cài đặt

```
pip install opencv-python numpy pyyaml pillow
```

## Chạy

```
# 1) Dạy font 1 lần từ ảnh nắp ĐẠT có nội dung đã biết -> models/xla_font.npz
python tools/teach_font.py --images "anh/pass*.png" --nsx "220926 20:02" --hsd "220327 721"

# 2) Kiểm tra (nắp quay tùy ý -> tự dò góc 360°; nắp đã định hướng sẵn thì thêm --upright cho nhanh)
#    chuỗi mong đợi lấy từ máy in:
python ocv_run.py "anh/*.png" --expect-nsx "220926 20:02" --expect-hsd "220327 721"
#    hoặc tự sinh theo ca: NSX = ngày sản xuất, HSD = NSX + 6 tháng, giờ = --time ± 2 phút
python ocv_run.py "anh/*.png" --lot 721 --time now
python ocv_run.py "F:/AI_ML/_ocr_scratch/trigger/*.png" --lot 721 --time 20:02 --ref-date 2026-09-22 --eval
python ocv_run.py "F:/AI_ML/_ocr_scratch/upright/*.png" --upright --lot 721 --time 20:02 --ref-date 2026-09-22 --eval

# 3) Đánh giá không rò rỉ (leave-one-out: ảnh ĐẠT kiểm tra bằng font dạy từ các ảnh ĐẠT còn lại)
python tools/eval_xla_loo.py --dir F:/AI_ML/_ocr_scratch/upright                       # nắp đã định hướng
python tools/eval_xla_loo.py --dir F:/AI_ML/_ocr_scratch/upright --test-dir F:/AI_ML/_ocr_scratch/trigger --orient auto
                                                                                         # ảnh gốc, dò góc 360°
```

- Ảnh vào: mỗi lần kích 1 ảnh `<tên>.png`; chụp loạt thì thêm `<tên>_b1.png`, `<tên>_b2.png`… (ĐẠT nếu 1 ảnh qua).
- Vị trí nắp: `<tên>.lid.json` (`{"x","y","r"}`) cạnh ảnh, hoặc `ocv.lid: [x, y, r]` khi cảm biến cố định vị trí,
  hoặc tự tìm bằng Hough.
- Kết quả: `output_ocv/ocv_results.json` + ảnh `<tên>_PASS|FAIL.jpg`. `--eval`: tên bắt đầu bằng `pass` là ĐẠT.

### Giả lập ảnh cảm biến từ video mẫu

```
python tools/simulate_trigger.py --out F:/AI_ML/_ocr_scratch/trigger --burst 2     # khung có nắp gần tâm nhất
python tools/make_upright.py --src F:/AI_ML/_ocr_scratch/trigger --dst F:/AI_ML/_ocr_scratch/upright
python tools/extract_frames.py --videos "videos/*.mp4" --out frames --step 3       # khảo sát dữ liệu
```

Dạy font cần ảnh đã định hướng (chưa có font thì chưa phân biệt được chữ xuôi/ngược).
`make_upright.py` giả lập cơ cấu định hướng nắp trên băng tải: xoay mỗi ảnh theo góc chữ ghi sẵn trong
`data/upright_angles.json` (nhãn cố định của 20 ảnh mẫu) và ghi `<tên>.lid.json`.

## Phương pháp (`ocrdate/xla.py`)

0. **Dò góc chữ 360°** (`ocv.orient: auto`, bỏ qua khi `--upright`):
   - bản đồ mực (blackhat) của đĩa nắp thu về bán kính 160 px;
   - mỗi góc 0–180° bước 3°: xoay rồi chấm điểm "2 hàng chữ dài song song" = độ phủ ngang của 2 dải cao bằng chữ
     (0,105 r), cách nhau 1,15–1,9 lần chiều cao, **trừ** độ phủ 2 dải sát bên ngoài (chữ thật thì bên ngoài trống;
     vân lóa / viền nắp phủ cả hai bên) -> 3 đỉnh ứng viên, tinh chỉnh ±4° bằng độ sắc profile chiếu (bước 0,5°);
   - chữ xuôi hay ngược (a / a+180°) do **khớp font** quyết định: thử nhanh từng hướng (chỉ tỉ lệ từ tự tương quan),
     dừng khi ĐẠT hoặc điểm NCC trung bình ≥ 0,6 (hướng sai đo được ≤ 0,53), rồi kiểm tra đầy đủ ở hướng tốt nhất.
   - Chỉ dùng độ sắc profile / PCA thì sai ~1/4 số ảnh (nhầm hàng với cột ký tự, bị vân lóa kéo lệch).
1. **Tách 2 hàng**: ROI quanh tâm nắp → blackhat (giữ chấm mực tối nhỏ, bỏ nền giấy bạc) → profile theo hàng.
2. **Chuẩn hóa**: mỗi hàng về chiều cao chữ 32 px (2 lần: đo lại chiều cao thật bằng profile dọc).
3. **Dạy font** (`tools/teach_font.py`): trên ảnh ĐẠT, tách ký tự theo profile cột (phép đóng nối các chấm cùng
   ký tự), chỉ nhận hàng tách ra **đúng** số ký tự → chuẩn hóa ngang → trung bình thành template từng ký tự + khoảng khe
   (thường / sát `:` / khoảng trắng).
4. **Kiểm tra** — không tách ký tự: quy hoạch động đặt lần lượt template của chuỗi MONG ĐỢI dọc hàng
   (NCC `TM_CCOEFF_NORMED`, ràng buộc khe đã học). Máy in phun co giãn chữ theo tốc độ băng tải → tỉ lệ ngang ước lượng
   bằng tự tương quan profile cột, tinh ±5%. **LỖI** khi:
   - NCC một ký tự < `min_score` 0,6 (che/mờ/thiếu): `ký tự '0' (vị trí 7) mờ/thiếu/bị che, điểm 0.14`;
   - ký tự khác khớp tốt hơn tại chỗ đó (in sai số): `ký tự '2' giống '7' hơn (0.67 >= 0.66)`;
   - mực thừa ngoài các ký tự > `max_extra_ink` 8%; không tách được đúng 2 hàng; nội dung có ký tự font chưa dạy.

## Kết quả (20 ảnh giả lập từ 20 video có nắp, `--ref-date 2026-09-22`)

| Leave-one-out | Nắp đã định hướng (`--upright`) | Ảnh gốc, dò góc 360° |
|---|---|---|
| Đúng | **19/20**, FP **0**, FN 1 (pass10, mực mờ) | **19/20**, FP **0**, FN 1 (pass10) |
| Thời gian CPU / ảnh | TB ~70 ms, max ~140 ms | ĐẠT ~0,1–0,2 s, LỖI ~0,3–0,5 s |
| NCC thấp nhất của nắp ĐẠT | 0,83–0,91 |
| NCC thấp nhất của trường bị lỗi | ≤ 0,41 |

Dò góc: góc + chiều chọn ra khớp nhãn ở 18/19 ảnh có chữ (lệch ≤ ~1,5°); sai er20 (lóa nặng — vẫn LỖI đúng).
Mong đợi sai (NSX 23/09, lô 722/712/127, giờ 20:03/20:10) → LỖI cả 6 nắp ĐẠT, ở cả 2 chế độ.
Thời gian đo khi máy đang chạy ứng dụng khác, dao động ±50%.
Font trong `models/` dạy từ chính các ảnh mẫu nên `ocv_run.py --eval` trên các ảnh đó lạc quan; số liệu chuẩn là LOO.

## Chuỗi mong đợi và quy tắc ngày

- `today` = **ngày sản xuất**: múi giờ `Asia/Ho_Chi_Minh`, trước `shift_start_hour` tính là ngày hôm trước
  (`--ref-date` để chạy ảnh cũ; ảnh mẫu in NSX 22/09/2026).
- NSX mong đợi = `today`; HSD = NSX + `ocv.shelf_life_months` (6) tháng lịch; giờ = giờ in ± `time_window_min` (2) phút;
  mã lô từ máy in (`--lot`). Định dạng **DDMMYY**.
- Vì HSD sinh từ NSX hôm nay nên luôn `today ≤ HSD` (x = `hsd_grace_days` = 0, Luật ATTP 55/2010 Điều 10:
  cấm kinh doanh thực phẩm quá hạn — không có ân hạn). Hạn dùng 6 tháng suy ra từ mẫu, **cần xác nhận**.
- Ghi nhãn theo NĐ 43/2017/NĐ-CP (sửa đổi NĐ 111/2021): ngày-tháng-năm, viết tắt NSX, HSD. *Chưa đối chiếu văn bản gốc.*

## Hạn chế / việc tiếp theo

- **Font thiếu chữ số 4, 5, 8** (ảnh mẫu không có): nội dung chứa chúng bị LỖI "font chưa dạy" (an toàn) cho tới khi
  dạy thêm từ 1 nắp in thử có các chữ số đó.
- Dò góc giả định chữ cao ~0,105 r và 2 hàng — đổi cỡ chữ / bố cục in phải chỉnh `A_HC` trong `xla.py`.
  Nắp LỖI chậm hơn nắp ĐẠT (thử nhiều hướng); nếu dây chuyền định hướng được nắp thì dùng `--upright`.
- Mực quá mờ (pass10) bị loại nhầm; 20 ảnh, 1 mẫu in là quá ít để kết luận độ chính xác thực tế.
- Tham số phát hiện nắp (`detection`) và ROI khớp với camera/nắp hiện tại; đổi sản phẩm phải chỉnh lại.
