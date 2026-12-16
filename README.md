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

# 2) Kiểm tra — chuỗi mong đợi lấy từ máy in:
python ocv_run.py "anh/*.png" --expect-nsx "220926 20:02" --expect-hsd "220327 721"
#    hoặc tự sinh theo ca: NSX = ngày sản xuất, HSD = NSX + 6 tháng, giờ = --time ± 2 phút
python ocv_run.py "anh/*.png" --lot 721 --time now
python ocv_run.py "F:/AI_ML/_ocr_scratch/upright/*.png" --lot 721 --time 20:02 --ref-date 2026-09-22 --eval

# 3) Đánh giá không rò rỉ (leave-one-out: ảnh ĐẠT kiểm tra bằng font dạy từ các ảnh ĐẠT còn lại)
python tools/eval_xla_loo.py --dir F:/AI_ML/_ocr_scratch/upright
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

`make_upright.py` giả lập cơ cấu định hướng nắp trên băng tải: xoay mỗi ảnh theo góc chữ ghi sẵn trong
`data/upright_angles.json` (nhãn cố định của 20 ảnh mẫu) và ghi `<tên>.lid.json`.

## Phương pháp (`ocrdate/xla.py`)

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

| Leave-one-out | |
|---|---|
| Đúng | **19/20**, để lọt lỗi (FP) **0**, loại nhầm (FN) 1 (pass10, mực mờ) |
| Thời gian CPU | TB ~70 ms, max ~140 ms / nắp |
| NCC thấp nhất của nắp ĐẠT | 0,83–0,91 |
| NCC thấp nhất của trường bị lỗi | ≤ 0,41 |

Mong đợi sai (NSX 23/09, lô 722/712/127, giờ 20:03/20:10) → LỖI cả 6 nắp ĐẠT.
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
- Cần nắp **đã định hướng** (chữ ngang, đúng chiều) và biết vị trí nắp — chưa có bước dò góc bằng xử lý ảnh.
- Mực quá mờ (pass10) bị loại nhầm; 20 ảnh, 1 mẫu in là quá ít để kết luận độ chính xác thực tế.
- Tham số phát hiện nắp (`detection`) và ROI khớp với camera/nắp hiện tại; đổi sản phẩm phải chỉnh lại.
