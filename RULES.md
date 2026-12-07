# Quy định làm bài

Bài cá nhân. Vi phạm các mục đánh dấu **(0 điểm)** có thể bị 0 điểm cả bài.

## 1. Tệp được sửa

- Chỉ sửa các tệp trong cột "Tệp bạn sửa" ở [README.md](README.md), cộng `ACCEPTANCE.yaml`, `submission/` và các đầu ra do `run.py` / `evaluate.py` sinh ra.
- **(0 điểm)** Sửa tệp có trong `FROZEN.sha256`. Hash được kiểm khi chấm. Lỡ sửa thì lấy lại bằng `git checkout -- <tệp>`. Ba notebook trong `notebooks/` cũng nằm trong danh sách này: đừng lưu notebook vào repo (xem ô đầu mỗi notebook).
- Sau commit `CP4: lock protocol`, không sửa `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py`: SHA-256 của chúng đã được khóa trong `results/protocol.json`.
- Code trong `rlvr/` chỉ dùng thư viện chuẩn Python. Môi trường chấm chỉ có các gói trong `requirements.lock`, không có `numpy`.

## 2. Dùng AI

- Được dùng AI để đọc tài liệu, giải thích lỗi, gợi ý test.
- Phải khai báo công cụ AI đã dùng và dùng vào việc gì trong `submission/REFLECTION.md`.
- Bạn chịu trách nhiệm về mọi phần đã nộp và phải giải thích được khi giảng viên hỏi.

## 3. Hợp tác và sao chép

- Được thảo luận ý tưởng, khái niệm và cách gỡ lỗi với bạn cùng lớp.
- Không chép code, số liệu, completion hay báo cáo của người khác, kể cả khi đã sửa tên biến hoặc diễn đạt lại.
- Bài có phần code hoặc báo cáo trùng lặp đáng kể với bài khác sẽ được xử lý như gian lận, áp dụng cho người chép và người **chủ động** gửi code, số liệu hay báo cáo cho người khác.
- Fork public là bắt buộc để notebook Colab/Kaggle clone được. Nếu người khác tự chép từ fork public mà bạn không chủ động chia sẻ, bạn không bị xử lý. Lịch sử commit của bạn là bằng chứng bạn tự làm, nên commit sau mỗi checkpoint.

## 4. Test công khai và test ẩn

Test trong `tests/` là đặc tả công khai để bạn tự kiểm. Bộ chấm chính thức có thêm **test ẩn**: cùng đặc tả nhưng dữ liệu khác.

| Được phép | Không được phép **(0 điểm)** |
|---|---|
| Đọc test và fixture để hiểu hàm cần làm gì | Rẽ nhánh theo input của fixture, ví dụ `if text == "012": return 0.0` |
| Dùng các giá trị cấu hình mà đề và test quy định (`epsilon_high`, `num_generations`…) | Trả về cứng kết quả mong đợi của fixture, ví dụ trả thẳng `[0.1875, -0.25, 0.625]` |
| Viết code tổng quát rồi chạy test đến khi qua | Rẽ nhánh theo ID bài (`restock-0000`, `mock-heldout-0`…) hoặc theo tên tệp test |

Code qua test công khai nhờ hard-code sẽ trượt test ẩn. Nếu bị phát hiện thì bị xử lý như gian lận bộ chấm.

## 5. Số liệu và đánh giá

- **(0 điểm)** Bịa số liệu, log, raw completion hay nguồn run.
- **(0 điểm)** Train hoặc chọn threshold bằng held-out. Sửa threshold hay protocol sau khi đã chạy held-out.
- So các checkpoint bằng cùng revision, prompt và cách decode. Ghi mọi lần chạy dùng trong báo cáo.

## 6. API key và token

- **(0 điểm)** Commit API key hay token vào repo. Không commit `.env`.
- Bài này không cần key: mặc định `LLM_MODE=mock`.

## 7. Nộp muộn

- Hạn nộp mặc định: **23h59 ngày lab, giờ Việt Nam (GMT+7)**.
- Coach có thể gia hạn tối đa **48 giờ** và thông báo trên LMS. Ngoài thời gian gia hạn, bài nộp muộn không được chấm.
- Giảng viên chấm commit cuối cùng trước hạn. Commit sau hạn bị bỏ qua.

Cách nộp xem [SUBMISSION.md](SUBMISSION.md).
