# Nộp bài

**Bài cá nhân.** Mỗi cá nhân tự làm trên fork của mình và tự nộp link.

## 1. Đặt tên repo nộp

1. Fork repo này về tài khoản GitHub của bạn, để **public**.
2. Đổi tên fork (GitHub → Settings → General → Repository name) theo mẫu:

   ```
   K5-<L3A|L3B>-Track3-Day22-HoTen-MSSV-PostTrainingRL
   ```

   - `<L3A|L3B>`: lớp của bạn, chọn `L3A` hoặc `L3B`.
   - `HoTen`: họ tên viết liền, không dấu, không khoảng trắng, mỗi từ viết hoa chữ cái đầu.
   - `MSSV`: mã số học viên.
   - Các phần ngăn cách bằng dấu `-`.

## 2. Nơi nộp và hạn nộp

- **Mỗi cá nhân tự nộp link repo của mình lên LMS** bằng tài khoản LMS của mình. Không nộp hộ.
- Hạn nộp: **23h59 ngày lab, giờ Việt Nam (GMT+7)**. Coach có thể gia hạn, tối đa 48 giờ, và sẽ thông báo trên LMS.
- Giảng viên chấm **commit cuối cùng trước hạn nộp** trên nhánh `main` của fork. Commit sau hạn không được tính.
- Quy định nộp muộn xem [RULES.md](RULES.md).

## 3. Cấu trúc bài nộp

### Phần CPU (bắt buộc với mọi học viên, tối đa 73 điểm)

| Đường dẫn | Nội dung |
|---|---|
| `rlvr/data.py`, `rlvr/verifiers.py`, `rlvr/rewards.py`, `rlvr/objectives.py`, `rlvr/profiles.py`, `rlvr/dynamic_sampling.py`, `rlvr/metrics.py`, `rlvr/hacking.py` | Code bạn viết |
| `student_tests/test_reward_regression.py` | Ít nhất 8 negative case và `NEW_EXPLOIT` |
| `ACCEPTANCE.yaml` | 5 threshold. Không có run GPU thì để `null` |
| `results/preflight.json`, `results/data/`, `results/calibration.json`, `results/score_public.json` | Do `run.py` và `evaluate.py` sinh ra |
| `submission/REPORT.md`, `submission/REFLECTION.md` | Báo cáo và phản tư. Mục nào cần số liệu GPU mà chưa có thì ghi `CHƯA ĐO` kèm lý do |

### Phần GPU (thêm 27 điểm)

| Đường dẫn | Nội dung |
|---|---|
| `results/own/` | Log train, rollout, raw completion của chính bạn |
| `adapters/` | Adapter LoRA cuối của GRPO và DAPO, **mỗi adapter tối đa 50 MB** |
| `results/trace.json`, `results/dev.json`, `results/protocol.json`, `results/metrics.json`, `results/hacking.json` | Do `run.py` sinh ra |

Thứ tự commit bắt buộc: commit `CP4: lock protocol` phải có **trước** commit chứa `results/metrics.json`.

### Bonus (nếu làm)

Code bonus đặt trong `submission/stretch/`, kết quả ghi vào REPORT mục 6. Bonus là điểm lab (tối đa +10), không phải điểm pitching hay phát biểu.

## 4. Không được commit

`.env`, API key hoặc token, file `.zip` hay bundle chuyển máy, cache, output smoke (đã được bỏ qua trong `.gitignore`), checkpoint trung gian của trainer.

## 5. Checklist trước khi nộp

- [ ] Fork để public và đã đổi tên đúng mẫu ở mục 1.
- [ ] `python run.py check CP5` (thêm `--with-own` nếu có run GPU) báo `ĐẠT CP5`.
- [ ] `python evaluate.py --out results/score_public.json` chạy xong.
- [ ] `python run.py submit-check` (hoặc `--cpu-only`) báo `SẴN SÀNG NỘP`.
- [ ] Nếu có run GPU: commit `CP4: lock protocol` nằm trước commit `CP4: evaluate heldout`.
- [ ] Mỗi adapter trong `adapters/` không quá 50 MB.
- [ ] REPORT và REFLECTION không còn chỗ `_(điền)_`, đã khai báo việc dùng AI.
- [ ] Đã push và nộp link fork lên LMS trước 23h59 (GMT+7).
