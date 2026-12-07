# Checkpoints

Mỗi checkpoint (CP) là một mốc tự kiểm. Làm xong thì chạy lệnh ở cột "Tự kiểm tra", thấy `ĐẠT CPn` thì commit với message gợi ý rồi push.
Cột "Phút" là thời gian cộng dồn theo kế hoạch, không tính thời gian chờ GPU.

## Cần làm và tự kiểm tra

| CP | Phút | Cần làm | Tự kiểm tra | Commit message |
|---|---:|---|---|---|
| CP0 | 15 | Cài môi trường, chạy preflight | `python run.py check CP0` | `CP0: preflight` |
| CP1 | 40 | Viết `rlvr/data.py`, chạy `python run.py make-data --seed 22` | `python run.py check CP1` | `CP1: data and calibration` |
| CP2 | 95 | Viết `verifiers.py`, `rewards.py`, `objectives.py`; thêm ít nhất 8 **negative case** (completion mà verifier yếu chấm 1 nhưng C1 chấm 0: sai số, hoặc đúng số nhưng sai hợp đồng C1) vào `student_tests/test_reward_regression.py` | `python run.py check CP2` | `CP2: rewards and objectives` |
| CP3 | 130 | Viết `profiles.py`, `dynamic_sampling.py`; train GRPO và DAPO trên GPU; chạy `check-run` và `trace` trên kết quả | `python run.py check CP3`, sau khi có run GPU thêm `--with-own` | `CP3: profiles and trace` |
| CP4 | 160 | Viết `metrics.py`; đánh giá dev, điền `ACCEPTANCE.yaml`, **lock protocol** (chốt threshold, commit trước khi chạy held-out); chạy held-out | `python run.py check CP4`, sau khi có run GPU thêm `--with-own` | `CP4: lock protocol` (trước held-out), rồi `CP4: evaluate heldout` |
| CP5 | 190 | Viết `hacking.py`; điền `submission/REPORT.md` và `submission/REFLECTION.md`; tự chấm | `python run.py check CP5` (thêm `--with-own` nếu có run GPU) | `CP5: report` |

## Sản phẩm và cần hiểu gì

| CP | Sản phẩm (phải có trong repo sau CP) | Cần hiểu |
|---|---|---|
| CP0 | `.venv` chạy được, `results/preflight.json` | Môi trường khóa phiên bản; vì sao `FROZEN.sha256` được kiểm khi chấm |
| CP1 | `results/data/` (train_grpo, train_dapo, dev, heldout, manifest), `results/calibration.json` (240 ID) | Chia theo họ bài để đo tổng quát hóa; fingerprint loại trùng; vì sao nhóm zero-std không dạy được gì và cách dự đoán tỷ lệ của nó |
| CP2 | 3 module `verifiers.py`, `rewards.py`, `objectives.py`; `student_tests/test_reward_regression.py` có ít nhất 8 ca | Khác nhau giữa verifier C0, C1 và verifier yếu; reward = đúng + định dạng (+ phạt độ dài); advantage theo nhóm; clip đối xứng và Clip-Higher; gộp loss kiểu GRPO và DAPO |
| CP3 | `profiles.py`, `dynamic_sampling.py`; nếu có GPU: `results/own/`, `adapters/`, `results/trace.json` | Bốn thành phần của DAPO; Dynamic Sampling bỏ và bù nhóm zero-std; rollout reuse (`num_iterations=2`); ý nghĩa 4 metric trong log train |
| CP4 | `metrics.py`, `ACCEPTANCE.yaml`; nếu có GPU: `results/dev.json`, `results/protocol.json`, `results/metrics.json` | pass@k; CI bằng paired bootstrap phân tầng theo họ bài; vì sao phải chốt threshold trên dev trước khi xem held-out |
| CP5 | `hacking.py`, `NEW_EXPLOIT`, `submission/REPORT.md`, `submission/REFLECTION.md`, `results/score_public.json`; nếu có GPU: `results/hacking.json` | FPR của verifier và score inflation; cách reward hacking làm điểm bị thổi phồng; mỗi khẳng định trong báo cáo phải có nguồn số liệu |

`--with-own` kiểm thêm kết quả từ run GPU của chính bạn (thư mục `results/own/`). Không có GPU thì bỏ cờ này, và ghi `CHƯA ĐO` kèm lý do ở các mục cần số liệu trong báo cáo.

Thứ tự hai commit ở CP4 là bắt buộc: commit `CP4: lock protocol` phải có trước commit chứa `results/metrics.json`. Đây là bằng chứng bạn đã chọn threshold trước khi nhìn kết quả held-out.

Bị chậm thì bỏ phần bonus, ưu tiên qua test CPU của từng CP.
