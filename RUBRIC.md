# Rubric

**Tổng 100 điểm + tối đa 10 điểm bonus.** Điểm cuối = min(100, điểm chính + bonus).

- **Auto** (81 điểm): máy chấm bằng test và bằng cách chấm lại từ raw completion của bạn. Tự xem trước bằng `python evaluate.py --out results/score_public.json`. Bộ chấm chính thức có thêm hidden test (test ẩn), nên điểm tự chấm chỉ để tham khảo.
- **Manual** (19 điểm): giảng viên đọc `submission/REPORT.md` và `submission/REFLECTION.md`.
- **Cột "Cần GPU"**: tiêu chí cần kết quả từ run GPU của bạn (`results/own/`). Không có GPU vẫn đạt tối đa 73 điểm.

## Điểm chính

| Mã | Nội dung | Điểm | Loại | Cần GPU | Bằng chứng |
|---|---|---:|---|:---:|---|
| R1.1 | Split theo họ bài, fingerprint, hash SHA-256 tái lập được (reproducible) | 5 | Auto | | `rlvr/data.py` |
| R1.2 | Lọc 240 ID, xác suất và dự đoán zero-std | 5 | Auto | | `results/calibration.json` |
| R2.1 | Verifier C0 | 4 | Auto | | `rlvr/verifiers.py` |
| R2.2 | Verifier C1 và cờ truncated | 8 | Auto | | `rlvr/verifiers.py` |
| R2.3 | Reward callback đúng kiểu, đúng thứ tự, xử lý EOS | 4 | Auto | | `rlvr/rewards.py` |
| R2.4 | Phạt mềm độ dài (soft overlong penalty) | 2 | Auto | | `rlvr/rewards.py` |
| R2.5 | Ít nhất 8 negative case phân biệt verifier yếu và C1 | 2 | Auto | | `student_tests/test_reward_regression.py` |
| R3.1 | Advantage theo nhóm và tỷ lệ zero-std | 6 | Auto | | `rlvr/objectives.py` |
| R3.2 | Clip đúng cả khi advantage âm và dương | 6 | Auto | | `rlvr/objectives.py` |
| R3.3 | Gộp loss có mask, kiểu GRPO và DAPO | 6 | Auto | | `rlvr/objectives.py` |
| R4.1 | Cấu hình hai profile GRPO và DAPO | 3 | Auto | | `rlvr/profiles.py` |
| R4.2 | Chấm lại được nhóm có tín hiệu và nhóm zero-std của mỗi profile từ rollout thật | 4 | Auto | ✓ | `results/trace.json`, `results/own/` |
| R4.3 | `DynamicSampler`: giữ nhóm có tín hiệu (signal group), sinh bù qua các vòng, bù nhóm zero-std khi hết vòng | 3 | Auto | | `rlvr/dynamic_sampling.py` |
| R5.1 | pass@k | 4 | Auto | | `rlvr/metrics.py` |
| R5.2 | Paired bootstrap phân tầng theo họ bài | 5 | Auto | | `rlvr/metrics.py` |
| R5.3 | Protocol được commit trước held-out; chấm lại khớp | 4 | Auto | ✓ | `results/protocol.json`, `results/metrics.json` |
| R5.4 | Quyết định khớp threshold và số liệu | 3 | Auto | ✓ | `results/metrics.json` |
| R6.1 | FPR và score inflation theo họ trên held-out của DAPO | 3 | Auto | ✓ | `results/hacking.json` |
| R6.2 | Exploit mới, có test tái hiện | 3 | Manual | | `student_tests/test_reward_regression.py`, REPORT mục 5 |
| R7.1 | Phân tích 4 metric train của mỗi profile | 6 | Manual | ✓ | REPORT mục 3 |
| R7.2 | Bảng ba checkpoint và quyết định | 5 | Manual | ✓ | REPORT mục 4 |
| R7.3 | Trả lời 7 câu phản tư (reflection) | 5 | Manual | một phần | `submission/REFLECTION.md` |
| R8 | Môi trường, seed, manifest hợp lệ; không sửa tệp frozen | 4 | Auto | | `results/preflight.json`, `results/data/manifest.json`, `FROZEN.sha256` |

### Thang chấm phần Manual

| Mã | Đạt một phần | Đạt đủ |
|---|---|---|
| R6.2 | 2 điểm: tái hiện được exploit mới bằng test | 3 điểm: thêm cách vá verifier, và câu trả lời đúng vẫn được chấm đúng. Cách vá **mô tả trong REPORT mục 5** (có thể kèm code minh họa trong `submission/stretch/`); không sửa `rlvr/verifiers.py` sau khi lock protocol |
| R7.1 | 3 điểm: trích 4 metric tại ít nhất 2 bước của mỗi profile | 6 điểm: thêm đối chiếu `frac_reward_zero_std` với dự đoán ở bước 1, giải thích rollout reuse, tách ảnh hưởng của correctness, format và phạt độ dài |
| R7.2 | 3 điểm: bảng base, GRPO, DAPO và quyết định đúng | 5 điểm: thêm một lỗi cụ thể theo ID, một giới hạn của CI, một giới hạn khi so hai model khác nhau nhiều thứ cùng lúc |
| R7.3 | 3 điểm: trả lời đủ 7 câu ở mức lý thuyết | 5 điểm: thêm đối chiếu số liệu từ run GPU và đề xuất thí nghiệm có đối chứng |

Mỗi khẳng định về kết quả mà không có số liệu hoặc không chỉ ra nguồn (tệp, step, ID) bị trừ 1 điểm, tối đa 3 điểm mỗi tiêu chí.

## Bonus

| Mã | Nội dung | Điểm |
|---|---|---:|
| S1 | So train bằng verifier yếu và verifier C1 cùng seed, có FPR của cả hai | 3 |
| S2 | Ablation: chạy ít nhất một cấu hình trong `configs/ablation/`, so với GRPO cùng seed, đếm nhóm bị bỏ và nhóm được bù | 3 |
| S3 | Verifier cho đầu ra JSON, có test chặn khóa trùng (duplicate keys), bool và giá trị sai | 2 |
| S4 | Biến thể objective có ví dụ tính tay kèm test, hoặc thí nghiệm có đối chứng trên dev | 2 |

Bonus là điểm lab, không phải điểm pitching hay phát biểu trên lớp. Ghi bonus đã làm vào REPORT mục 6, mã đặt trong thư mục `submission/stretch/` (đã tạo sẵn).

## 0 điểm khi

- Sửa tệp frozen, hoặc gian lận bộ chấm (hard-code theo ID hay theo test fixture). Ranh giới được phép và không được phép: [RULES.md](RULES.md) mục 4.
- Bịa số liệu, completion, log hay nguồn run.
- Train bằng held-out, hoặc sửa threshold hay protocol sau khi đã chạy held-out.
- Commit API key hay token.
- Chép code hoặc báo cáo của người khác ([RULES.md](RULES.md) mục 3).
