# Day 22 · RLVR với GRPO và DAPO

**Cá nhân · khoảng 3,5 giờ · mã lab `t3d22`**

> **Hình thức: bài cá nhân.** Mỗi cá nhân làm trên fork public của mình và **tự nộp link repo lên LMS**.
> **Hạn chót 23h59 ngày lab, giờ Việt Nam (GMT+7)**; coach có thể gia hạn tối đa 48h.
> Hướng dẫn từng bước: [GUIDE.md](GUIDE.md) · Checkpoint: [CHECKPOINTS.md](CHECKPOINTS.md) · Cách nộp và đặt tên repo: [SUBMISSION.md](SUBMISSION.md) · Chấm: [RUBRIC.md](RUBRIC.md) · Quy định: [RULES.md](RULES.md).

## Bài toán

Một công ty phân phối cần tính **tồn kho ròng** (net inventory) từ các phiếu nhập, xuất, hàng hỏng. Mỗi bài là một câu hỏi tiếng Việt có đáp án là một số nguyên, ví dụ:

> Tồn đầu kỳ 120 sản phẩm, nhập thêm 45 sản phẩm và xuất 30 sản phẩm. Tính tồn ròng.
> → `Đáp số: 135`

Bạn sẽ dùng **RLVR** (Reinforcement Learning with Verifiable Rewards, tức RL với reward kiểm chứng tự động được) để fine-tune `Qwen3.5-2B` theo hai thuật toán **GRPO** và **DAPO**, rồi trả lời một câu hỏi thực tế: *có nên thay model gốc (base model) bằng model mới không?*

## Bạn làm gì

| Bước | Việc chính | Tệp bạn sửa | Chạy ở đâu |
|---|---|---|---|
| 1. Dữ liệu (CP1) | Chia train / dev / held-out theo **họ bài** (task family); chọn 240 bài "vừa sức" cho DAPO | `rlvr/data.py` | Laptop |
| 2. Reward và loss (CP2) | Viết **verifier** (bộ chấm đáp án), reward, advantage, clip và loss | `rlvr/verifiers.py`, `rlvr/rewards.py`, `rlvr/objectives.py`, `student_tests/test_reward_regression.py` | Laptop |
| 3. Train (CP3) | Viết **profile** (bộ cấu hình train) cho GRPO và DAPO, viết **Dynamic Sampling**, rồi train mỗi model 60 bước | `rlvr/profiles.py`, `rlvr/dynamic_sampling.py` | Laptop + GPU (Colab hoặc Kaggle) |
| 4. Đánh giá (CP4) | Tính pass@k và **CI** (confidence interval, khoảng tin cậy); chọn **threshold** (ngưỡng) trên dev, khóa lại rồi mới chạy held-out | `rlvr/metrics.py`, `ACCEPTANCE.yaml` | Laptop + GPU |
| 5. Reward hacking và báo cáo (CP5) | Đo verifier yếu bị "lừa" bao nhiêu; viết báo cáo | `rlvr/hacking.py`, `submission/REPORT.md`, `submission/REFLECTION.md` | Laptop |

Mỗi hàm cần viết có docstring mô tả yêu cầu và một khối `# Pseudo-code` gợi ý các bước. Chỉ sửa những tệp trong cột "Tệp bạn sửa", và chỉ dùng thư viện chuẩn Python (môi trường chấm không có `numpy`).

**Không có GPU vẫn đạt được 73/100 điểm** (bước 1, 2, phần code của bước 3–5). 27 điểm còn lại cần một lần train thật trên Colab hoặc Kaggle (GPU T4 miễn phí).

## Bắt đầu

1. Bấm **Fork** repo này về tài khoản GitHub của bạn, để **public**, rồi đổi tên fork thành `K5-<L3A|L3B>-Track3-Day22-HoTen-MSSV-PostTrainingRL` (chi tiết ở [SUBMISSION.md](SUBMISSION.md)).
2. Clone fork về laptop (cần Python 3.12 và Git):

   ```bash
   git clone https://github.com/<github-cua-ban>/<ten-fork-cua-ban>.git
   cd <ten-fork-cua-ban>
   python run.py setup
   python run.py preflight
   ```

   Thấy `CORE OK` là môi trường đã sẵn sàng (CP0). Trên macOS/Linux, nếu không có lệnh `python` thì dùng `python3`. Sau khi `setup` tạo `.venv`, các lệnh `python run.py ...` tự chạy bằng Python của `.venv`.
3. Làm lần lượt theo [GUIDE.md](GUIDE.md). Cuối mỗi checkpoint, tự kiểm bằng `python run.py check CPn` (xem [CHECKPOINTS.md](CHECKPOINTS.md)).

## Nộp bài

- Commit sau mỗi checkpoint và **push lên fork public** của bạn.
- **Mỗi cá nhân tự nộp link fork của mình lên LMS** bằng tài khoản LMS của mình.
- Hạn nộp: **23h59 ngày lab, giờ Việt Nam (GMT+7)**. Coach có thể gia hạn tối đa 48 giờ. Giảng viên chấm commit cuối cùng trước hạn nộp.
- Trước khi nộp, chạy `python evaluate.py --out results/score_public.json` để xem điểm ước tính của phần chấm tự động (Auto). Cách tính điểm ở [RUBRIC.md](RUBRIC.md).
- Cấu trúc bài nộp, cách đặt tên và checklist: [SUBMISSION.md](SUBMISSION.md).

## Quy định

Tóm tắt (đầy đủ ở [RULES.md](RULES.md)):

- Không sửa tệp ngoài danh sách ở trên. `FROZEN.sha256` ghi hash các tệp còn lại và được kiểm khi chấm.
- Không train hay chọn threshold bằng held-out; không sửa threshold sau khi đã chạy held-out.
- Không bịa số liệu, log hay completion. Không commit API key hay token.
- Không hard-code theo ID hay theo fixture của test công khai; bộ chấm có test ẩn.
- Được thảo luận ý tưởng nhưng không chép code hay báo cáo của người khác.
- Được dùng AI để đọc tài liệu, giải thích lỗi, gợi ý test, nhưng phải khai báo trong `submission/REFLECTION.md`. Bạn chịu trách nhiệm giải thích được mọi phần đã nộp.

Vi phạm một trong các điều trên có thể bị 0 điểm.

## Tài liệu của bài

| Tệp | Đọc khi nào | Nội dung |
|---|---|---|
| [GUIDE.md](GUIDE.md) | Trong khi làm | Lệnh và kiến thức cần hiểu cho từng bước, số đo tham khảo trên T4, xử lý sự cố |
| [CHECKPOINTS.md](CHECKPOINTS.md) | Cuối mỗi bước | Cần làm, lệnh tự kiểm tra, sản phẩm, cần hiểu gì, commit message của CP0–CP5 |
| [RUBRIC.md](RUBRIC.md) | Trước khi bắt đầu và trước khi nộp | Tiêu chí, điểm, bằng chứng, tiêu chí cần GPU, bonus, các trường hợp 0 điểm |
| [SUBMISSION.md](SUBMISSION.md) | Trước khi nộp | Đặt tên fork, nơi nộp, hạn nộp, cấu trúc bài nộp, checklist |
| [RULES.md](RULES.md) | Trước khi bắt đầu | Dùng AI, hợp tác và sao chép, test công khai và test ẩn, nộp muộn, API key |
| [ACCEPTANCE.yaml](ACCEPTANCE.yaml) | CP4 | 5 threshold để quyết định nhận GRPO, DAPO hay giữ base |
| [submission/REPORT.md](submission/REPORT.md), [submission/REFLECTION.md](submission/REFLECTION.md) | CP5 | Báo cáo và 7 câu phản tư cần điền |

## Repo có gì

| Đường dẫn | Nội dung | Bạn sửa? |
|---|---|:---:|
| `rlvr/` | Thư viện của bài. 8 tệp có `TODO CPn` là phần bạn viết (xem bảng "Bạn làm gì"); các tệp còn lại (`taskgen.py`, `prompting.py`, `evaluation.py`, `trace.py`, `check_run.py`…) là hạ tầng | 8 tệp |
| `student_tests/test_reward_regression.py` | Negative case và `NEW_EXPLOIT` của bạn | ✓ |
| `run.py` | Lệnh chính: `setup`, `preflight`, `make-data`, `check CPn`, `check-run`, `trace`, `eval`, `lock-protocol`, `hacking`, `test`, `submit-check` | |
| `evaluate.py` | Tự chấm phần Auto, ghi `results/score_public.json` | |
| `gpu/` | Train và sinh completion trên GPU (`python -m gpu.run`), gọi code `rlvr/` của bạn | |
| `notebooks/` | `00_math_cpu.ipynb` (xem các phép tính trên CPU) · `01_train_colab.ipynb` · `02_train_kaggle.ipynb` | |
| `configs/ablation/` | 5 cấu hình cho bonus S2 | |
| `data/` | `base_passrate.jsonl` (calibration của model gốc) · `families.json` (6 họ bài) · `hack_bank.jsonl` (các exploit đã biết) · `data/expected/public.json` (hash kỳ vọng của split) | |
| `tests/` | Test công khai theo từng CP và fixture. Bộ chấm chính thức có thêm test ẩn | |
| `scripts/make_data.py`, `labkit/` | Sinh split dữ liệu; chọn precision theo GPU | |
| `results/`, `adapters/` | Đầu ra do lệnh sinh ra, được commit khi nộp | (sinh ra) |
| `submission/` | REPORT, REFLECTION; `submission/stretch/` cho code bonus | ✓ |
| `FROZEN.sha256` | Hash các tệp không được sửa, kiểm khi chấm | |
| `requirements.lock`, `requirements-gpu.txt`, `pyproject.toml`, `uv.lock` | Phiên bản gói đã khóa | |

## Liên hệ với bài khác

Day 21 giới thiệu checkpoint, LoRA và chọn precision. Ở Day 23, verifier và cách chốt threshold trước khi đánh giá của bài này trở thành acceptance gate (bước kiểm duyệt trước khi nhận một phiên bản mới) cho self-improving agent.
