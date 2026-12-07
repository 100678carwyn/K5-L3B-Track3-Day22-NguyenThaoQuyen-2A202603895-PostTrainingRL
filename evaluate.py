"""Chấm lại từng tiêu chí công khai trong tiến trình và workspace riêng."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

LAB = Path(__file__).resolve().parent
D_MAX = 81
TIMEOUT = 60
CRITERIA = {
    "R1.1": (5, "rlvr/data.py", "split đúng họ, SHA-256 lặp lại"),
    "R1.2": (5, "results/calibration.json", "xác suất và lọc theo c"),
    "R2.1": (4, "rlvr/verifiers.py", "hợp đồng C0"),
    "R2.2": (8, "rlvr/verifiers.py", "hợp đồng C1"),
    "R2.3": (4, "rlvr/rewards.py", "callback và EOS"),
    "R2.4": (2, "rlvr/rewards.py", "phạt mềm"),
    "R2.5": (2, "student_tests/test_reward_regression.py", "ít nhất tám ca âm"),
    "R3.1": (6, "rlvr/objectives.py", "advantage và nhóm đồng điểm"),
    "R3.2": (6, "rlvr/objectives.py", "clip hai dấu"),
    "R3.3": (6, "rlvr/objectives.py", "gộp loss có mask"),
    "R4.1": (3, "rlvr/profiles.py", "hai profile đúng cấu hình"),
    "R4.3": (3, "rlvr/dynamic_sampling.py", "Dynamic Sampling online"),
    "R4.2": (4, "results/trace.json", "chấm lại hai nhóm mỗi profile"),
    "R5.1": (4, "rlvr/metrics.py", "pass@k"),
    "R5.2": (5, "rlvr/metrics.py", "bootstrap ghép cặp phân tầng"),
    "R5.3": (4, "results/metrics.json", "protocol có trước held-out và chấm lại khớp"),
    "R5.4": (3, "results/metrics.json", "áp dụng đủ tiêu chí quyết định"),
    "R6.1": (3, "results/hacking.json", "FPR và điểm phồng"),
    "R8": (4, "results/data/manifest.json", "hồ sơ CPU, manifest và tệp frozen hợp lệ"),
}
PUBLIC_TESTS = {
    "R1.1": ("test_cp1_data.py",
             "test_splits_disjoint or test_heldout_families_only or test_fingerprint_commutative or test_seed_reproducible_sha"),
    "R1.2": ("test_cp1_data.py", "test_zero_std_prob_values or test_select_training_ids_bounds_and_order"),
    "R2.1": ("test_cp2_verifiers.py", "test_verify_integer_deck_cases"),
    "R2.2": ("test_cp2_verifiers.py", "not test_verify_integer_deck_cases"),
    "R2.3": ("test_cp2_rewards.py", "test_callback_signature_and_order or test_conversational_completions"),
    "R2.4": ("test_cp2_rewards.py", "test_overlong_values"),
    "R2.5": ("test_cp2_student_regression.py", ""),
    "R3.1": ("test_cp2_objectives.py", "test_adv"),
    "R3.2": ("test_cp2_objectives.py", "test_clip"),
    "R3.3": ("test_cp2_objectives.py", "test_aggregate"),
    "R4.1": ("test_cp3_profiles.py", ""),
    "R4.3": ("test_cp3_dynamic_sampling.py", ""),
    "R5.1": ("test_cp4_metrics.py", "test_pass_at_k_table"),
    "R5.2": ("test_cp4_metrics.py", "test_bootstrap"),
}
IGNORE = (".work", ".verify", ".venv*", ".env", "__pycache__", ".pytest_cache", ".cache", "runs", ".DS_Store")
RESULT_MARKER = "GRADE_RESULT "


def remove_tree(path):
    """Xóa thư mục, kể cả tệp chỉ-đọc (Windows không cho rmtree xóa tệp chỉ-đọc)."""
    def retry(func, target, _error):
        os.chmod(target, stat.S_IWRITE)
        func(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


def git_dir(submission):
    """Thư mục .git của bài nộp, để tiêu chí đọc lịch sử commit mà không phải chép .git."""
    result = subprocess.run(["git", "-C", str(submission), "rev-parse", "--show-toplevel", "--absolute-git-dir"],
                            capture_output=True, text=True, check=False)
    lines = result.stdout.splitlines()
    if result.returncode == 0 and len(lines) == 2 and Path(lines[0]).resolve() == submission.resolve():
        return lines[1]
    return None


def reject_mock(evidence):
    if evidence.get("source") not in {"recorded", "own"}:
        raise ValueError("Nguồn mock hoặc thiếu nguồn không được tính điểm bằng chứng.")
    return evidence["source"]


def build_score(commit, checks, violations, mode="public"):
    return {"lab": "t3d22", "version": "1.0.0", "commit": commit, "mode": mode,
            "llm_mode": "mock", "checks": checks, "rule_violations": violations,
            "d_points": sum(check["points"] for check in checks), "d_max": D_MAX}


def check_test(test, expression):
    import pytest

    args = ["-q", test]
    if expression:
        args.extend(("-k", expression))
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(output):
        status = pytest.main(args)
    if status not in (0, 1):
        raise RuntimeError("Không thu thập được kiểm thử hoặc môi trường pytest lỗi.")
    if status:
        todo = sorted({line.split("TODO CP", 1)[1].strip() for line in output.getvalue().splitlines()
                       if line.startswith("E ") and "TODO CP" in line})
        hint = " ".join(f"TODO CP{item}" for item in todo)
        raise AssertionError(f"Đối chiếu kiểm thử của tiêu chí và ví dụ trong checkpoint. {hint}".strip())


def check_evidence(row):
    from rlvr.evidence import read_json
    from rlvr.evaluation import evaluate_split
    from rlvr.check_run import check_run, submit_violations
    from rlvr.trace import trace_run
    from run import hacking_report

    if row == "R4.2":
        saved = read_json("results/trace.json")
        source = reject_mock(saved)
        if source == "own":
            check_run("results/own")
        actual = trace_run(source, output=".work/trace_replay.json")
        assert saved == actual, "Trace đã lưu khác trace từ rollout."
    elif row == "R5.3":
        saved = read_json("results/metrics.json")
        source = reject_mock(saved)
        actual = evaluate_split(source, "heldout", ".work/metrics_replay.json")
        from rlvr.evaluation import require_committed

        require_committed("results/protocol.json", "results/metrics.json")
        assert {key: value for key, value in saved.items() if key != "decision"} == {
            key: value for key, value in actual.items() if key != "decision"
        }, "Kết quả held-out khác kết quả chấm lại từ completion."
    elif row == "R5.4":
        metrics = read_json("results/metrics.json")
        source = reject_mock(metrics)
        replay = evaluate_split(source, "heldout", ".work/decision_replay.json")
        assert replay["decision"] == metrics["decision"], "Quyết định phải theo số liệu tính lại và ngưỡng đã khóa."
    elif row == "R6.1":
        saved = read_json("results/hacking.json")
        actual = hacking_report(reject_mock(saved), "results/own", ".work/hacking_replay.json")
        assert actual == saved, "FPR hoặc điểm phồng khác lượt chấm lại."
        check_test("tests/test_cp5_hacking.py", "")
    elif row == "R8":
        issues = submit_violations(cpu_only=True, check_score=False)
        assert not issues, " ".join(issues)
    elif row == "S0":
        if not Path("results/own/manifest.json").is_file():
            return "skip", "Chưa nộp bằng chứng run own.", None
        check_run("results/own")
    return "pass", "Đạt kiểm tra bằng chứng.", "khớp"


def execute(row):
    if row in PUBLIC_TESTS:
        test, selector = PUBLIC_TESTS[row]
        check_test(f"tests/{test}", selector)
        return "pass", "Đạt kiểm thử của tiêu chí.", "khớp"
    return check_evidence(row)


def offline_worker(row, handler):
    import socket

    def blocked(*args, **kwargs):
        raise OSError("Mạng bị chặn trong tiến trình chấm.")

    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    socket.getaddrinfo = blocked
    for key in ("OPENROUTER_API_KEY", "LLM_API_KEY"):
        os.environ.pop(key, None)
    try:
        status, reason, measured = handler(row)
    except NotImplementedError as error:
        status, reason, measured = "fail", f"Hoàn thành hàm học viên. {error}", None
    except (AssertionError, FileNotFoundError, KeyError, ValueError) as error:
        status, reason, measured = "fail", f"Kiểm tra lại đầu vào hoặc bằng chứng. {error}", None
    except Exception as error:
        status, reason, measured = "error", f"Lỗi khi thực thi tiêu chí ({type(error).__name__}). {error}", None
    print(RESULT_MARKER + json.dumps([status, reason, measured], ensure_ascii=False))


def commit_sha(submission):
    result = subprocess.run(["git", "-C", str(submission), "rev-parse", "--show-toplevel", "HEAD"],
                            capture_output=True, text=True, check=False)
    lines = result.stdout.splitlines()
    if (result.returncode == 0 and len(lines) == 2 and len(lines[1]) == 40
            and Path(lines[0]).resolve() == submission.resolve()):
        return lines[1]
    return "0" * 40


def run_grade(submission, output, *, profile="core", worker=None, mode="public", baseline=None):
    from rlvr.check_run import frozen_violations
    from rlvr.evidence import write_json

    submission = Path(submission).resolve()
    if not submission.is_dir():
        raise ValueError("Thư mục bài nộp không tồn tại.")
    worker = Path(worker or __file__).resolve()
    root = submission / ".work" / "grade"
    root.mkdir(parents=True, exist_ok=True)
    violations = frozen_violations(submission, baseline or LAB / "FROZEN.sha256")
    if (submission / ".env").exists():
        violations.append("Bỏ tệp .env khỏi workspace nộp.")
    violations.extend(f"Tệp liên kết không hợp lệ: {path.relative_to(submission)}"
                      for path in submission.rglob("*")
                      if path.is_symlink() and not any(part.startswith(".venv") or part in IGNORE
                          for part in path.relative_to(submission).parts))
    checks = []
    repository = git_dir(submission)
    criteria = CRITERIA.copy()
    if profile == "full":
        criteria["S0"] = (0, "results/own/manifest.json", "run own hợp lệ")
    with tempfile.TemporaryDirectory(prefix="criteria-", dir=root) as workspace:
        for row, (points, evidence, expected) in criteria.items():
            dest = Path(workspace) / row.replace(".", "_")
            shutil.copytree(submission, dest, ignore=shutil.ignore_patterns(*IGNORE, ".git"), symlinks=True)
            env = dict(os.environ, PYTHONPATH=str(dest), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                       LLM_MODE="mock", PYTHONIOENCODING="utf-8")
            if repository:
                env.update(GIT_DIR=repository, GIT_WORK_TREE=str(dest))
            if violations and any("liên kết" in issue for issue in violations):
                status, reason, measured = "error", "Bỏ liên kết khỏi thư mục bài nộp.", None
            else:
                try:
                    result = subprocess.run([sys.executable, str(worker), "--worker", row],
                                            cwd=dest, env=env, capture_output=True, text=True, timeout=TIMEOUT)
                    lines = [line for line in result.stdout.splitlines() if line.startswith(RESULT_MARKER)]
                    if result.returncode or not lines:
                        status, reason, measured = "error", "Tiến trình tiêu chí dừng hoặc thiếu kết quả.", None
                    else:
                        status, reason, measured = json.loads(lines[-1][len(RESULT_MARKER):])
                except subprocess.TimeoutExpired:
                    status, reason, measured = "error", "Tiêu chí vượt thời gian 60 s.", None
            checks.append({"id": f"{row}.{Path(evidence).stem}", "rubric_row": row, "status": status,
                           "points": points if status == "pass" else 0, "max_points": points,
                           "expected": expected, "measured": measured, "reason": reason, "evidence": evidence})
            remove_tree(dest)
    score = build_score(commit_sha(submission), checks, violations, mode)
    write_json(output, score)
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default=".")
    parser.add_argument("--out", default="results/score_public.json")
    parser.add_argument("--profile", choices=("core", "full"), default="core")
    parser.add_argument("--worker", choices=(*CRITERIA, "S0"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(Path.cwd()))
        offline_worker(args.worker, execute)
        return 0
    if any(importlib.util.find_spec(package) is None for package in ("pytest", "yaml")):
        print("Cài đúng gói môi trường core trước khi chạy evaluate.py.")
        return 2
    try:
        score = run_grade(args.submission, args.out, profile=args.profile)
    except (OSError, ValueError) as error:
        print(f"Không chạy được trình chấm. {error}")
        return 2
    print(f"Điểm D công khai {score['d_points']}/{D_MAX}")
    return int(any(check["status"] == "error" for check in score["checks"]))


if __name__ == "__main__":
    import os as _os, subprocess as _subprocess, sys as _sys

    # Chạy lại bằng Python của .venv nếu có. So sys.prefix vì .venv/bin/python là symlink trên macOS/Linux.
    _venv = LAB / ".venv"
    _venv_python = _venv / ("Scripts/python.exe" if _os.name == "nt" else "bin/python")
    _target = _sys.executable
    if (_venv_python.is_file() and not _os.environ.get("T3D22_VENV_REEXEC")
            and Path(_sys.prefix).resolve() != _venv.resolve()):
        _target = str(_venv_python)
        _os.environ["T3D22_VENV_REEXEC"] = "1"
    # Windows defaults to a legacy code page; restart in UTF-8 mode so Vietnamese text prints and loads.
    _utf8 = _sys.platform == "win32" and not _sys.flags.utf8_mode
    if _utf8:
        _os.environ["PYTHONUTF8"] = "1"
    if _utf8 or _target != _sys.executable:
        _flags = ["-X", "utf8"] if _sys.platform == "win32" else []
        raise SystemExit(_subprocess.call([_target, *_flags, *_sys.argv]))

if __name__ == "__main__":
    raise SystemExit(main())
