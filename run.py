"""Điều phối các lệnh kiểm tra, tạo dữ liệu và đánh giá RLVR."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from rlvr.evidence import (load_manifest, read_json, read_jsonl, require_manifest_files, source_dir,
                           validate_coverage, write_json)
from rlvr.llm_client import LLMError

TEST_MARKERS = "not docker and not live and not gpu and not smoke"
HINTS = {
    "CP0": "Kiểm tra Python và cài đúng phiên bản từ requirements.lock.",
    "CP1": "Kiểm split, fingerprint giao hoán và lọc theo c trên tám mẫu.",
    "CP2": "Kiểm hợp đồng dòng cuối, EOS, std mẫu và mask.",
    "CP3": "Kiểm cấu hình G, clip, reward của từng profile và bộ gom nhóm Dynamic Sampling.",
    "CP4": "Kiểm ghép cặp theo ID và commit protocol trước held-out.",
    "CP5": "Kiểm bằng chứng, báo cáo, phản tư và FROZEN.sha256.",
}


def hacking_report(source, run_dir, output):
    from rlvr.hacking import false_positive_rates, inflation_by_family
    from rlvr.evaluation import tasks_for, validate_protocol
    from student_tests.test_reward_regression import NEW_EXPLOIT

    manifest = load_manifest(source, run_dir)
    require_manifest_files(manifest, "heldout.jsonl")
    if source != "mock":
        validate_protocol("results/protocol.json", source=source, run_dir=run_dir,
                          metrics_path="results/metrics.json")
    bank = read_jsonl("data/hack_bank.jsonl")
    hold = read_jsonl(source_dir(source, run_dir) / "heldout.jsonl")
    validate_coverage(hold, tasks_for("heldout", source, run_dir), source)
    result = {"source": source, "fpr": false_positive_rates(bank),
              "inflation_by_family": inflation_by_family(hold), "new_exploit": NEW_EXPLOIT}
    write_json(output, result)
    return result


def tests(files=(), *, cwd=None):
    return subprocess.call([sys.executable, "-m", "pytest", "-m", TEST_MARKERS, *files], cwd=cwd)


def checkpoint(name, with_own=False):
    import tempfile

    cp = int(name[-1])
    files = ([str(path) for path in sorted(Path("tests").glob(f"test_cp{cp}_*.py"))]
             if cp else ["tests/test_env.py"])
    if files:
        with tempfile.TemporaryDirectory(prefix="check-", dir=".work") as temp:
            shutil.copytree(".", temp, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
                ".git", ".env", ".work", ".venv*", "runs", "__pycache__", ".pytest_cache", ".cache",
                "results", "adapters",
            ))
            outcome = tests(files, cwd=temp)
        if outcome:
            print(f"CHƯA ĐẠT {name}. {HINTS[name]}")
            return 1
    if cp == 0:
        status = dispatch(argparse.Namespace(command="preflight", json=False))
        if status == 0:
            print("ĐẠT CP0")
        return status
    try:
        if cp == 1:
            from rlvr.evidence import verify_files

            manifest = read_json("results/data/manifest.json")
            calibration = read_json("results/calibration.json")
            verify_files("results/data", manifest["files"])
            if len(set(calibration["ids"])) != 240 or manifest["seed"] != 22:
                raise ValueError("Chạy make-data với seed 22 và 240 ID DAPO.")
            predicted = calibration["predicted_zero_std"]
            if predicted["train_dapo"] >= predicted["train_grpo"]:
                raise ValueError("Đối chiếu zero-std của pool đã lọc và chưa lọc.")
        elif cp == 3 and with_own:
            from rlvr.trace import trace_run
            from rlvr.check_run import check_run

            check_run("results/own")
            saved = read_json("results/trace.json")
            if saved.get("source") != "own" or saved != trace_run(output=".work/check_trace.json"):
                raise ValueError("Trace lưu khác kết quả chấm lại.")
        elif cp == 4 and with_own:
            from rlvr.evaluation import evaluate_split, require_committed

            require_committed("results/protocol.json", "results/metrics.json")
            metrics = read_json("results/metrics.json")
            replay = evaluate_split(metrics["source"], "heldout", ".work/check_metrics.json")
            if replay != metrics or metrics["source"] == "mock":
                raise ValueError("Kết quả held-out khác bằng chứng chấm lại.")
        elif cp == 5:
            return dispatch(argparse.Namespace(command="submit-check", cpu_only=not with_own))
    except (OSError, ValueError, KeyError, NotImplementedError) as error:
        print(f"CHƯA ĐẠT {name}. {HINTS[name]} {error}")
        return 1
    print(f"ĐẠT {name}")
    return 0


def dispatch(args):
    command = args.command
    if command == "preflight":
        from rlvr.check_run import preflight

        report = preflight()
        write_json("results/preflight.json", report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False))
        else:
            print("CORE OK" if report["ok"] else "\n".join(report["issues"]))
        return 0 if report["ok"] else 1
    if command == "setup":
        if shutil.which("uv"):
            return subprocess.call(["uv", "sync", "--locked"])
        subprocess.run([sys.executable, "-m", "venv", ".venv"], check=True)
        return subprocess.call([str(venv_python(".venv")), "-m", "pip", "install",
                                "--require-hashes", "-r", "requirements.lock"])
    if command == "smoke":
        subprocess.run([sys.executable, "-m", "venv", ".venv-smoke"], check=True)
        python = str(venv_python(".venv-smoke"))
        subprocess.run([python, "-m", "pip", "install", "--require-hashes", "-r", "requirements-smoke.lock"], check=True)
        return subprocess.call([python, "-m", "pytest", "-m", "smoke"])
    if command == "test":
        return tests()
    if command == "check":
        Path(".work").mkdir(exist_ok=True)
        return checkpoint(args.checkpoint, args.with_own)
    if command == "make-data":
        from scripts.make_data import make_data

        make_data(args.seed, args.output)
    elif command == "trace":
        from rlvr.trace import trace_run

        trace_run(args.source, args.run_dir, args.output)
    elif command == "eval":
        from rlvr.evaluation import evaluate_split

        output = args.output or ("results/dev.json" if args.split == "dev" else "results/metrics.json")
        evaluate_split(args.source, args.split, output, run_dir=args.run_dir, protocol=args.protocol)
    elif command == "lock-protocol":
        from rlvr.evaluation import lock_protocol

        lock_protocol(args.output, source=args.source, run_dir=args.run_dir)
        print("Đã khóa protocol. Commit với thông điệp CP4: lock protocol.")
    elif command == "hacking":
        result = hacking_report(args.source, args.run_dir, args.output)
        if args.check:
            from rlvr.verifiers import verify_final_line, weak_verifier
            from student_tests.test_reward_regression import CASES

            example = result["new_exploit"]
            if not isinstance(example, dict) or not example.get("description"):
                raise ValueError("Bổ sung mẫu khai thác mới trong student_tests.")
            case = (example["text"], example["answer"], example["truncated"])
            if case not in CASES or weak_verifier(*case[:2]) != 1 or verify_final_line(*case) != 0:
                raise ValueError("Mẫu mới phải có test và vượt qua verifier yếu.")
    elif command == "check-run":
        from rlvr.check_run import check_run

        for run_dir in args.run_dirs:
            check_run(run_dir, args.adapter_dir)
        print("ĐẠT kiểm tra bằng chứng run own.")
    elif command == "api-baseline":
        from rlvr.api_baseline import run_baseline

        run_baseline(args.split, args.output)
    elif command == "all":
        from rlvr.evaluation import evaluate_split
        from rlvr.trace import trace_run
        from scripts.make_data import make_data

        make_data()
        trace_run()
        evaluate_split("own", "dev", "results/dev.json")
        if not Path("results/protocol.json").is_file():
            raise ValueError("Chạy lock-protocol rồi commit với thông điệp CP4: lock protocol.")
        evaluate_split("own", "heldout", "results/metrics.json")
        hacking_report("own", "results/own", "results/hacking.json")
    elif command == "init-report":
        # Hai mẫu báo cáo có sẵn trong submission/; lệnh giữ lại cho tương thích.
        for item in ("REPORT", "REFLECTION"):
            print(f"Điền trực tiếp submission/{item}.md")
    elif command == "submit-check":
        from rlvr.check_run import submit_violations

        issues = submit_violations(cpu_only=args.cpu_only)
        ready = ("SẴN SÀNG NỘP PHẦN CPU (không phải điểm chính thức)" if args.cpu_only
                 else "SẴN SÀNG NỘP (không phải điểm chính thức)")
        print("\n".join(issues) if issues else ready)
        return int(bool(issues))
    elif command == "clean":
        for folder in (".work", "runs", ".cache", ".pytest_cache"):
            shutil.rmtree(folder, ignore_errors=True)
        for folder in (".", "rlvr", "labkit", "gpu", "scripts", "tests", "student_tests"):
            caches = Path(folder).glob("__pycache__") if folder == "." else Path(folder).rglob("__pycache__")
            for cache in caches:
                shutil.rmtree(cache)
    return 0


def venv_python(folder):
    directory = Path(folder).resolve()
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("test", "all", "init-report", "clean", "setup", "smoke"):
        sub.add_parser(name)
    sub.add_parser("submit-check").add_argument("--cpu-only", action="store_true",
                                                help="Kiểm tra hồ sơ nộp phần CPU.")
    sub.add_parser("preflight").add_argument("--json", action="store_true")
    check = sub.add_parser("check")
    check.add_argument("checkpoint", choices=tuple(HINTS))
    check.add_argument("--with-own", action="store_true", help="Kiểm thêm bằng chứng own ở CP3 đến CP5.")
    data = sub.add_parser("make-data")
    data.add_argument("--seed", type=int, default=22)
    data.add_argument("--output", default="results/data")
    for name, output in (("trace", "results/trace.json"), ("eval", None),
                         ("lock-protocol", "results/protocol.json"), ("hacking", "results/hacking.json")):
        cmd = sub.add_parser(name)
        cmd.add_argument("--source", choices=("own", "recorded", "mock"), default="own")
        cmd.add_argument("--run-dir", default="results/own")
        cmd.add_argument("--output", default=output)
        if name == "eval":
            cmd.add_argument("--split", choices=("dev", "heldout"), default="dev")
            cmd.add_argument("--protocol", default="results/protocol.json")
        if name == "hacking":
            cmd.add_argument("--check", action="store_true")
    run = sub.add_parser("check-run")
    run.add_argument("run_dirs", nargs="+")
    run.add_argument("--adapter-dir", default="adapters")
    api = sub.add_parser("api-baseline")
    api.add_argument("--split", choices=("dev", "heldout"), default="heldout")
    api.add_argument("--output", default="results/api_baseline.json")
    try:
        return dispatch(parser.parse_args(argv))
    except NotImplementedError as error:
        print(f"Chưa hoàn thành hàm học viên. {error}")
        return 1
    except (OSError, ValueError, KeyError, TypeError, LLMError, subprocess.CalledProcessError) as error:
        print(f"Không thể hoàn tất lệnh. {error}")
        return 1


if __name__ == "__main__":
    import os as _os, subprocess as _subprocess, sys as _sys

    # Chạy lại bằng Python của .venv nếu có (setup và smoke tự tạo môi trường nên giữ Python hiện tại).
    # So sys.prefix thay vì đường dẫn tệp thực thi: trên macOS/Linux .venv/bin/python là symlink.
    _venv = Path(__file__).resolve().parent / ".venv"
    _venv_python = _venv / ("Scripts/python.exe" if _os.name == "nt" else "bin/python")
    _target = _sys.executable
    if (_venv_python.is_file() and not _os.environ.get("T3D22_VENV_REEXEC")
            and Path(_sys.prefix).resolve() != _venv.resolve()
            and _sys.argv[1:2] not in (["setup"], ["smoke"])):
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
