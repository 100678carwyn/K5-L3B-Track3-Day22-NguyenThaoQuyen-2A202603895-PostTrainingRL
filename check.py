"""Alias for the checkpoint CLI."""

import argparse

from run import main

if __name__ == "__main__":
    import os as _os, subprocess as _subprocess, sys as _sys
    from pathlib import Path as _Path

    # Chạy lại bằng Python của .venv nếu có. So sys.prefix vì .venv/bin/python là symlink trên macOS/Linux.
    _venv = _Path(__file__).resolve().parent / ".venv"
    _venv_python = _venv / ("Scripts/python.exe" if _os.name == "nt" else "bin/python")
    _target = _sys.executable
    if (_venv_python.is_file() and not _os.environ.get("T3D22_VENV_REEXEC")
            and _Path(_sys.prefix).resolve() != _venv.resolve()):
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
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--preflight", action="store_true")
    options.add_argument("--checkpoint")
    args = parser.parse_args()
    raise SystemExit(main(["preflight"] if args.preflight else
                          ["check", args.checkpoint] if args.checkpoint else ["submit-check"]))
