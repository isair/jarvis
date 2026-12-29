#!/usr/bin/env python3
"""Print a read-only OpenRGB device diagnosis.

The project ships a .venv with its dependencies but does not install the
jarvis package, so the script adds src/ to sys.path. If it is started with
another interpreter (for example the system Python), it re-execs into
.venv/bin/python instead of failing on a missing dependency.
"""
import os
import sys
from pathlib import Path


def _ensure_project_runtime() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        import jarvis  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        missing = exc

    venv_python = root / ".venv" / "bin" / "python"
    venv_prefix = (root / ".venv").resolve()
    already_reexeced = os.environ.get("JARVIS_DIAG_BOOTSTRAPPED") == "1"
    if (venv_python.exists()
            and Path(sys.prefix).resolve() != venv_prefix
            and not already_reexeced):
        env = os.environ.copy()
        env["JARVIS_DIAG_BOOTSTRAPPED"] = "1"
        os.execvpe(
            str(venv_python),
            [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]],
            env,
        )

    print(
        f"error: cannot import jarvis from {src}: {missing}",
        file=sys.stderr,
    )
    raise SystemExit(1)


if __name__ == "__main__":
    _ensure_project_runtime()
    from jarvis.rgb.diagnose import main

    raise SystemExit(main())