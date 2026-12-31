from pathlib import Path
from ast import literal_eval

root = Path.cwd()
scripts = Path(SPECPATH)
records = literal_eval((root / "build/jarvis_desktop/PKG-00.toc").read_text(encoding="utf-8"))[2]
assert records[-1][0] == "app"
toc = [row for row in records if row[2] != "OPTION"]
toc.insert(-1, ("start_validation", str(scripts / "start_validation.py"), "PYSOURCE"))
for test in ("wizard", "actions", "flow"):
    EXE(
        toc + [(test, str(scripts / (test + ".py")), "PYSOURCE")],
        exclude_binaries=True,
        name=test,
        console=True,
        strip=False,
        upx=False,
    )
