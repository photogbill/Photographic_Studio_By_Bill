"""Run again only the self-tests that failed last time (logs/tests.log), for developers: Run Failed Tests.bat.

Writes logs/tests_failed.log: first what Qt sees on this PC (the font, its size in pixels, the screen's DPI, under the
off-screen platform the tests use and under the normal one), then the tests. A test still running after five minutes
writes where it is stuck to outputs/pytest_logs/stuck_tests.txt (and again every five minutes); none is stopped."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "tests.log"
OUT = ROOT / "logs" / "tests_failed.log"

QT_FACTS = r"""
import os, sys
sys.path.insert(0, r"{root}")
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFontMetrics
app = QApplication([])
from studio.app import theme as T
app.setStyleSheet(T.QSS)
from PySide6.QtWidgets import QLabel
lab = QLabel("x"); lab.ensurePolished()
f = lab.font(); fm = QFontMetrics(f); s = app.primaryScreen()
print(f"platform={{app.platformName()}} font={{f.family()!r}} pt={{f.pointSizeF()}} px={{fm.height()}} "
      f"text_width={{fm.horizontalAdvance('Shadows and highlights 0123456789')}} "
      f"dpi={{s.logicalDotsPerInch():.0f}} ratio={{s.devicePixelRatio()}}")
"""


def failed_tests() -> list:
    if not LOG.exists():
        return []
    out = []
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^(FAILED|ERROR) (\S+)", line)
        if m and "::" in m.group(2) and m.group(2) not in out:
            out.append(m.group(2))
    return out


def main() -> int:
    tests = failed_tests()
    with open(OUT, "w", encoding="utf-8") as fh:
        for plat in ("offscreen", "windows" if os.name == "nt" else "xcb"):
            env = dict(os.environ, QT_QPA_PLATFORM=plat)
            r = subprocess.run([sys.executable, "-c", QT_FACTS.format(root=str(ROOT))], env=env,
                               capture_output=True, text=True, timeout=120)
            fh.write(f"qt {plat}: {(r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else '?'}\n")
        fh.write(f"rerunning {len(tests)} test(s) that failed last time\n")
        fh.flush()
        if not tests:
            fh.write("nothing failed last time (or logs/tests.log is missing)\n")
            return 0
        env = dict(os.environ, STUDIO_TEST_WATCHDOG_S="300")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", "--durations=10"]
                           + tests, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
    print(OUT.read_text(encoding="utf-8", errors="replace")[-3000:])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
