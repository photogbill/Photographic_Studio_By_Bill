"""Optional features: models too big to ship, installed from inside the Studio (Help is a button, never a .bat).

Bill, 2026-12-11: "make sure studio has a button for anything like that, that can be installed as a feature. Users
won't use the bat files." Each feature here is one model the Studio can run but does not ship. Installing one is the
whole job Convert Models.bat did, plus the download:

    1. download   from the model's own page (Hugging Face), into models\\ beside the app, resumable (<file>.part)
    2. tools      onnx, onnxsim (else onnxslim) and onnxruntime, into the app's own Python, once (pip, no cache)
    3. convert    tools\\convert_models.py --only <id>: the Studio's own format, then checked against the original

Nothing is written to C:\\ or the user profile (the models folder and the app's Python are beside the app). Every
step is logged (logs\\features.log and logs\\convert_models.log). No GUI imports here: the window
(app\\features.py) and the command line (``studio-cli features``) both use this.

Sources (checked 2026-12-11):
  SAM 2.1 ONNX exports: huggingface.co/vietanhdev/segment-anything-2.1-onnx-models (the exports AnyLabeling uses;
      Meta's SAM 2.1, Apache-2.0); sam2.1_hiera_tiny_20260221.zip 111 MB, sam2.1_hiera_large_20260221.zip 768 MB.
  Depth Anything V2 Small: huggingface.co/onnx-community/depth-anything-v2-small, onnx/model.onnx, 99 MB.
  LaMa: huggingface.co/Carve/LaMa-ONNX, lama_fp32.onnx, 208 MB, Apache-2.0.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
import sys
import time
import urllib.request

from .. import paths

log = logging.getLogger("studio.features")

MODELS = os.path.join(str(paths.APP_ROOT), "models")
CONVERTER = os.path.join(str(paths.APP_ROOT), "tools", "convert_models.py")
HF = "https://huggingface.co/{repo}/resolve/main/{path}"

FEATURES = [
    {"id": "sam-large", "name": "SAM 2.1 Large: click-to-select, finest edges",
     "best_for": "Hair, curls, fur, leaves and thin parts: the cleanest outlines for masks and cut-outs.",
     "weak_at": "Slow to look at a photo (about 2 minutes on a desktop CPU, once per photo; clicks after that are "
                "instant). Large to install.",
     "download_mb": 768, "install_minutes": "15 to 45",
     "repo": "vietanhdev/segment-anything-2.1-onnx-models", "path": "sam2.1_hiera_large_20260221.zip",
     "file": "sam2.1_hiera_large_20260221.zip",
     "done": ["sam/sam2.1_large_encoder.npz", "sam/sam2.1_large_decoder.npz"],
     "licence": "Apache-2.0 (Meta's SAM 2.1)"},
    {"id": "sam-tiny", "name": "SAM 2.1 Tiny: click-to-select, fast",
     "best_for": "Quick selections: about 10 seconds to look at a photo.",
     "weak_at": "Softer outlines on hair and thin parts than Large.",
     "download_mb": 111, "install_minutes": "2 to 5",
     "repo": "vietanhdev/segment-anything-2.1-onnx-models", "path": "sam2.1_hiera_tiny_20260221.zip",
     "file": "sam2.1_hiera_tiny_20260221.zip",
     "done": ["sam/sam2.1_tiny_encoder.npz", "sam/sam2.1_tiny_decoder.npz"],
     "licence": "Apache-2.0 (Meta's SAM 2.1)"},
    {"id": "lama", "name": "LaMa: Retouch > Fill",
     "best_for": "Filling large areas (a sign, a person, a wire) with believable surroundings.",
     "weak_at": "Faces and fine repeating patterns; small spots are better healed.",
     "download_mb": 208, "install_minutes": "3 to 10",
     "repo": "Carve/LaMa-ONNX", "path": "lama_fp32.onnx", "file": "lama_fp32.onnx",
     "done": ["inpaint/lama.npz"], "licence": "Apache-2.0"},
    {"id": "depth", "name": "Depth Anything V2 Small: depth masks and maps",
     "best_for": "Masks by distance and depth maps from a single photo (estimated, amber).",
     "weak_at": "An estimate: glass, mirrors and flat pictures fool it. Measured depth (Dual Pixel, focus stacks) "
                "is better where you have it.",
     "download_mb": 99, "install_minutes": "2 to 5",
     "repo": "onnx-community/depth-anything-v2-small", "path": "onnx/model.onnx", "file": "model.onnx",
     "done": ["depth/depth_anything_v2_small.npz"], "licence": "Apache-2.0"},
]
BY_ID = {f["id"]: f for f in FEATURES}
TOOLS = (("onnx", ["onnx"]), ("onnxsim", ["onnxsim", "onnxslim"]), ("onnxruntime", ["onnxruntime"]))


class FeatureError(Exception):
    """A step that could not be done, in plain words for the person."""


class Cancelled(Exception):
    pass


def _log_setup() -> None:
    if not any(isinstance(h, logging.FileHandler) for h in log.handlers):
        try:
            os.makedirs(str(paths.LOGS), exist_ok=True)
            h = logging.FileHandler(os.path.join(str(paths.LOGS), "features.log"), encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            log.addHandler(h)
            log.setLevel(logging.INFO)
        except OSError:
            pass


def get(fid: str) -> dict:
    if fid not in BY_ID:
        raise FeatureError(f"no optional feature called {fid!r}; there are: {', '.join(BY_ID)}")
    return BY_ID[fid]


def download_path(f: dict) -> str:
    return os.path.join(MODELS, f["file"])


def url(f: dict) -> str:
    return HF.format(repo=f["repo"], path=f["path"])


def status(f: dict) -> str:
    """'installed' | 'downloaded' (ready to convert) | 'partly downloaded' | 'not installed'."""
    if all(os.path.exists(os.path.join(MODELS, *d.split("/"))) for d in f["done"]):
        return "installed"
    if os.path.exists(download_path(f)):
        return "downloaded"
    if os.path.exists(download_path(f) + ".part"):
        return "partly downloaded"
    return "not installed"


def listing() -> list[dict]:
    return [{k: f[k] for k in ("id", "name", "best_for", "weak_at", "download_mb", "install_minutes", "licence")}
            | {"status": status(f), "source": url(f)} for f in FEATURES]


def missing_tools() -> list[str]:
    return [pkg for pkg, mods in TOOLS if not any(importlib.util.find_spec(m) for m in mods)]


def _writable(folder: str) -> bool:
    try:
        os.makedirs(folder, exist_ok=True)
        probe = os.path.join(folder, ".write_test")
        with open(probe, "w") as fh:
            fh.write("ok")
        os.remove(probe)
        return True
    except OSError:
        return False


def download(f: dict, progress=None, cancelled=lambda: False, chunk: int = 1 << 20) -> str:
    """Download the feature's file into models\\ (resuming a .part file). progress(done_bytes, total_bytes)."""
    _log_setup()
    dst = download_path(f)
    if os.path.exists(dst):
        return dst
    if not _writable(MODELS):
        raise FeatureError(f"the Studio cannot write to its models folder ({MODELS}). Install the Studio into a "
                           "folder you can write to, or run it once as administrator to add features.")
    part = dst + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url(f), headers={"User-Agent": "PhotographicStudio"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    log.info("download %s from %s (resuming at %d)", f["id"], url(f), have)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except Exception as e:                                   # no internet is expected, not a fault (rule 6)
        raise FeatureError(f"the download could not start ({e}). Check the internet connection and try again; "
                           "what was downloaded so far is kept.") from e
    with resp:
        if have and getattr(resp, "status", 200) != 206:     # the server would not resume: start again
            have = 0
        total = have + int(resp.headers.get("Content-Length") or 0)
        with open(part, "ab" if have else "wb") as out:
            done = have
            while True:
                if cancelled():
                    raise Cancelled()
                buf = resp.read(chunk)
                if not buf:
                    break
                out.write(buf)
                done += len(buf)
                if progress:
                    progress(done, total)
    if total and os.path.getsize(part) < total:
        raise FeatureError("the download stopped early; press Install again to carry on from where it stopped.")
    os.replace(part, dst)
    log.info("download %s done: %d bytes", f["id"], os.path.getsize(dst))
    return dst


def _run(cmd: list[str], say, cancelled) -> int:
    """Run a step as its own program, passing each line it prints to say(); returns its exit code."""
    env = dict(os.environ, PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUTF8="1",
               PYTHONUNBUFFERED="1")
    tmp = os.path.join(str(paths.CACHE), "tmp")
    os.makedirs(tmp, exist_ok=True)
    env["TEMP"] = env["TMP"] = tmp                            # nothing in the user profile (rule 4)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.Popen(cmd, cwd=str(paths.APP_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", creationflags=flags)
    for line in p.stdout:
        line = line.rstrip()
        if line:
            say(line.strip())
            log.info("  %s", line)
        if cancelled():
            p.kill()
            raise Cancelled()
    return p.wait()


def install_tools(say=print, cancelled=lambda: False) -> None:
    _log_setup()
    for pkg in missing_tools():
        say(f"Adding the converter's tools: {pkg} (one time only)...")
        rc = _run([sys.executable, "-m", "pip", "install", pkg], lambda s: None, cancelled)
        if rc != 0 and pkg == "onnxsim":
            say("onnxsim would not install here; adding onnxslim instead...")
            rc = _run([sys.executable, "-m", "pip", "install", "onnxslim"], lambda s: None, cancelled)
        importlib.invalidate_caches()
        if rc != 0:
            raise FeatureError(f"{pkg} could not be added to the Studio's Python (details: logs\\features.log). "
                               "Check the internet connection and try again.")


def install(fid: str, say=print, progress=None, cancelled=lambda: False) -> str:
    """Download, add the tools, convert and check one feature. Returns its new status."""
    _log_setup()
    f = get(fid)
    log.info("---- install %s (status %s)", fid, status(f))
    if status(f) == "installed":
        say(f"{f['name']} is already installed.")
        return "installed"
    if not os.path.exists(download_path(f)):
        say(f"Downloading {f['file']} (about {f['download_mb']} MB) from huggingface.co/{f['repo']}...")
        download(f, progress, cancelled)
    install_tools(say, cancelled)
    say(f"Converting for the Studio and checking it (about {f['install_minutes']} minutes; the Studio can be used "
        "meanwhile)...")
    rc = _run([sys.executable, CONVERTER, "--only", fid], say, cancelled)
    st = status(f)
    if rc != 0 or st != "installed":
        raise FeatureError(f"the conversion did not finish (details: logs\\convert_models.log). The download is "
                           "kept: press Install again to retry without downloading it again.")
    log.info("---- install %s done", fid)
    return st
