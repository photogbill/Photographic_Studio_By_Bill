"""Optional features (studio/engine/features.py, the Optional features window and `studio-cli features`): status,
a resumable download from a local file, the converter's --only, and the command line. No internet, no real models;
everything written under the test's own folder (outputs/pytest_tmp)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from studio.engine import features as fx

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def models(tmp_path, monkeypatch):
    d = tmp_path / "models"
    d.mkdir()
    monkeypatch.setattr(fx, "MODELS", str(d))
    return d


def test_every_feature_says_what_it_is_for_and_where_it_comes_from():
    assert {f["id"] for f in fx.FEATURES} == {"sam-large", "sam-tiny", "lama", "depth"}
    for f in fx.FEATURES:
        assert f["best_for"] and f["weak_at"] and f["licence"]          # plan 23.1: best for / weak at
        assert fx.url(f).startswith("https://huggingface.co/") and fx.url(f).endswith(f["path"])


def test_status_follows_the_files(models):
    f = fx.get("sam-large")
    assert fx.status(f) == "not installed"
    (models / (f["file"] + ".part")).write_bytes(b"x")
    assert fx.status(f) == "partly downloaded"
    (models / f["file"]).write_bytes(b"x")
    assert fx.status(f) == "downloaded"
    (models / "sam").mkdir()
    for d in f["done"]:
        (models / d).write_bytes(b"x")
    assert fx.status(f) == "installed"
    assert fx.install("sam-large", say=lambda s: None) == "installed"     # nothing to do: says so, touches nothing


def test_download_resumes_and_lands_whole(models, tmp_path, monkeypatch):
    src = tmp_path / "source.bin"
    data = bytes(range(256)) * 4096                                          # 1 MB, known content
    src.write_bytes(data)
    f = dict(fx.get("lama"))
    monkeypatch.setattr(fx, "url", lambda _f: src.as_uri())
    seen = []
    p = fx.download(f, progress=lambda d, t: seen.append((d, t)), chunk=65536)
    assert open(p, "rb").read() == data
    assert not os.path.exists(p + ".part") and seen and seen[-1][0] == len(data)


def test_a_stopped_download_keeps_what_it_has(models, tmp_path, monkeypatch):
    src = tmp_path / "source.bin"
    src.write_bytes(b"\1" * 300000)
    f = dict(fx.get("depth"))
    monkeypatch.setattr(fx, "url", lambda _f: src.as_uri())
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 2
    with pytest.raises(fx.Cancelled):
        fx.download(f, cancelled=stop, chunk=65536)
    assert os.path.getsize(fx.download_path(f) + ".part") > 0                # kept: Install carries on from there
    assert fx.status(f) == "partly downloaded"


def test_unknown_feature_is_said_plainly():
    with pytest.raises(fx.FeatureError, match="no optional feature"):
        fx.get("sam-huge")


def test_converter_only_refuses_an_unknown_name():
    r = subprocess.run([sys.executable, os.path.join(APP, "tools", "convert_models.py"), "--only", "nonsense"],
                       cwd=APP, capture_output=True, text=True, timeout=120)
    assert r.returncode in (1, 2)                     # 2: unknown name; 1 when no download is present at all
    assert "nonsense" in r.stdout or "No model downloads" in r.stdout


def test_cli_lists_the_features(capsys):
    from studio import cli
    code = cli.main(["features", "list", "--json"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0
    assert {d["id"] for d in out["data"]} == {f["id"] for f in fx.FEATURES}
    assert all(d["status"] in ("installed", "downloaded", "partly downloaded", "not installed") for d in out["data"])
