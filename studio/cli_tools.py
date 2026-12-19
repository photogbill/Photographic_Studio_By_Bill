"""studio-cli, the tool commands: every editing tool of the Studio from the command line (docs/CLI.md).

Made for programs rather than people: the RPG Forge, Claude, and anybody's scripts. The photographer's own commands
(develop, import, calibrate ...) stay in cli.py; these are added to the same ``python -m studio`` runner.

    edit         any photo or picture + any settings -> a finished file (the recipe is the Edit, as JSON)
    clean, relight, colourize, restore, jpeg-repair, descreen, negative, infrared      one tool each (edit + a preset)
    match        give pictures the colour of a reference picture, or of a saved look profile
    look-profile measure a look profile from one or more reference pictures
    depth        the depth map, surface normals, a coloured view, or depth layers (RGBA) for parallax
    cutout       a subject cut out with a soft edge (RGBA), or its mask alone
    find         what the Studio can find in a picture, as data (faces, people, dust, flare, crops, colour statistics)
    stack        focus | superres | pano: frames in, one linear result out; focus --make surface: the surface
                 mosaic: hand-held views of a flat surface stitched into game surfaces with their height
                 files for games (colour, height, normal, confidence, agreement, JSON)
    dualpixel    the files a Dual Pixel RAW can make (depth, halves, highlight recovery, 3-D views, a surface)
    schema       every setting, its default and what it does, as JSON (read this first)
    looks        the looks on this PC
    batch        many of the commands above in one run (no start-up cost per picture)

The contract (the same for every command here):
  * ``--json``: standard output carries exactly one JSON object, on one line; progress goes to standard error.
    ``--result FILE`` writes the same object to a file.  {"ok", "command", "version", "outputs": [...],
    "problems": [...], "notes": [...], "seconds"}.  Exit code 0 = everything worked, 1 = something failed,
    2 = the command line itself was wrong.
  * nothing is ever written under the name of a picture, and no file the Studio did not write is replaced
    (io/export.free_target): the path actually written is the one in the JSON.
  * settings are checked: a mistyped name is an error that names the nearest real ones, never silently ignored.
  * results are deterministic: the same picture and the same recipe give the same pixels.
No Qt here (rule 2.2).
"""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import json
import logging
import os
import sys
import time

import numpy as np

from . import __version__, log as slog, paths

log = slog.get("cli.tools")

PROGRESS = None                 # set by the MCP server for one call: a function given each progress line
CALLER = None                   # "claude" while the MCP server runs a call (who made a figure edit)
RECIPE_MARK = "studio_recipe"
PROFILE_MARK = "studio_look_profile"


class Usage(Exception):
    """The command line (or a recipe) asks for something that does not exist: said plainly, exit code 2."""


# ====================================================================================================== one run
class Run:
    """What one command did: collected as it goes, printed (or returned to ``batch``) at the end."""

    def __init__(self, a, command: str, quiet: bool = False):
        self.a = a
        self.json = bool(getattr(a, "json", False)) or quiet
        self.quiet = quiet
        self.t0 = time.perf_counter()
        self.taken: set = set()
        self.usage = False
        self.res = {"ok": True, "command": command, "version": __version__, "outputs": [], "problems": [],
                    "notes": []}

    def say(self, text: str) -> None:
        print(text, file=sys.stderr if self.json else sys.stdout, flush=True)
        if PROGRESS is not None:
            try:
                PROGRESS(text)
            except Exception:                              # noqa: BLE001  (progress is a courtesy, never a failure)
                pass

    def note(self, text: str) -> None:
        self.res["notes"].append(text)
        self.say("      " + text)

    def output(self, **d) -> dict:
        self.res["outputs"].append(d)
        if d.get("output"):
            self.say(f"      wrote {d['output']}")
        return d

    def problem(self, text: str, path: str | None = None, exc: BaseException | None = None) -> None:
        d = {"text": text}
        if path:
            d["input"] = path
        if exc is not None and not isinstance(exc, Usage) and not slog.expected_problem(exc):
            slog.log_exception(text, log)
            rep = slog.save_error_report(text)
            if rep:
                d["error_report"] = str(rep)
        self.res["problems"].append(d)
        self.say(f"      PROBLEM: {text}")

    def finish(self) -> dict:
        self.res["ok"] = not self.res["problems"]
        self.res["seconds"] = round(time.perf_counter() - self.t0, 2)
        return self.res

    @property
    def code(self) -> int:
        return 2 if self.usage else (0 if not self.res["problems"] else 1)


def console_to_stderr() -> None:
    """With --json, standard output is the result alone: the log's console lines move to standard error."""
    for h in logging.getLogger(slog.LOG_NAME).handlers:
        if type(h) is logging.StreamHandler:              # the console line only (not the log file, not a test capture)
            h.setStream(sys.stderr)


def plain(v, full: bool = False, depth: int = 0):
    """Anything -> JSON-ready. Without ``full``, bulky things (bitmaps, long point lists) become a short summary,
    so a result stays readable and small."""
    if isinstance(v, dict):
        return {str(k): plain(x, full, depth + 1) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        if full or v.size <= 64:
            return plain(v.tolist(), full, depth + 1)
        return {"array": list(v.shape), "min": float(v.min()), "max": float(v.max())}
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, (list, tuple)):
        if not full and len(v) > 64:
            return {"count": len(v), "first": plain(list(v[:3]), full, depth + 1)}
        return [plain(x, full, depth + 1) for x in v]
    if isinstance(v, str):
        return v if full or len(v) <= 2000 else f"<{len(v)} characters>"
    if isinstance(v, float):
        return round(v, 6)
    if v is None or isinstance(v, (bool, int)):
        return v
    if dataclasses.is_dataclass(v):
        return plain(dataclasses.asdict(v), full, depth + 1)
    return str(v)


# ====================================================================================================== pictures in
def collect(items, recursive: bool = False) -> list:
    """Files and folders -> the raws and pictures (TIFF / JPEG / PNG) in them, in name order, each once."""
    from .engine import RAW_EXTENSIONS, SCAN_EXTENSIONS
    from .cli import SKIP_DIRS
    ok = tuple(RAW_EXTENSIONS) + tuple(SCAN_EXTENSIONS)
    out = []
    for it in items or []:
        it = str(it).strip().strip('"')
        if os.path.isdir(it):
            if recursive:
                for root, dirs, files in os.walk(it):
                    dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                    out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(ok)]
            else:
                out += [os.path.join(it, f) for f in sorted(os.listdir(it)) if f.lower().endswith(ok)]
        elif os.path.isfile(it):
            out.append(it)
        else:
            raise Usage(f"not found: {it}")
    seen, uniq = set(), []
    for p in out:
        k = os.path.normcase(os.path.abspath(p))
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


# ====================================================================================================== settings
def _nested_types() -> dict:
    """{field name: dataclass} for the Edit's grouped settings (light, colour, tone ...)."""
    from .engine.pipeline.edit import Edit
    e = Edit()
    return {f: type(getattr(e, f)) for f in Edit.__dataclass_fields__ if dataclasses.is_dataclass(getattr(e, f))}


def _near(name: str, names) -> str:
    m = difflib.get_close_matches(name, list(names), 3, 0.5)
    return f" Did you mean: {', '.join(m)}?" if m else ""


def check_keys(part: dict) -> None:
    """A recipe's names must exist: a typo is an error, never a setting that silently did nothing."""
    from .engine.pipeline.edit import Edit
    if not isinstance(part, dict):
        raise Usage("a recipe is a JSON object of settings, e.g. {\"light\": {\"shadows\": 30}}")
    nested = _nested_types()
    for k, v in part.items():
        if k not in Edit.__dataclass_fields__:
            raise Usage(f"no setting called {k!r}.{_near(k, Edit.__dataclass_fields__)} "
                        f"('schema' lists every setting.)")
        if k in nested:
            if not isinstance(v, dict):
                raise Usage(f"{k!r} is a group of settings: give it as {k}.NAME=value. Its settings: "
                            f"{', '.join(nested[k].__dataclass_fields__)}")
            for kk in v:
                if kk not in nested[k].__dataclass_fields__:
                    raise Usage(f"no setting called {k}.{kk}.{_near(kk, nested[k].__dataclass_fields__)} "
                                f"Settings of {k}: {', '.join(nested[k].__dataclass_fields__)}")


def merge(base: dict, part: dict) -> dict:
    for k, v in part.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            merge(base[k], v)
        else:
            base[k] = v
    return base


def apply_partial(edit, part: dict):
    from .engine.pipeline.edit import Edit
    check_keys(part)
    return Edit.from_dict(merge(edit.to_dict(), json.loads(json.dumps(part))))


def diff(default, d):
    """What ``d`` changes from ``default`` (nested): a recipe holds only what was set, so it stays short and a
    later version's new defaults still apply."""
    if isinstance(d, dict) and isinstance(default, dict):
        out = {}
        for k, v in d.items():
            if k not in default:
                out[k] = v
            elif v != default[k]:
                out[k] = diff(default[k], v)
        return out
    return d


def recipe_of(edit) -> dict:
    from .engine.pipeline.edit import Edit
    d = diff(Edit().to_dict(), edit.to_dict())
    d.pop("stage_versions", None)
    return d


def parse_set(text: str) -> dict:
    """'light.shadows=30' -> {"light": {"shadows": 30}}. The value is JSON when it parses (numbers, true, lists,
    objects), else text."""
    key, eq, val = text.partition("=")
    if not eq or not key.strip():
        raise Usage(f"--set wants NAME=VALUE, e.g. --set light.shadows=30 (got {text!r})")
    try:
        v = json.loads(val)
    except ValueError:
        v = val
    out = v
    for part in reversed(key.strip().split(".")):
        out = {part: out}
    return out


def load_recipe(spec: str) -> tuple:
    """A recipe from a file or inline JSON -> (settings, export options). Reads a recipe written by --save-recipe,
    a bare JSON object of settings, or a photo's own .psb.json sidecar (its master edit)."""
    s = spec.strip()
    if s.startswith("{"):
        try:
            d = json.loads(s)
        except ValueError as e:
            raise Usage(f"--recipe: that JSON does not parse ({e})") from None
    else:
        if not os.path.isfile(s):
            raise Usage(f"--recipe: no file {s}")
        try:
            with open(s, encoding="utf-8") as fh:
                d = json.load(fh)
        except ValueError as e:
            raise Usage(f"--recipe: {s} is not JSON ({e})") from None
    if not isinstance(d, dict):
        raise Usage("--recipe: a recipe is a JSON object")
    if "edit" in d and (RECIPE_MARK in d or "app" in d or "format" in d):
        part = dict(d.get("edit") or {})
        if "app" in d:                                   # a sidecar holds the whole edit: keep only what it set
            from .engine.pipeline.edit import Edit
            part = recipe_of(Edit.from_dict(part))
        return part, dict(d.get("export") or {})
    return d, {}


EXPORT_KEYS = ("format", "space", "bits", "quality", "long_edge", "compression", "sharpen_for")


def make_spec(a, path: str, export: dict | None = None):
    """The export settings: what the command line says, else the recipe's, else by the kind of picture (a raw:
    16-bit Adobe RGB TIFF, Bill's rule for photographs; any other picture: 8-bit sRGB PNG, what a game wants)."""
    from .engine import ExportSpec, RAW_EXTENSIONS
    export = export or {}
    raw = path.lower().endswith(tuple(RAW_EXTENSIONS))
    d = {"format": "tiff", "space": "adobergb", "bits": 16} if raw else {"format": "png", "space": "srgb", "bits": 8}
    of = getattr(a, "out_file", None)
    if of:
        ext = os.path.splitext(of)[1].lower()
        fmt = {".tif": "tiff", ".tiff": "tiff", ".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg",
               ".fits": "fits", ".fit": "fits"}.get(ext)
        if fmt is None:
            raise Usage(f"--out-file: the name must end in .tif, .png, .jpg or .fits (got {of})")
        d["format"] = fmt
    for k in EXPORT_KEYS:
        if export.get(k) is not None:
            d[k] = export[k]
    for k in EXPORT_KEYS:
        v = getattr(a, k, None)
        if v is not None:
            d[k] = v
    if getattr(a, "preview", None):
        d.update(format="jpeg", space="srgb", bits=8, long_edge=None)
        d.setdefault("quality", 90)
    spec = ExportSpec(**{k: v for k, v in d.items() if k in ExportSpec.__dataclass_fields__})
    try:
        spec.validate()
    except ValueError as e:
        raise Usage(str(e)) from None
    return spec


def out_dir_of(a) -> str:
    d = getattr(a, "out", None) or str(paths.get("OUTPUTS") / "cli")
    os.makedirs(d, exist_ok=True)
    return d


def target(run: Run, a, src: str, spec, extra: str = "", ext: str | None = None) -> str:
    """Where a result goes: --out-file as given, else NAME[_extra]_Studio.ext in --out (default outputs/cli beside
    the app). Never the picture itself, never over a file the Studio did not write."""
    from .engine.io.export import EXT, export_name, free_target
    of = getattr(a, "out_file", None)
    if of and not os.path.isabs(of) and not os.path.dirname(of) and getattr(a, "out", None):
        of = os.path.join(a.out, of)                 # a bare name given with --out goes in --out (2026-11-22: it went
                                                     # to the current folder, which for the MCP server is system32)
    tag = "".join(c if c.isalnum() or c in "-." else "_" for c in (getattr(a, "tag", None) or "")).strip("_")
    extra = "_".join(x for x in (tag, extra) if x) if not (of and not extra) else extra
    if of and not extra:
        os.makedirs(os.path.dirname(os.path.abspath(of)) or ".", exist_ok=True)
        p = os.path.abspath(of)
    else:
        name = export_name(src, spec, extra)
        if ext:
            name = os.path.splitext(name)[0] + ext
        elif of:
            name = os.path.splitext(os.path.basename(of))[0] + "_" + extra + EXT[spec.format]
        p = os.path.join(os.path.dirname(os.path.abspath(of)) if of else out_dir_of(a), name)
    return free_target(p, src, run.taken)


def scale_for(a, image, edit) -> float:
    """The render scale asked for: --scale, or --preview N (long edge N, the fast path). 1.0 = full size."""
    from . import engine
    if getattr(a, "preview", None):
        return min(1.0, float(a.preview) / max(engine.output_size(image, edit)))
    s = getattr(a, "scale", None)
    if s is None:
        return 1.0
    if not 0.02 <= s <= 1.0:
        raise Usage("--scale is between 0.02 and 1")
    return float(s)


def render_out(image, edit, spec, scale: float = 1.0) -> np.ndarray:
    """The finished picture as the export would write it (display-referred linear ProPhoto), resized and output
    sharpened as the export settings say."""
    from . import engine
    arr = engine.render(image, edit) if scale >= 1.0 else engine.render(image, edit, scale=scale)
    if spec.long_edge:
        h, w = arr.shape[:2]
        k = spec.long_edge / max(h, w)
        if k < 1:
            from .engine.pipeline.pipeline import resize
            arr = resize(np.ascontiguousarray(arr), max(1, round(w * k)), max(1, round(h * k)))
    if spec.sharpen_for != "none":
        from .engine.io.export import output_sharpen
        arr = output_sharpen(arr, spec)
    return arr


# ====================================================================================================== files out
def write_png_any(path: str, arr: np.ndarray, icc_bytes: bytes | None = None, meta: dict | None = None) -> str:
    """PNG with 1, 2, 3 or 4 channels, 8 or 16 bits, with the Studio's mark (engine/io/export.write_png_any)."""
    from .engine.io.export import write_png_any as w
    return w(path, arr, icc_bytes, meta)


def write_rgba(path: str, img_pp: np.ndarray, alpha: np.ndarray, spec, meta: dict | None = None) -> str:
    """Picture + alpha (0..1, straight, not premultiplied) -> RGBA PNG, or 16-bit RGBA TIFF when the name ends
    .tif."""
    from .engine.color import icc
    from .engine.io.export import to_output
    rgb = to_output(np.ascontiguousarray(img_pp, np.float32), spec)
    top = 65535.0 if rgb.dtype == np.uint16 else 255.0
    al = np.clip(np.rint(np.clip(alpha, 0.0, 1.0) * top), 0, top).astype(rgb.dtype)
    rgba = np.concatenate([rgb, al[..., None]], axis=2)
    if path.lower().endswith((".tif", ".tiff")):
        import tifffile
        tmp = path + ".partial"
        tifffile.imwrite(tmp, rgba, photometric="rgb", extrasamples=["unassalpha"],
                         software=f"Photographic Studio By Bill {__version__}",
                         extratags=[(34675, 7, None, icc.profile_bytes(spec.space), True)])
        os.replace(tmp, path)
        return path
    return write_png_any(path, rgba, icc.profile_bytes(spec.space), meta)


# ====================================================================================================== the edit
def _match_target(a, run: Run):
    """The colour statistics --match / --to aims at: measured once from the reference picture, or read from a look
    profile (look-profile). Kept on the run, so a folder of pictures measures the reference once."""
    spec = getattr(a, "match", None)
    if not spec:
        return None
    hit = getattr(run, "_target", None)
    if hit is not None:
        return hit
    from . import engine
    from .engine.local import colourmatch as cm
    if spec.lower().endswith(".json"):
        try:
            with open(spec, encoding="utf-8") as fh:
                d = json.load(fh)
            t = np.asarray(d["stats"], float)
            assert t.shape == (len(cm.STATS),)
        except Exception:                                 # noqa: BLE001
            raise Usage(f"--match: {spec} is not a look profile (make one with: look-profile PICTURES --save "
                        f"FILE.json)") from None
        run.note(f"matching to the look profile {d.get('name') or os.path.basename(spec)}")
    else:
        if not os.path.isfile(spec):
            raise Usage(f"--match: no file {spec}")
        ref = engine.open(spec)
        t = picture_stats(ref, engine.load_edit(spec) if getattr(a, "match_sidecar", False) else engine.Edit())
        ref.drop_cache()
    run._target = t
    return t


def picture_stats(image, edit, size: int = 320) -> np.ndarray:
    """The nine colour statistics colour match works with (local/colourmatch.STATS), from a small render."""
    from . import engine
    from .engine.local import colourmatch as cm
    s = min(0.5, size / float(max(engine.output_size(image, edit))))
    return cm.stats(engine.render(image, edit, scale=s))


def match_to(image, edit, target, amount: float = 1.0, size: int = 320):
    """Colour match to a target's statistics (the engine's colour_match_solve, with the target given). Returns
    (edit, report)."""
    from . import engine
    from .engine.local import colourmatch as cm
    from .engine.pipeline.pipeline import wb_multipliers
    sc = min(0.5, size / float(max(engine.output_size(image, edit))))
    base = wb_multipliers(image, edit)
    p, rep = cm.solve(lambda e: engine.render(image, e, scale=sc), edit, np.asarray(target, float), base, log=log)
    rep["text"] = cm.describe(p)
    return engine.colour_match_apply(edit, p, base, amount, image), rep


def build_edit(image, path: str, a, run: Run, preset=None):
    """The settings for one picture, in this order (later wins): the photo's own sidecar (--use-sidecar), Make it
    good (--auto), a look (--look), recipes (--recipe, in the order given), the command's own tool, --set, then
    what has to be measured on the picture itself (lens fixes, a negative's film base, the infrared start, and
    last the colour match, which is solved on everything before it). Returns (Edit, export options)."""
    from . import engine
    edit = engine.load_edit(path) if getattr(a, "use_sidecar", False) else engine.Edit()
    export: dict = {}
    if getattr(a, "auto", False):
        edit, notes = engine.make_it_good(image, edit)
        run.note("make it good: " + "; ".join(notes))
    if getattr(a, "look", None):
        from .engine.presets import looks
        lk = looks.find_look(a.look)
        if lk is None:
            raise Usage(f"no look called {a.look!r}. Looks: {', '.join(x['name'] for x in looks.list_looks())}")
        edit = looks.apply_look(edit, lk)
    for r in getattr(a, "recipe", None) or []:
        part, ex = load_recipe(r)
        edit = apply_partial(edit, part)
        export.update(ex)
    if preset is not None:
        part = preset(a)
        if part:
            edit = apply_partial(edit, part)
    for s in getattr(a, "set", None) or []:
        edit = apply_partial(edit, parse_set(s))
    if getattr(a, "fix_lens", False):
        from .engine.lens.fix import fix_lens
        edit, rep = fix_lens(image, edit)
        for r in rep:
            run.note(f"{r['what']}: {r['text']}")
    kind = getattr(a, "negative_kind", None)
    if kind:
        edit.film = engine.film_measure(image, edit, kind)
        run.note(f"{kind} negative: film base and density range measured on this frame")
    if getattr(a, "cmd", "") == "infrared":
        from .engine.color import infrared as irm
        _need_raw(image, "infrared")
        edit, rep = irm.start(image, edit, None if a.filter in (None, "auto") else a.filter)
        run.note(f"infrared: {irm.sentence(rep['guess'])} {rep.get('wb', '')}".strip())
        if a.preset:
            edit = irm.apply_preset(image, edit, a.preset, a.strength)
        for s in getattr(a, "set", None) or []:            # what was typed still wins over the start
            edit = apply_partial(edit, parse_set(s))
    target = _match_target(a, run)
    if target is not None:
        edit, rep = match_to(image, edit, target, getattr(a, "match_amount", 1.0))
        run.note(f"colour match: {rep['text']} (distance {rep['start']:.3f} -> {rep['end']:.3f})")
    return edit, export


def _save_recipe(a, run: Run, edit, export: dict) -> None:
    """The recipe holds the settings, and only the export options that were asked for (so the same recipe still
    gives a raw its TIFF and a game picture its PNG)."""
    p = getattr(a, "save_recipe", None)
    if not p or getattr(run, "_recipe_saved", False):
        return
    ex = dict(export or {})
    ex.update({k: getattr(a, k) for k in EXPORT_KEYS if getattr(a, k, None) is not None})
    doc = {RECIPE_MARK: 1, "app_version": __version__, "edit": recipe_of(edit), "export": ex}
    os.makedirs(os.path.dirname(os.path.abspath(p)) or ".", exist_ok=True)
    tmp = p + ".partial"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
    os.replace(tmp, p)
    run._recipe_saved = True
    run.res["recipe"] = os.path.abspath(p)
    run.say(f"      recipe saved: {p}")


def each_picture(a, run: Run, work) -> None:
    """Open every input in turn and hand it to ``work(image, path)``; one picture's failure does not stop the
    others, and no picture's caches outlive it."""
    from . import engine
    files = collect(a.inputs, getattr(a, "recursive", False))
    if not files:
        raise Usage("no pictures found in what was given")
    if getattr(a, "out_file", None) and len(files) > 1:
        raise Usage("--out-file names one result: give one picture, or use --out FOLDER")
    for i, f in enumerate(files, 1):
        run.say(f"[{i}/{len(files)}] {os.path.basename(f)}")
        img = None
        try:
            img = engine.open(f)
            work(img, f)
        except Usage:
            raise
        except Exception as e:                            # noqa: BLE001  (said, reported, and the batch goes on)
            run.problem(f"{os.path.basename(f)}: {e}", f, e)
        finally:
            if img is not None:
                img.drop_cache()
            del img


def cmd_edit(a, run: Run, preset=None) -> None:
    from . import engine

    def work(img, f):
        t0 = time.perf_counter()
        edit, export = build_edit(img, f, a, run, preset)
        spec = make_spec(a, f, export)
        _save_recipe(a, run, edit, export)
        if getattr(a, "save_sidecar", False):
            engine.save_edit(f, edit)
        if getattr(a, "dry_run", False):
            run.output(input=f, edit=recipe_of(edit), size=list(engine.output_size(img, edit)))
            return
        arr = render_out(img, edit, spec, scale_for(a, img, edit))
        p = target(run, a, f, spec, "Preview" if getattr(a, "preview", None) else "")
        from .engine.io.export import write
        write(p, arr, spec, engine.export_metadata(img, edit))
        run.output(input=f, output=p, width=int(arr.shape[1]), height=int(arr.shape[0]), format=spec.format,
                   space=spec.space, bits=spec.bits, seconds=round(time.perf_counter() - t0, 2))

    each_picture(a, run, work)


# ------------------------------------------------------------------------------------------ one-tool presets
def _p_clean(a):
    from .engine.pipeline.edit import Denoise
    d = {"enabled": True, "luma": round(Denoise().luma * a.strength, 3),
         "chroma": round((a.chroma if a.chroma is not None else Denoise().chroma) * a.strength, 3),
         "grain": a.keep_grain, "auto": bool(getattr(a, "auto_strength", False))}
    if d["auto"]:                                  # the photo chooses; --strength leans from its choice
        d["lean"] = round(float(a.strength), 3)
    if a.method:
        d["method"] = a.method
    return {"denoise": d}


def _p_relight(a):
    return {"relight": {"amount": a.amount, "azimuth": a.azimuth, "elevation": a.elevation, "soft": a.soft}}


def _p_colourize(a):
    return {"colourize": {"on": True, "amount": a.amount, "warm": a.warm, "tint": a.tint}}


def _p_restore(a):
    d = {}
    if a.scratches is not None:
        d["scratches"] = {"on": True, "amount": a.scratches, "size": a.scratch_size}
    if a.stains is not None:
        d["stains"] = {"on": True, "amount": a.stains}
    if a.descreen is not None:
        d["halftone"] = {"on": True, "amount": a.descreen}
    if a.jpeg:
        d["jpeg"] = {"on": True}
    if a.colourize is not None:
        d["colourize"] = {"on": True, "amount": a.colourize}
    if not d:
        raise Usage("restore: say what to repair: --scratches, --stains, --descreen, --jpeg and/or --colourize")
    return d


PRESETS = {
    "clean": _p_clean, "relight": _p_relight, "colourize": _p_colourize, "restore": _p_restore,
    "jpeg-repair": lambda a: {"jpeg": {"on": True}},
    "descreen": lambda a: {"halftone": {"on": True, "amount": a.amount}},
    "negative": lambda a: None, "infrared": lambda a: None, "match": lambda a: None,
}


# ------------------------------------------------------------------------------------------ look profiles
def cmd_look_profile(a, run: Run) -> None:
    from . import engine
    from .engine.local import colourmatch as cm
    files = collect(a.inputs, a.recursive)
    if not files:
        raise Usage("look-profile: no pictures found")
    rows = []
    for f in files:
        try:
            img = engine.open(f)
            rows.append(picture_stats(img, engine.load_edit(f) if a.use_sidecar else engine.Edit()))
            img.drop_cache()
        except Exception as e:                            # noqa: BLE001
            run.problem(f"{os.path.basename(f)}: {e}", f, e)
    if not rows:
        return
    stats = np.mean(np.asarray(rows, float), axis=0)
    doc = {PROFILE_MARK: 1, "name": a.name or os.path.splitext(os.path.basename(a.save))[0],
           "stats": [round(float(v), 6) for v in stats], "stat_names": list(cm.STATS),
           "sources": [os.path.basename(f) for f in files], "pictures": len(rows), "app_version": __version__}
    os.makedirs(os.path.dirname(os.path.abspath(a.save)) or ".", exist_ok=True)
    tmp = a.save + ".partial"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    os.replace(tmp, a.save)
    run.output(output=os.path.abspath(a.save), kind="look_profile", pictures=len(rows),
               stats=dict(zip(cm.STATS, doc["stats"])))


# ====================================================================================================== depth
class NotInstalled(OSError):
    """A tool's model file is not on this PC: said plainly (an OSError, so no error report is written)."""


class NotPossible(OSError):
    """The tool cannot work on this kind of picture (infrared needs a raw): said plainly, no error report."""


def _need_raw(image, what: str) -> None:
    from . import engine
    if engine.is_scan_image(image):
        raise NotPossible(f"{what} works on raw files only (it measures the sensor's own channels)")


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _resize(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    from .engine.pipeline.pipeline import resize
    a = np.ascontiguousarray(arr, np.float32)
    if a.ndim == 2:
        return resize(np.repeat(a[..., None], 3, axis=2), w, h)[..., 0]
    return resize(a, w, h)


def depth_display(image, edit, scale: float = 1.0) -> np.ndarray:
    """The depth map as the finished picture shows it (crop, rotation and geometry applied), 0..1, near = 1,
    the same size as render(scale=scale). Estimated from one picture (Depth Anything V2): amber, not measured."""
    from .engine.local import depth as dp
    from .engine.pipeline.edit import Edit
    from .engine.pipeline.pipeline import depth_shape, render_mask
    if not dp.available():
        raise NotInstalled("the depth model is not installed (the Studio's Optional features, or: features "
                           "install depth)")
    shp = depth_shape(image, edit)
    shp["raw"] = True
    e = Edit.from_dict(edit.to_dict())
    e.masks = [{"name": "depth", "enabled": True, "adjust": {}, "shapes": [shp]}]
    e.composite = None
    return np.clip(render_mask(image, e, 0, scale), 0.0, 1.0)


def depth_layers(D: np.ndarray, n: int, cuts=None, feather: float = 0.02) -> tuple:
    """Split a depth map into ``n`` soft layers, far to near. Returns (alphas, bounds): the alphas sum to 1 at
    every pixel, so the layers laid over each other in order give the picture back exactly."""
    if cuts:
        cuts = sorted(float(c) for c in cuts)
        if len(cuts) != n - 1 or not all(0.0 < c < 1.0 for c in cuts):
            raise Usage(f"--cuts: {n} layers need {n - 1} depth values between 0 and 1 (near = 1)")
    else:
        cuts = [float(np.quantile(D, k / n)) for k in range(1, n)]
    f = max(float(feather), 1e-4)
    steps = [np.ones_like(D)] + [_smooth((D - (c - f)) / (2 * f)) for c in cuts] + [np.zeros_like(D)]
    alphas = [steps[i] - steps[i + 1] if i == 0 else np.minimum(steps[i], 1.0) - steps[i + 1] for i in range(n)]
    alphas = [np.clip(a, 0.0, 1.0) for a in alphas]
    return alphas, [0.0] + cuts + [1.0]


def fill_behind(rgb: np.ndarray, hole: np.ndarray, size: int = 768, method: str = "auto") -> tuple:
    """A background plate: what is in ``hole`` (everything nearer) rebuilt from the surroundings with the Studio's
    Fill (LaMa when installed, else PatchMatch), on a small copy, then laid into the hole at full size. Invented
    picture (amber): it is only ever seen through the gaps parallax opens."""
    from scipy.ndimage import binary_dilation, gaussian_filter
    from .engine.local import fill as fl
    h, w = hole.shape
    k = min(1.0, size / float(max(h, w)))
    sw, sh = max(8, round(w * k)), max(8, round(h * k))
    small = _resize(rgb, sw, sh) if k < 1 else np.ascontiguousarray(rgb, np.float32)
    hs = (_resize(hole.astype(np.float32), sw, sh) if k < 1 else hole.astype(np.float32)) > 0.25
    hs = binary_dilation(hs, iterations=max(2, round(0.006 * max(sw, sh))))
    if hs.all():
        return rgb, {"method": "none", "text": "Everything is nearer than the background layer: nothing to fill from."}
    filled, rep = fl.fill(small, hs, method, 0)
    up = _resize(np.asarray(filled, np.float32), w, h) if k < 1 else np.asarray(filled, np.float32)
    soft = np.clip(gaussian_filter(binary_dilation(hole, iterations=max(2, round(0.004 * max(h, w))))
                                   .astype(np.float32), max(1.0, 0.002 * max(h, w))) * 1.5, 0.0, 1.0)[..., None]
    return (rgb * (1.0 - soft) + up * soft).astype(np.float32), rep


def _alpha_spec(a, f: str, export: dict):
    """Export settings for a result with transparency: PNG (or TIFF); JPEG cannot hold it."""
    spec = make_spec(a, f, export)
    if spec.format == "jpeg" or (f.lower().endswith(_raw_ext()) and getattr(a, "format", None) is None
                                 and not getattr(a, "out_file", None)):
        spec.format = "png"
        if getattr(a, "space", None) is None:
            spec.space = "srgb"
        if getattr(a, "bits", None) is None:
            spec.bits = 8
    return spec


def _raw_ext() -> tuple:
    from .engine import RAW_EXTENSIONS
    return tuple(RAW_EXTENSIONS)


def cmd_depth(a, run: Run) -> None:
    from . import engine
    from .engine.io.export import EXT
    makes = [m.strip().lower() for m in a.make.split(",") if m.strip()]
    bad = [m for m in makes if m not in ("map", "view", "normals", "layers")]
    if bad or not makes:
        raise Usage(f"depth --make: choose from map, view, normals, layers (got {a.make!r})")
    if "layers" in makes and not 2 <= a.layers <= 12:
        raise Usage("depth --layers: between 2 and 12")

    def work(img, f):
        t0 = time.perf_counter()
        edit, export = build_edit(img, f, a, run)
        spec = _alpha_spec(a, f, export)
        s = scale_for(a, img, edit)
        if spec.long_edge:
            s = min(s, spec.long_edge / float(max(engine.output_size(img, edit))))
            spec.long_edge = None
        D = depth_display(img, edit, s)
        h, w = D.shape
        common = dict(input=f, width=w, height=h, estimated=True)
        if "map" in makes:
            p = target(run, a, f, spec, "Depth", ".png")
            write_png_any(p, np.rint(D * 65535.0).astype(np.uint16))
            run.output(output=p, kind="depth_map", bits=16, near="white", **common)
        if "view" in makes:
            from .engine.local import depth as dp
            p = target(run, a, f, spec, "DepthView", ".png")
            write_png_any(p, np.ascontiguousarray(dp.colour_map(D)))
            run.output(output=p, kind="depth_view", **common)
        if "normals" in makes:
            from .engine.local import relight as rl
            n = rl.normals(D)
            n[..., 1] *= -1.0 if a.normals_y == "up" else 1.0          # image rows run down; OpenGL's green runs up
            p = target(run, a, f, spec, "Normals", ".png")
            write_png_any(p, np.rint((n * 0.5 + 0.5) * 255.0).astype(np.uint8))
            run.output(output=p, kind="normal_map", y=a.normals_y, **common)
        if "layers" in makes:
            rgb = render_out(img, edit, spec, s)
            if rgb.shape[:2] != D.shape:
                D2 = _resize(D, rgb.shape[1], rgb.shape[0])
            else:
                D2 = D
            alphas, bounds = depth_layers(D2, a.layers, a.cuts, a.feather)
            for i, al in enumerate(alphas):
                pic, extra = rgb, {}
                if i == 0 and a.fill:
                    pic, rep = fill_behind(rgb, alphas[0] < 0.5, a.fill_size, a.fill_method)
                    al = np.ones_like(al)
                    extra = {"filled": rep.get("method", ""), "fill_note": rep.get("text", "")}
                p = target(run, a, f, spec, f"Layer{i + 1}of{len(alphas)}", EXT[spec.format])
                write_rgba(p, pic, al, spec, engine.export_metadata(img, edit))
                run.output(output=p, kind="depth_layer", layer=i + 1, of=len(alphas), order="1 = farthest",
                           depth_range=[round(bounds[i], 4), round(bounds[i + 1], 4)],
                           coverage=round(float(al.mean()), 4), **extra, **common)
        run.say(f"      depth: {time.perf_counter() - t0:.1f} s")

    each_picture(a, run, work)


# ====================================================================================================== cut-out
def _pt(text: str) -> list:
    try:
        u, v = (float(x) for x in text.split(","))
    except ValueError:
        raise Usage(f"a point is U,V as fractions of the picture, e.g. 0.5,0.4 (got {text!r})") from None
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        raise Usage(f"a point's U and V are between 0 and 1 (got {text!r})")
    return [u, v]


def _nums(text: str, n: int, what: str) -> list:
    try:
        v = [float(x) for x in text.split(",")]
    except ValueError:
        v = []
    if len(v) != n:
        raise Usage(f"{what} wants {n} numbers separated by commas (got {text!r})")
    return v


def cutout_shapes(a, img, edit, run: Run) -> list:
    """The mask shapes the cut-out options ask for (local/masks.py). Several options combine with --combine."""
    from . import engine
    shapes = []
    if a.person:
        decide = person_decides(a)
        shp = engine.find_people(img, edit, cutout=decide)
        if shp is None:
            raise NotPossible("nobody was found in this picture")
        shp = dict(shp, part=a.person)
        if decide:                                        # a cut-out that decides (BUILD_PLAN_PORTRAIT.md P)
            shp.update(decide=True, who=a.who, edge=a.edge, hair_gaps=a.hair_gaps, graph_cut=bool(a.graph_cut))
            model = person_model(a)
            if model:
                shp["sam"] = engine.person_sam(img, edit, shp, model)
                run.note(f"the edge band was decided by SAM 2.1 {model.capitalize()}, prompted from the body points")
        shapes.append(shp)
    if a.click and not getattr(a, "depth_measured", False):
        def to_s(p):
            xs, ys = engine.view_to_s(img, edit, p[0], p[1])
            return [float(xs), float(ys)]
        fg = [to_s(_pt(p)) for p in a.click]
        bg = [to_s(_pt(p)) for p in (a.avoid or [])]
        model = None if a.model in (None, "classic") else a.model
        if model:
            from .engine.local import sam
            if not sam.available(model):
                raise NotInstalled(f"the {model} object model is not installed (the Studio's Optional features, or: "
                                   f"features install sam-{model}); "
                                   f"--model classic needs no model")
        shapes.append(engine.object_mask(img, edit, fg, bg, model=model))
    if getattr(a, "depth_measured", False):
        from .engine.stack import depthmask as DM
        click = _pt(a.click[0]) if a.click else None
        try:
            sh = DM.subject_shape(img, edit, click)
        except ValueError as e:
            raise NotPossible(str(e)) from None
        run.note(f"cut out by measured depth: {sh['how']}")
        shapes.append(sh)
    if a.depth_range:
        lo, hi = _nums(a.depth_range, 2, "--depth-range")
        from .engine.local import depth as dp
        if not dp.available():
            raise NotInstalled("the depth model is not installed (the Studio's Optional features, or: features install "
                               "depth)")
        shapes.append(engine.depth_shape(img, edit, lo, hi, a.soft))
    if a.luminance:
        lo, hi = _nums(a.luminance, 2, "--luminance")
        shapes.append({"type": "luminance", "lo": lo, "hi": hi, "soft": a.soft})
    if a.colour:
        hue, width = _nums(a.colour, 2, "--colour")
        shapes.append({"type": "colour", "hue": hue, "width": width, "soft": max(1.0, a.soft * 100.0),
                       "chroma": a.chroma})
    if a.skin:
        shapes.append({"type": "skin"})
    for i, sh in enumerate(shapes):
        sh["op"] = "add" if i == 0 else a.combine
    for s in a.shape or []:
        try:
            sh = json.loads(s)
            assert isinstance(sh, dict) and sh.get("type")
        except Exception:                                 # noqa: BLE001
            raise Usage("--shape wants one mask shape as JSON, e.g. '{\"type\": \"radial\", \"cx\": 0.5, \"cy\": "
                        "0.5, \"rx\": 0.2, \"ry\": 0.3}' (see 'schema', masks)") from None
        sh.setdefault("op", "add" if not shapes else a.combine)
        shapes.append(sh)
    if not shapes:
        raise Usage("cutout: say what to cut out: --person, --click U,V, --depth-measured, --depth-range LO,HI, "
                    "--luminance LO,HI, --colour HUE,WIDTH, --skin or --shape JSON")
    return shapes


def person_decides(a) -> bool:
    """--person (the whole person) is a decided cut-out unless --probability asks for the old soft map."""
    return a.person == "person" and not getattr(a, "probability", False)


def person_model(a) -> str | None:
    """SAM for --person: --model tiny | large | classic; by default Tiny when installed (four times faster than
    Large and nearly the same on a portrait, measured 2026-12-11), else Large, else the classic finders."""
    from .engine.local import sam
    pref = getattr(a, "model", None)
    if pref == "classic":
        return None
    if pref in ("tiny", "large"):
        if not sam.available(pref):
            raise NotInstalled(f"SAM 2.1 {pref.capitalize()} is not installed (the Studio's Optional features, or: "
                               f"features install sam-{pref}); --model classic needs no model")
        return pref
    have = sam.installed()
    return "tiny" if "tiny" in have else ("large" if "large" in have else None)


def cmd_cutout(a, run: Run) -> None:
    from . import engine
    from .engine.io.export import EXT
    from .engine.local import cutout as cx
    from .engine.pipeline.edit import Edit

    def work(img, f):
        edit, export = build_edit(img, f, a, run)
        spec = _alpha_spec(a, f, export)
        s = scale_for(a, img, edit)
        if spec.long_edge:
            s = min(s, spec.long_edge / float(max(engine.output_size(img, edit))))
            spec.long_edge = None
        e = Edit.from_dict(edit.to_dict())
        e.masks = list(e.masks or []) + [{"name": "cutout", "enabled": True, "invert": bool(a.invert),
                                          "opacity": 100, "adjust": {},
                                          "shapes": cutout_shapes(a, img, edit, run)}]
        e.composite = None
        cx._LAST.rep = cx._LAST.maps = None
        alpha = np.clip(engine.render_mask(img, e, len(e.masks) - 1, s), 0.0, 1.0)
        rep = cx.last_report() if person_decides(a) else None
        if a.feather > 0:
            from scipy.ndimage import gaussian_filter
            alpha = gaussian_filter(alpha, a.feather * s)
        if a.hard is not None:
            alpha = _smooth((alpha - a.hard + 0.5 * a.hard_width) / max(a.hard_width, 1e-4))
        common = dict(input=f, width=int(alpha.shape[1]), height=int(alpha.shape[0]),
                      coverage=round(float(alpha.mean()), 4))
        if rep:                                           # what the decision found (P.7, P.9)
            common.update(method=rep["method"], edge=rep["edge"], band_share=rep["band_share"],
                          envelope_coverage=rep["envelope_coverage"], warnings=list(rep["warnings"]))
            for w in rep["warnings"] + rep.get("notes", []):
                run.note(f"{os.path.basename(f)}: {w}")
            run.say(f"      cut-out: {rep['method']}, edge {rep['edge']}, kept {rep['coverage']:.1%}, band "
                    f"{rep['band_share']:.1%} of the subject")
        if a.make == "trimap":
            maps = cx.last_maps()
            if not maps:
                raise Usage("--make trimap is for --person (the decided cut-out)")
            tri = np.where(maps["fg"], 255, np.where(maps["bg"], 0, 128)).astype(np.uint8)
            p = target(run, a, f, spec, "Trimap", ".png")
            write_png_any(p, tri)
            run.output(output=p, kind="trimap", levels="0 background, 128 band, 255 person", **common)
            return
        if a.make in ("mask", "both"):
            p = target(run, a, f, spec, "Mask", ".png")
            write_png_any(p, np.rint(alpha * 65535.0).astype(np.uint16))
            run.output(output=p, kind="mask", bits=16, **common)
        if a.make in ("rgba", "both"):
            rgb = render_out(img, edit, spec, s)
            if rgb.shape[:2] != alpha.shape:
                alpha = _resize(alpha, rgb.shape[1], rgb.shape[0])
            if rep and a.decontaminate:                   # the subject's own colour in the band, not the background's
                rgb = cx.foreground(np.clip(rgb, 0.0, 1.0), alpha)
            p = target(run, a, f, spec, "Cutout", EXT[spec.format])
            write_rgba(p, rgb, alpha, spec, engine.export_metadata(img, edit))
            run.output(output=p, kind="cutout", alpha="straight", **common)
        if alpha.mean() < 0.002:
            run.note(f"{os.path.basename(f)}: the cut-out is almost empty (check the selection)")

    each_picture(a, run, work)


# ====================================================================================================== find
FINDERS = ("size", "info", "stats", "faces", "people", "bodies", "dust", "flare", "crops", "subject", "red-eyes", "blemishes",
           "hdr", "jpeg", "infrared", "depth")


def cmd_find(a, run: Run) -> None:
    from . import engine
    whats = [w.strip().lower() for w in a.what.split(",") if w.strip()]
    bad = [w for w in whats if w not in FINDERS]
    if bad or not whats:
        raise Usage(f"find --what: choose from {', '.join(FINDERS)}" + (f" (got {', '.join(bad)})" if bad else ""))

    def one(w, img, f, edit):
        if w == "size":
            ow, oh = engine.output_size(img, edit)
            return {"width": int(ow), "height": int(oh)}
        if w == "info":
            return slog.scrub(img.meta.to_dict()) if hasattr(img.meta, "to_dict") else {}
        if w == "stats":
            from .engine.local import colourmatch as cm
            return dict(zip(cm.STATS, picture_stats(img, edit).tolist()))
        if w == "faces":
            out = []
            for fc in engine.find_faces(img, edit):
                P = np.asarray(fc.get("pts") or [], float)
                d = {k: v for k, v in fc.items() if k != "pts"}
                if P.size:
                    d["box"] = [float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())]
                    if a.full:
                        d["pts"] = P.tolist()
                out.append(d)
            return out
        if w == "people":
            shp = engine.find_people(img, edit)
            return None if shp is None else {k: v for k, v in shp.items() if a.full or k not in ("data", "hair_maps")}
        if w == "bodies":
            from .engine.local import bodies as bd
            store = engine.find_bodies(img, edit)
            if store is None:
                return None
            _, _, sw, sh = img.raw.crop
            parts = bd.find_parts(store["people"], bd.decode_mask(store), sw, sh)
            return {"people": len(store["people"]),
                    "parts": [{k: v for k, v in q.items()} | {"how": bd.how(q)} for q in parts]}
        if w == "dust":
            return engine.find_dust(img, edit)
        if w == "flare":
            return engine.find_flare(img, edit)
        if w == "crops":
            return engine.suggest_crops(img, edit, a.ratio, a.method, a.n)
        if w == "subject":
            return engine.composition_subject(img, edit)
        if w == "red-eyes":
            return engine.find_red_eyes(img, edit)
        if w == "blemishes":
            return engine.find_blemishes(img, edit)
        if w == "hdr":
            return engine.hdr_report(img, edit)
        if w == "jpeg":
            from .engine.local import jpegfix
            return jpegfix.info(f) if f.lower().endswith((".jpg", ".jpeg")) else None
        if w == "infrared":
            from .engine.color import infrared as irm
            _need_raw(img, "the infrared meter")
            meter = irm.colour_meter(img)
            return {"meter": meter, "guess": irm.guess_filter(img, meter.get("ratio"))}
        if w == "depth":
            D = depth_display(img, edit, min(1.0, 512.0 / max(engine.output_size(img, edit))))
            return {"estimated": True, "near_is": 1.0, "quartiles": [float(np.quantile(D, q)) for q in (0.25, 0.5, 0.75)],
                    "near_share": float((D > 0.66).mean()), "far_share": float((D < 0.33).mean())}
        return None

    def work(img, f):
        edit, _ = build_edit(img, f, a, run)
        found = {}
        for w in whats:
            try:
                found[w] = plain(one(w, img, f, edit), a.full)
            except Exception as e:                        # noqa: BLE001
                found[w] = None
                run.problem(f"{os.path.basename(f)}: {w}: {e}", f, e)
        run.output(input=f, found=found)

    each_picture(a, run, work)


# ====================================================================================================== stacks
def _set_params(p, sets, what: str):
    """--set NAME=VALUE on a stacking tool's own settings (a flat list; checked like the Edit's)."""
    fields = type(p).__dataclass_fields__
    for s in sets or []:
        d = parse_set(s)
        (k, v), = d.items()
        if k not in fields or isinstance(v, dict) and not isinstance(getattr(p, k), dict):
            raise Usage(f"{what} has no setting {k!r}.{_near(k, fields)} Its settings: {', '.join(fields)}")
        setattr(p, k, tuple(v) if isinstance(getattr(p, k), tuple) and isinstance(v, list) else v)
    return p


def cmd_stack(a, run: Run) -> None:
    from .engine.io.export import free_target
    from .engine.stack import frames as FR
    if a.kind == "mosaic":
        return cmd_stack_mosaic(a, run)
    files = collect(a.inputs, a.recursive)
    if len(files) < 2:
        raise Usage("stack: give at least two frames (files, or a folder of them)")
    last = [""]

    def progress(frac, msg=""):
        if msg and msg != last[0]:
            last[0] = msg
            run.say(f"      {100 * float(frac):3.0f}%  {msg}")

    out_dir = out_dir_of(a) if a.out else FR.default_out_dir(files[0])[0]
    info: dict = {"kind": a.kind, "frames_given": len(files)}
    makes = [m.strip().lower() for m in (a.make or "merge").split(",") if m.strip()]
    bad = [m for m in makes if m not in STACK_MAKES]
    if bad or not makes:
        raise Usage(f"stack --make: choose from {', '.join(STACK_MAKES)} (got {a.make!r})")
    if a.kind != "focus" and makes != ["merge"]:
        raise Usage("stack --make depth / surface: focus stacks only")
    if a.kind == "focus":
        from .engine.stack import focus as FS
        p = _set_params(FS.FocusParams(), a.set, "Focus Stack")
        if p.method not in FS.METHODS:
            raise Usage(f"focus method: one of {', '.join(FS.METHODS)}")
        sp = surface_params(a) if ("depth" in makes or "surface" in makes) else None
        _background(a)
        an = FS.analyse(files, p, progress, None, cache=not getattr(a, "no_cache", False),
                        workers=getattr(a, "workers", None))
        if an.from_cache:
            run.note("the analysis came from the cache (these frames were analysed before with these settings)")
        try:
            info.update(frames=an.n, method=p.method, dual_pixel=bool(an.dual_pixel))
            if "merge" in makes:
                out = free_target(os.path.join(out_dir, FR.result_name(files, "Focus")), None, run.taken)
                FS.build(an, p, out, progress)
                run.output(input=files[0], output=out, linear=True, **info)
                run.note("a stack's result is a linear file (32-bit): finish it with 'edit' (it opens like any photo)")
            if sp is not None:
                from .engine.stack import surface as SURF
                kinds = SURF.kinds_from(sp) if "surface" in makes else SURF.DEPTH_KINDS
                r = SURF.stack_surface(an, out_dir, FR.result_base(files), sp, kinds, progress, None, run.taken,
                                       p.method)
                surface_outputs(run, files[0], r, info)
        finally:
            an.close()
        return
    elif a.kind == "superres":
        from .engine.stack import superres as SR
        if a.mode not in SR.MODES:
            raise Usage(f"superres --mode: one of {', '.join(SR.MODES)}")
        p = _set_params(SR.SuperParams.for_mode(a.mode), a.set, "Super-Res Stack")
        an = SR.analyse(files, p, progress)
        kept = an.kept(p)
        name = FR.result_name([an.paths[kept[0]], an.paths[kept[-1]]], SR.result_tag(p, an.raw))
        out = free_target(os.path.join(out_dir, name), None, run.taken)
        SR.build(an, p, out, progress)
        info.update(frames=len(kept), mode=p.mode, merge=p.merge, scale=p.scale,
                    warnings=plain(SR.frame_warnings(an, p)))
    else:
        from .engine.stack import pano as PA
        p = _set_params(PA.PanoParams(), a.set, "Panorama")
        an = PA.analyse(files, p, progress)
        used = [q for i, q in enumerate(an.paths) if an.R[i] is not None]
        out = free_target(os.path.join(out_dir, FR.result_name([used[0], used[-1]], "Pano")), None, run.taken)
        rep = PA.build(an, p, out, progress, None, factor=a.factor)
        out = rep.get("path", out)
        info.update(frames=len(used), projection=PA.resolved_projection(an, p),
                    report=plain({k: v for k, v in rep.items() if k != "path"}))
    run.output(input=files[0], output=out, linear=True, **info)
    run.note("a stack's result is a linear file (32-bit): finish it with 'edit' (it opens like any photo)")


# ====================================================================================================== dual pixel
DP_MAKES = ("report", "depth", "half1", "half2", "hdr", "anaglyph", "sbs", "wiggle", "surface", "near-check")
STACK_MAKES = ("merge", "depth", "surface")


def surface_params(a):
    """The surface settings from the command line (checked: a wrong value is a usage error, never ignored)."""
    from .engine.stack import surface as SURF
    tl = getattr(a, "tileable", None)
    sp = SURF.SurfaceParams(ratio=getattr(a, "ratio", None) or "", step_mm=float(getattr(a, "step_mm", 0) or 0),
                            near=getattr(a, "near", "auto") or "auto", normals_y=getattr(a, "normals_y", "up"),
                            normal_strength=float(getattr(a, "normal_strength", 1.0)),
                            tileable=bool(tl), tile_method=tl if tl in ("cut", "blend") else "cut",
                            swap=bool(getattr(a, "swap", False)), size=int(getattr(a, "size", 0) or 0),
                            scale=getattr(a, "scale_by", None) or "", maps=getattr(a, "maps", None) or "")
    try:
        SURF.parse_ratio(sp.ratio)
    except ValueError as e:
        raise Usage(f"--ratio: {e}") from None
    try:
        SURF.kinds_from(sp)
    except ValueError as e:
        raise Usage(f"--maps: {e}") from None
    if sp.size and sp.size not in (256, 512, 1024, 2048, 4096, 8192):
        raise Usage("--size: a power of two from 256 to 8192 (2048 and 4096 are usual for games)")
    if sp.scale and not (sp.scale.startswith("coin") or sp.scale.startswith("click:")):
        raise Usage("--scale: coin, coin:NAME (us_quarter, us_penny, euro_1 ...) or click:U1,V1,U2,V2,MM")
    if sp.step_mm < 0 or sp.step_mm > 100:
        raise Usage("--step-mm: the distance the focus moved between frames, in mm (for example 0.2)")
    if not 0.05 <= sp.normal_strength <= 20:
        raise Usage("--normal-strength: between 0.05 and 20")
    return sp


MOSAIC_CHOICES = {"method": ("auto", "poses", "free"), "surface": ("plane", "curve"),
                  "resolution": ("game", "fine", "full", "custom"), "scale": ("auto", "ruler", "focus", "relative"),
                  "seams": ("smart", "straight"), "crop": ("rectangle", "edge"), "tile_method": ("cut", "blend")}


def _mosaic_schema() -> dict:
    from .engine.stack import mosaic as MO
    from .engine.stack import mosaicbuild as MB
    from .engine.stack import mosaicio as MI
    return {"settings": plain(MO.MosaicParams().to_dict()), "choices": {k: list(v) for k, v in MOSAIC_CHOICES.items()},
            "methods": plain(MO.METHOD_INFO), "surfaces": plain(MO.SURFACE_INFO), "scales": plain(MO.SCALE_INFO),
            "resolutions": plain(MB.RESOLUTION_INFO), "kinds": plain(MI.KIND_INFO), "shooting_card": MI.SHOOTING_CARD,
            "what": MI.WHAT, "honest": MI.HONEST}


def cmd_stack_mosaic(a, run: Run) -> None:
    """stack mosaic: files or folders (raw focus stacks, Focus Stack results, Dual Pixel RAWs, photos) of a flat
    surface shot hand-held -> the game surfaces (BUILD_PLAN_MOSAIC.md)."""
    from .engine.stack import frames as FR
    from .engine.stack import mosaic as MO
    from .engine.stack import mosaicio as MI
    p = _set_params(MO.MosaicParams(), a.set, "Flat Mosaic")
    if getattr(a, "ruler", None):
        p.ruler = a.ruler
    if getattr(a, "pieces", None):
        p.pieces = a.pieces
    tl = getattr(a, "tileable", None)
    if tl in ("cut", "blend"):
        p.tileable, p.tile_method = True, tl
    if getattr(a, "maps", None):
        p.maps = a.maps
    if getattr(a, "size", 0):
        p.size = int(a.size)
    p.normals_y = getattr(a, "normals_y", p.normals_y) or "up"
    for k, ok in MOSAIC_CHOICES.items():
        if getattr(p, k) not in ok:
            raise Usage(f"mosaic {k}: one of {', '.join(ok)} (got {getattr(p, k)!r})")
    try:
        MO.parse_ruler(p.ruler)
    except ValueError as e:
        raise Usage(f"mosaic --ruler: {e}")
    if p.resolution == "custom" and not (float(p.mm_per_px) > 0):
        raise Usage("mosaic: resolution=custom needs mm_per_px above 0 (--set mm_per_px=0.5)")
    entries, _ = MI.find_inputs(a.inputs)
    if len(entries) < 2:
        raise Usage("stack mosaic: give at least two views (raw focus stacks, Focus Stack results, Dual Pixel RAWs or "
                    "photos: files, or a folder of them)")
    last = [""]

    def progress(frac, msg=""):
        if msg and msg != last[0]:
            last[0] = msg
            run.say(f"      {100 * float(frac):3.0f}%  {msg}")
    first = entries[0]["paths"][0]
    out_dir = out_dir_of(a) if a.out else FR.default_out_dir(first)[0]
    _background(a)
    try:
        r = MI.run(a.inputs, out_dir, None, p, progress, None, run.taken)
    except MO.MosaicProblem as e:
        raise Usage(f"stack mosaic: {e}")
    doc = r["json"]
    info = {"kind": "mosaic", "views": r["views"], "placed": r["placed"],
            "mm_per_px": doc["lateral"]["mm_per_pixel"], "repeat_m": doc.get("repeat_m")}
    paths = dict(r["paths"])
    pieces = paths.pop("pieces", [])
    extra = {k: paths.pop(k) for k in ("misfit", "coverage") if k in paths}
    surface_outputs(run, first, {"paths": paths, "json": doc}, info)
    for k, path in extra.items():
        run.output(input=first, output=path, kind=f"mosaic_{k}", measured=True)
    for path in pieces:
        run.output(input=first, output=path, kind="mosaic_piece", measured=not path.endswith("_colour_Studio.png"))
    for t in r.get("coach", []):
        run.note(t)


def surface_outputs(run: Run, src: str, r: dict, info: dict | None = None) -> None:
    """One result entry per surface file; the JSON's entry carries the summary a program needs first."""
    doc = r["json"]
    info = {("stack" if k == "kind" else k): v for k, v in (info or {}).items()}
    for k, path in r["paths"].items():
        if k == "json":
            continue
        run.output(input=src, output=path, kind=f"surface_{k}", width=doc["size"]["width"],
                   height=doc["size"]["height"], measured=k != "colour", **info)
    if "json" in r["paths"]:
        run.output(input=src, output=r["paths"]["json"], kind="surface_json", method=doc["method"],
                   height_units=doc["height"]["units"], near_end=doc["height"]["near_end"],
                   coverage=doc["coverage"], files=doc["files"])
    for t in doc.get("notes", []):
        run.note(t)


def cmd_dualpixel(a, run: Run) -> None:
    from .engine.dualpixel import decode as DD, depth as DEP, hdr as HDR, views as V
    from .engine.io.export import free_target
    makes = [m.strip().lower() for m in a.make.split(",") if m.strip()]
    bad = [m for m in makes if m not in DP_MAKES]
    if bad or not makes:
        raise Usage(f"dualpixel --make: choose from {', '.join(DP_MAKES)}")
    files = collect(a.inputs, a.recursive)
    if not files:
        raise Usage("dualpixel: no files found")
    if "near-check" in makes:
        near_check(files, run)
        makes = [m for m in makes if m != "near-check"]
        if not makes:
            return
    for i, f in enumerate(files, 1):
        run.say(f"[{i}/{len(files)}] {os.path.basename(f)}")
        try:
            if not f.lower().endswith(".dng") and not DD.is_dual_pixel(f):
                run.problem(f"{os.path.basename(f)}: {DD.NOT_DUAL} {DD.HOW_TO}", f)
                continue
            sp = surface_params(a) if "surface" in makes else None
            dp = DD.open_dual(f)
            gains = DD.shading(dp)
            la, lb = DEP.halves_luma(dp, gains)
            disp, conf = DEP.disparity(la, lb)
            ref = DEP.refine(disp, conf, la + lb)
            out_dir = out_dir_of(a)

            def tgt(kind):
                return free_target(os.path.join(out_dir, V.out_name(f, kind)), f, run.taken)

            for m in makes:
                if m == "report":
                    run.output(input=f, kind="dp_report", focus=plain(DEP.focus_report(ref, conf, a.swap)),
                               air=plain(DEP.air_steadiness(ref, conf)), level_ratio=float(dp.level_ratio),
                               notes=list(dp.notes))
                elif m == "depth":
                    from .engine.stack.focus import _up2
                    p = V.depth_png(_up2(ref, dp.shape), conf, tgt("depth"), dp.flip, a.swap)
                    run.output(input=f, output=p, kind="dp_depth", measured=True, near="white", bits=16)
                elif m in ("half1", "half2"):
                    p = V.export_half(dp, gains, int(m[-1]), tgt(m))
                    run.output(input=f, output=p, kind="dp_" + m, linear=True)
                elif m == "hdr":
                    from .engine.io.intermediate import write_intermediate
                    from .engine.pipeline.pipeline import apply_orientation
                    from .engine.stack.focus import write_stack_block
                    rgb, rep = HDR.recover(dp, gains, ref, strength=a.strength)
                    md = dp.image.meta
                    meta = {"make": md.make, "model": md.model, "iso": md.iso, "exposure_s": md.exposure_s,
                            "fnumber": md.fnumber, "focal_mm": md.focal_mm, "lens": md.lens, "datetime": md.datetime}
                    p = tgt("hdr")
                    write_intermediate(p, np.ascontiguousarray(apply_orientation(rgb, dp.flip)), meta,
                                       {"kind": "dualpixel", "method": "hdr", "sources": [os.path.basename(dp.path)],
                                        "scale": 1.0, "report": {k: v for k, v in rep.items() if k != "sentence"}})
                    write_stack_block(p, "dualpixel", [dp.path], {"strength": a.strength})
                    run.output(input=f, output=p, kind="dp_hdr", linear=True, text=rep.get("sentence", ""),
                               stops=plain(rep.get("stops")))
                elif m == "anaglyph":
                    run.output(input=f, output=V.save_jpeg(V.anaglyph(dp, gains, a.view_scale), tgt("anaglyph")),
                               kind="dp_anaglyph")
                elif m == "sbs":
                    run.output(input=f, output=V.save_jpeg(V.side_by_side(dp, gains, a.view_scale), tgt("pair")),
                               kind="dp_side_by_side")
                elif m == "wiggle":
                    run.output(input=f, output=V.wigglegram(dp, gains, tgt("wiggle"), boost=a.boost, disp=ref),
                               kind="dp_wigglegram")
                elif m == "surface":
                    from .engine.stack import surface as SURF
                    r = SURF.dual_surface(dp, out_dir, os.path.splitext(os.path.basename(f))[0], sp, SURF.kinds_from(sp),
                                          run.taken, {"la": la, "lb": lb, "disp": disp, "conf": conf})
                    surface_outputs(run, f, r)
        except Usage:
            raise
        except Exception as e:                            # noqa: BLE001
            run.problem(f"{os.path.basename(f)}: {e}", f, e)


def near_check(files: list, run: Run) -> dict:
    """Which way is near (BUILD_PLAN_DP3D A.1): the files split into stacks by time, every frame of a receding scene
    votes, and a locked answer is saved to this PC's Dual Pixel profile for the camera."""
    from .engine.dualpixel import nearcheck as NC
    groups = NC.groups_by_time(files)
    run.say(f"      which way is near: {sum(len(v) for v in groups.values())} frame(s) in {len(groups)} scene(s)")
    res = NC.run(groups, lambda f, m: run.say(f"      {100 * f:3.0f}%  {m}"))
    dec = res["decision"]
    saved = NC.save_to_profile(res) if dec["locked"] else None
    run.output(input=files[0], kind="dp_near_check", camera=res["camera"], sign=dec["sign"], locked=dec["locked"],
               scenes_for=dec["for"], scenes_against=dec["against"], scenes_abstain=dec["abstain"],
               text=dec["sentence"], saved_to=saved, stacks=plain(res["stacks"]))
    run.note(dec["sentence"])
    if saved:
        run.note(f"saved to this PC's Dual Pixel profile for the {res['camera']} (measured on your own frames)")
    return res


def _background(a) -> None:
    """--background: below-normal priority, so a long job from the RPG Forge leaves the PC usable (G.4)."""
    if not getattr(a, "background", False):
        return
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        else:
            os.nice(5)
    except (OSError, AttributeError) as e:
        log.info("background priority not set (%s)", e)


# ====================================================================================================== stacks
STACKS_RUN = ("surface", "depth", "foliage", "relief", "model")    # model: use the 'model' command (per object)


def cmd_stacks(a, run: Run) -> None:
    """The stacks in a folder (data), or every stack through jobs (--run surface,depth,...), resumable."""
    from .engine.stack import batch as B
    from .engine.stack import focus as FS
    items = [x.strip().strip('"') for x in a.inputs]
    for x in items:
        if not os.path.exists(x):
            raise Usage(f"stacks: {x} does not exist")
    jobs = [j.strip().lower() for j in (a.run or "").split(",") if j.strip()]
    bad = [j for j in jobs if j not in STACKS_RUN]
    if bad:
        raise Usage(f"stacks --run: choose from {', '.join(STACKS_RUN)} (got {a.run!r})")
    last = [""]

    def progress(frac, msg=""):
        if msg and msg != last[0]:
            last[0] = msg
            run.say(f"      {100 * float(frac):3.0f}%  {msg}")
    run.say("      finding the stacks")
    stacks = B.find_stacks(items, a.strictness, progress)
    focus = [s for s in stacks if s.kind == "focus"]
    single_dp = [s for s in stacks if len(s.paths) == 1 and s.dual_pixel]
    run.res["data"] = {"stacks": [s.to_dict() for s in stacks], "focus_stacks": len(focus),
                       "single_dual_pixel": len(single_dp), "bursts": sum(1 for s in stacks if s.kind == "burst"),
                       "singles": sum(1 for s in stacks if s.kind == "single")}
    run.note(f"{len(focus)} focus stack(s), {len(single_dp)} single Dual Pixel photo(s), "
             f"{sum(1 for s in stacks if s.kind == 'burst')} burst(s) in {sum(len(s.paths) for s in stacks)} "
             f"photo(s) used")
    if not jobs:
        for s in stacks:
            run.output(input=s.paths[0] if s.paths else "", kind="stack", stack=s.name, stack_kind=s.kind,
                       frames=len(s.paths), dual_pixel=s.dual_pixel, left_out=s.left_out, note=s.note)
        return
    _background(a)
    if a.out:
        out_dir = out_dir_of(a)
    else:
        base = items[0] if os.path.isdir(items[0]) else os.path.dirname(os.path.abspath(items[0]))
        out_dir = os.path.join(base, B.DEFAULT_SUBFOLDER)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError:
            out_dir = str(paths.get("OUTPUTS") / "stacks")
            run.note(f"the photos' folder cannot be written; results go to {out_dir}")
    fp = _set_params(FS.FocusParams(), a.set, "Focus Stack")
    sp = surface_params(a)

    def done(key, it):
        if it["status"] == "done":
            for o in it["outputs"]:
                run.output(input=it["stack"], output=o, kind=f"{it['job']}_file", stack=it["stack"], job=it["job"])
        elif it["status"] == "failed":
            run.problem(f"{it['job']} for {it['stack']}: {it.get('error', '')}")
    doc = B.run(stacks, jobs, out_dir, sp, fp, progress, None, resume=not a.restart,
                workers=getattr(a, "workers", None), on_done=done)
    for key, it in doc["items"].items():                     # items already done in an earlier run
        if it["status"] == "done" and not any(o.get("stack") == it["stack"] and o.get("job") == it["job"]
                                              for o in run.res["outputs"]):
            for o in it["outputs"]:
                run.output(input=it["stack"], output=o, kind=f"{it['job']}_file", stack=it["stack"], job=it["job"],
                           from_earlier_run=True)
        elif it["status"] == "skipped":
            run.note(f"{it['job']} for {it['stack']}: skipped ({it.get('error', '')})")
    run.res["data"]["job_file"] = os.path.join(out_dir, B.JOB_FILE)
    run.res["data"]["summary"] = B.summary(doc)
    run.note("job file: " + os.path.join(out_dir, B.JOB_FILE) + " (a second run carries on where this one stopped)")


# ====================================================================================================== foliage
def cmd_model(a, run: Run) -> None:
    """A 3-D model of one object from its stacks (hand-held, any order): cameras, points, textured glb, the
    Blender dataset when good enough (BUILD_PLAN_DP3D E, G.1)."""
    from .engine.scan import model as MD
    from .engine.scan import views as VW
    from .engine.stack import batch as B
    from .engine.stack import focus as FS
    from .engine.stack import frames as FR
    makes = [m.strip().lower() for m in (a.make or "").split(",") if m.strip()]
    if makes == ["all"]:
        makes = list(MD.MAKES)
    bad = [m for m in makes if m not in MD.MAKES]
    if bad or not makes:
        raise Usage(f"model --make: choose from {', '.join(MD.MAKES)} (got {a.make!r})")
    if a.affine not in ("auto", "on", "off"):
        raise Usage("model --affine: auto, on or off")
    p = MD.ModelParams(triangles=int(a.triangles), lods=bool(a.lods), ground_cut=bool(a.ground_cut),
                       affine=a.affine, use_depth=not a.no_depth, gate=not a.no_gate,
                       atlas=int(a.atlas), known_length_m=float(a.length_m or 0.0))
    items = [x.strip().strip('"') for x in a.inputs]
    for x in items:
        if not os.path.exists(x):
            raise Usage(f"model: {x} does not exist")
    results = [x for x in items if os.path.isfile(x) and os.path.exists(FS.depth_sidecar_path(x))]
    rest = [x for x in items if x not in results]
    groups = []
    if rest:
        groups = [s for s in B.find_stacks(rest, "normal")
                  if (s.kind == "focus" and len(s.paths) >= 2) or (len(s.paths) == 1 and s.dual_pixel)]
    if len(results) + len(groups) < 2:
        raise Usage("model: needs at least two views of the object (focus stacks, Dual Pixel photos, or Focus "
                    "Stack results with their depth beside them)")
    _background(a)
    last = [""]

    def progress(frac, msg=""):
        if msg and msg != last[0]:
            last[0] = msg
            run.say(f"      {100 * float(frac):3.0f}%  {msg}")
    fp = _set_params(FS.FocusParams(), a.set, "Focus Stack")
    views = []
    for r in results:
        run.say(f"[view] {os.path.basename(r)}")
        views.append(VW.from_result(r))
    for g in groups:
        run.say(f"[view] {g.name}")
        try:
            if len(g.paths) == 1:
                views.append(VW.from_dual(g.paths[0]))
            else:
                views.append(VW.from_stack(g.paths, g.base, fp, a.workers, not a.no_cache, progress))
        except Exception as exc:                     # noqa: BLE001 - one bad stack: the others still make a model
            run.problem(f"{g.name}: could not be read as a view ({exc})", g.paths[0], exc)
    if len(views) < 2:
        raise Usage("model: fewer than two views could be read")
    first = items[0]
    base = (os.path.basename(os.path.normpath(first)) if os.path.isdir(first) else
            FR.result_base([v.path for v in views if v.path] or [first]))
    out_dir = out_dir_of(a) if a.out else (os.path.join(first, "Studio models") if os.path.isdir(first) else
                                           os.path.join(os.path.dirname(os.path.abspath(first)), "Studio models"))
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        out_dir = str(paths.get("OUTPUTS") / "models")
        run.note(f"the photos' folder cannot be written; results go to {out_dir}")
    job = os.path.join(out_dir, f"{base}_model_job.json")
    _write_json(job, {"state": "running", "views": [v.name for v in views]})
    try:
        r = MD.build(views, out_dir, base, p, makes, progress, None, run.taken)
    except ValueError as exc:
        _write_json(job, {"state": "failed", "error": str(exc), "views": [v.name for v in views]})
        raise Usage(f"model: {exc}")
    _write_json(job, {"state": "done", "files": r["json"]["files"], "gate": r["json"]["gate"]})
    for k, q in r["paths"].items():
        run.output(input=first, output=q, kind=f"model_{k}", views=r["json"]["views"]["placed"])
    run.res["data"] = {"model": r["json"]}
    for line in r["json"]["coach"]["lines"]:
        run.note(line)
    for n in r["json"]["notes"]:
        run.note(n)


def cmd_intake(a, run: Run) -> None:
    """One call per incoming folder: objects become models, other views and photos become textures (measured or
    estimated), listed in NAME_intake_Studio.json (for the RPG Forge)."""
    from .engine.scan import intake as IN
    folder = a.folder.strip().strip('"')
    if not os.path.isdir(folder):
        raise Usage(f"intake: {folder} is not a folder")
    p = IN.IntakeParams(size=int(a.size), tileable=not a.no_tile, leaves=bool(a.leaves),
                        triangles=int(a.triangles), lods=not a.no_lods, affine=a.affine,
                        known_length_m=float(a.length_m or 0.0), reliefs=not a.no_reliefs,
                        relief_depth=float(a.relief_depth or 0.0))
    out_dir = out_dir_of(a) if a.out else os.path.join(folder, "Studio intake")
    _background(a)
    last = [""]

    def progress(frac, msg=""):
        if msg and msg != last[0]:
            last[0] = msg
            run.say(f"      {100 * float(frac):3.0f}%  {msg}")
    from .engine.stack import focus as FS
    fp = _set_params(FS.FocusParams(), a.set, "Focus Stack")
    job = os.path.join(out_dir, "intake_job.json")
    os.makedirs(out_dir, exist_ok=True)
    _write_json(job, {"state": "running", "folder": os.path.abspath(folder)})
    try:
        doc = IN.run(folder, out_dir, p, progress, None, run.taken, fp)
    except ValueError as exc:
        _write_json(job, {"state": "failed", "error": str(exc)})
        raise Usage(f"intake: {exc}")
    _write_json(job, {"state": "done", "intake": os.path.basename(doc["path"]), "summary": doc["summary"]})
    run.output(input=folder, output=doc["path"], kind="intake", **doc["summary"])
    for asset in doc["assets"]:
        run.say(f"[{asset['kind']}] {asset['name']}")
    for x in doc["left_out"]:
        run.note(f"{x['name']}: {x['reason']}")
    for n in doc["notes"]:
        run.note(n)
    run.res["data"] = {"intake": {k: v for k, v in doc.items() if k != "path"}}


def _write_json(path, doc):
    import json as _j
    try:
        tmp = path + ".partial"
        with open(tmp, "w", encoding="utf-8") as fh:
            _j.dump(doc, fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def cmd_foliage(a, run: Run) -> None:
    """Leaf cards, an atlas and glb files from stacks or Dual Pixel photos, cut out by measured depth (D)."""
    from .engine.stack import batch as B
    from .engine.stack import focus as FS
    from .engine.stack import foliage as FO
    from .engine.stack import frames as FR
    makes = [m.strip().lower() for m in (a.make or "").split(",") if m.strip()]
    bad = [m for m in makes if m not in FO.MAKES]
    if bad or not makes:
        raise Usage(f"foliage --make: choose from {', '.join(FO.MAKES)} (got {a.make!r})")
    if a.size and a.size not in (256, 512, 1024, 2048, 4096, 8192):
        raise Usage("--size: the atlas, a power of two from 256 to 8192")
    p = FO.FoliageParams(pick=int(a.pick or 0), atlas_size=int(a.size or 0), ratio=a.ratio or "",
                         scale=a.scale_by or "", triangles=int(a.triangles))
    items = [x.strip().strip('"') for x in a.inputs]
    if any(os.path.isdir(x) for x in items):
        groups = [s for s in B.find_stacks(items, "normal")
                  if (s.kind == "focus" and len(s.paths) >= 2) or (len(s.paths) == 1 and s.dual_pixel)]
    else:
        files = collect(items, False)
        if not files:
            raise Usage("foliage: no files found")
        groups = [B.StackInfo(FR.result_base(files), "focus" if len(files) > 1 else "single", files,
                              dual_pixel=1 if len(files) == 1 else 0)]
    if not groups:
        raise Usage("foliage: no focus stack or Dual Pixel photo found")
    _background(a)
    last = [""]

    def progress(frac, msg=""):
        if msg and msg != last[0]:
            last[0] = msg
            run.say(f"      {100 * float(frac):3.0f}%  {msg}")
    for g in groups:
        run.say(f"[{g.name}]")
        try:
            out_dir = out_dir_of(a) if a.out else FR.default_out_dir(g.paths[0])[0]
            if len(g.paths) == 1:
                cards, meta, src, how = FO.from_dual_photo(g.paths[0], p)
            else:
                fp = _set_params(FS.FocusParams(), a.set, "Focus Stack")
                an = FS.analyse(g.paths, fp, progress, None, cache=not a.no_cache, workers=a.workers)
                try:
                    cards, meta, src, how = FO.from_analysis(an, p, progress)
                finally:
                    an.close()
            if not cards:
                run.problem(f"{g.name}: no leaf was found by measured depth (a leaf against a soft, far "
                            f"background, shot wide open, works best)")
                continue
            r = FO.write(out_dir, g.base, cards, p, makes, meta, src, how, run.taken)
            for q in r["paths"]:
                kind = ("foliage_json" if q.endswith(".json") else "foliage_glb" if q.endswith(".glb") else
                        "foliage_atlas" if "_atlas_" in q else "foliage_card")
                run.output(input=g.paths[0], output=q, kind=kind, stack=g.name, leaves=len(cards))
        except Usage:
            raise
        except Exception as e:                            # noqa: BLE001
            run.problem(f"{g.name}: {e}", g.paths[0] if g.paths else None, e)


# ====================================================================================================== blender
def cmd_blender(a, run: Run) -> None:
    """Build a Blender scene from a surface JSON, a model JSON or a glb (studio/blender/build_material.py), saved as
    NAME_Studio.blend; --open starts Blender with it instead."""
    from .engine.io import blender as BL
    for f in a.inputs:
        if not os.path.isfile(f):
            raise Usage(f"blender: {f} does not exist")
        if not (f.lower().endswith(".json") or f.lower().endswith(".glb")):
            raise Usage("blender: give NAME_surface_Studio.json, NAME_model_Studio.json or a .glb")
    exe, how = BL.program()
    if not exe:
        raise NotPossible(how)
    for f in a.inputs:
        try:
            r = BL.run(f, a.out, background=not a.open)
            if a.open:
                run.output(input=f, kind="blender_opened", blender=exe, found_by=how)
            else:
                run.output(input=f, output=r["blend"], kind="blend", built=plain(r["built"]), found_by=how)
        except Exception as e:                            # noqa: BLE001
            run.problem(f"{os.path.basename(f)}: {e}", f, e)


# ====================================================================================================== schema
def _field_docs(cls) -> dict:
    """{field: the comment written beside it in pipeline/edit.py}: the settings document themselves."""
    import inspect
    import re
    docs, cur = {}, None
    try:
        lines = inspect.getsource(cls).splitlines()
    except (OSError, TypeError):
        return docs
    for ln in lines:
        m = re.match(r"\s{4}(\w+)\s*:\s*[^#]*?(?:#\s?(.*))?$", ln)
        if m and m.group(1) in cls.__dataclass_fields__ and not ln.lstrip().startswith("#"):
            cur = m.group(1)
            docs[cur] = (m.group(2) or "").strip()
            continue
        m2 = re.match(r"\s{8,}#\s?(.*)$", ln)
        if m2 and cur:
            docs[cur] = (docs[cur] + " " + m2.group(1).strip()).strip()
        else:
            cur = None
    return docs


def _foliage():
    from .engine.stack import foliage
    return foliage


def _maps():
    from .engine.stack import maps
    return maps


def schema() -> dict:
    """Everything a program needs to drive the Studio: every setting with its default and its own description,
    the tools' settings, the choices, the export options, the commands. Built from the code, so it cannot go out
    of date."""
    import inspect
    from .engine.color import hdr, infrared as irm
    from .engine.detail import scales
    from .engine.io.export import FORMATS, OUTPUT_SHARPEN
    from .engine.local import colourize, colourmatch, depth, halftone, masks, relight, scratches, stains
    from .engine.pipeline.edit import Edit
    from .engine.stack import depthfuse, focus, pano, project, superres, surface
    e = Edit()
    nested = _nested_types()
    top = _field_docs(Edit)
    settings, groups = [], {}
    for name in Edit.__dataclass_fields__:
        if name == "stage_versions":
            continue
        v = getattr(e, name)
        if name in nested:
            groups[name] = " ".join((inspect.getdoc(nested[name]) or "").split())
            docs = _field_docs(nested[name])
            for k in nested[name].__dataclass_fields__:
                d = getattr(v, k)
                settings.append({"name": f"{name}.{k}", "default": d, "type": type(d).__name__ if d is not None
                                 else "object", "about": docs.get(k, "")})
        else:
            settings.append({"name": name, "default": v, "type": type(v).__name__ if v is not None else "object",
                             "about": top.get(name, "")})
    return {
        "app": "Photographic Studio By Bill", "version": __version__,
        "how": "Settings go in with --set NAME=VALUE (repeatable) or --recipe FILE_OR_JSON; a recipe is a JSON "
               "object holding only what differs from the defaults, e.g. {\"exposure_ev\": 0.3, \"light\": "
               "{\"shadows\": 25}}. --save-recipe writes one from any command line. Points and boxes are "
               "fractions 0..1 of the picture (u right, v down).",
        "order": "sidecar (--use-sidecar), --auto, --look, --recipe (in order), the command's own tool, --set, "
                 "then what is measured on the picture (--fix-lens, negative, infrared), then --match.",
        "settings": settings,
        "groups": groups,
        "check": _check_schema(),
        "skin": {"actions": list(SKIN_ACTIONS), "makes": list(SKIN_MAKES),
                 "limits": {"still": dict(__import__("studio.engine.check.skintone", fromlist=["x"]).LIMITS),
                            "picture": dict(__import__("studio.engine.check.skintone", fromlist=["x"]).LIMITS_PICTURE)},
                 "about": "estimated (amber); best on raws and soft light, weak on processed JPEGs, make-up, coloured "
                          "light, beards"},
        "tools": {
            "relight": dict(relight.DEFAULTS, about="amount 0..100; azimuth degrees (0 = from the right, 90 = "
                            "from above); elevation degrees above the picture plane; soft 0..100"),
            "scratches": dict(scratches.DEFAULTS), "stains": dict(stains.DEFAULTS),
            "halftone": dict(halftone.DEFAULTS), "colourize": dict(colourize.DEFAULTS),
            "depth": dict(depth.DEFAULTS, about="haze by distance, -100..100"), "jpeg": {"on": False},
            "film": {"kind": "colour | bw", "about": "set by the 'negative' command, which measures the frame"},
            "infrared": {"filters": list(irm.FILTER_ORDER), "presets": list(irm.PRESETS),
                         "bw_presets": list(irm.BW_PRESETS), "palettes": list(irm.PALETTES),
                         "about": "set by the 'infrared' command, which measures the frame"},
        },
        "masks": {"about": " ".join((masks.__doc__ or "").split()), "adjustments": list(masks.ALL_KEYS)},
        "choices": {
            "demosaic": ["rcd", "menon", "lmmse", "dual", "mhc", "bilinear", "half"],
            "highlight_mode": ["clip", "rebuild", "glow", "none"],
            "white_balance.mode": ["as_shot", "daylight", "temp_tint", "multipliers"],
            "tone.mode": ["standard", "camera_match", "linear", "lightroom"],
            "denoise.method": ["hybrid", "fusion", "starlet", "nlm", "mppca", "collab", "learned"],
            "hdr.strength": list(hdr.STRENGTHS), "hdr.engine": list(hdr.ENGINES),
            "detail": {k: {"lo": v["lo"], "hi": v["hi"], "does": v.get("does", "")} for k, v in scales.METHODS.items()},
            "detail_presets": {k: dict(v) for k, v in scales.PRESETS.items()},
            "colour_match_stats": list(colourmatch.STATS),
        },
        "stack": {
            "focus": {"settings": plain(focus.FocusParams().to_dict()), "methods": plain(focus.METHOD_INFO),
                      "settings_about": _field_docs(focus.FocusParams)},
            "surface": {
                "about": "Depth measured two ways in a focus stack of Dual Pixel RAWs (which frame is sharpest, and "
                         "each frame's own Dual Pixel offset), fused into one height map with a map of where the two "
                         "agree; focus alone for ordinary raws; one Dual Pixel photo on its own. Made by: stack focus "
                         "FRAMES --make surface (or depth), dualpixel FILE --make surface.",
                "settings": {k: {"default": v, "about": _field_docs(surface.SurfaceParams).get(k, "")}
                             for k, v in surface.SurfaceParams().to_dict().items()},
                "methods": plain(depthfuse.METHOD_INFO),
                "files": surface.names("NAME"),
                "depth_files": surface.names("NAME", surface.DEPTH_KINDS),
                "colours": {"cyan": "measured both ways", "amber": "measured one way, or estimated (one ordinary "
                                                                 "photo: method 'estimated')",
                            "violet": "filled in from the neighbours (confidence 0)",
                            "red": "the measures disagree (more than half a focus step)"}},
            "intake": {"about": "One call per folder (for the RPG Forge): intake FOLDER --out DIR; objects (views the "
                                "solver places together, at least 3) become models, everything else textures "
                                "(measured, or estimated from one photo); NAME_intake_Studio.json (studio_intake 1) "
                                "lists the assets with their files, how they were made and their quality.",
                       "settings": {k: {"default": v} for k, v in _intake().IntakeParams().to_dict().items()}},
            "model": {"about": "A 3-D model from one object's hand-held stacks (BUILD_PLAN_DP3D E): model FOLDER "
                               "--make cameras,points,glb,dataset; NAME_model_Studio.json (studio_model 1) is the "
                               "contract; the Blender dataset (NAME_dataset_Studio/dataset.json, format "
                               "studio_blender_dataset 1) only when the quality gate passes.",
                      "settings": {k: {"default": v} for k, v in _model().ModelParams().to_dict().items()},
                      "makes": list(_model().MAKES), "gate": dict(_dataset().GATE)},
            "foliage": {"about": "Leaf cards, an atlas and glb files cut out by measured depth: foliage FRAMES --make "
                                 "cards,atlas,glb (BUILD_PLAN_DP3D D).",
                        "settings": {k: {"default": v, "about": _field_docs(_foliage().FoliageParams).get(k, "")}
                                     for k, v in _foliage().FoliageParams().to_dict().items()},
                        "makes": list(_foliage().MAKES)},
            "maps": {k: {"how": v[0], "colour": v[1], "space": v[2]} for k, v in _maps().HOW.items()},
            "superres": {"settings": plain(superres.SuperParams().to_dict()), "modes": plain(superres.MODE_INFO),
                         "merges": plain(superres.MERGE_INFO)},
            "pano": {"settings": plain(dataclasses.asdict(pano.PanoParams())),
                     "projections": list(project.PROJECTIONS), "methods": plain(pano.METHOD_INFO)},
            "mosaic": _mosaic_schema(),
        },
        "export": {"format": list(FORMATS), "space": ["adobergb", "srgb", "prophoto", "displayp3"], "bits": [8, 16],
                   "sharpen_for": list(OUTPUT_SHARPEN), "compression": ["none", "zip"],
                   "defaults": "a raw: 16-bit Adobe RGB TIFF; any other picture: 8-bit sRGB PNG; results with "
                               "transparency: PNG (or .tif)",
                   "names": "NAME_Studio.ext, NAME_Cutout_Studio.png, NAME_Depth_Studio.png, "
                            "NAME_Layer1of3_Studio.png ...; never the picture's own name"},
        "find": list(FINDERS),
        "commands": {k: v for k, v in HELP.items()},
        "contracts": {"studio_surface": 2, "studio_foliage": 1, "studio_model": 1, "studio_cameras": 1,
                      "studio_blender_dataset": 1, "studio_intake": 1, "studio_relief": 1,
                      "about": "the version of each JSON file the Studio writes; a reader checks the number it "
                               "knows (later versions keep every key of earlier ones)"},
        "result": {"ok": "true when there are no problems", "outputs": "one entry per file written (or per "
                   "picture examined): input, output, kind, width, height ...", "problems": "[{text, input, "
                   "error_report}]", "notes": "what was measured or decided, in plain words",
                   "exit_codes": {"0": "all worked", "1": "something failed", "2": "the command line was wrong"}},
    }


def _check_schema() -> dict:
    from .engine.check import common as CC, picture as CP, pose as CO, render as CR
    return {"about": "check picture | pose | render: verdict pass / redo / look with reasons; numbers say measured "
                     "(cyan) or estimated (amber); a redo needs two measures that agree (BUILD_PLAN_CHECK.md)",
            "limits": {"picture": dict(CP.LIMITS, **CC.SAME_LIMITS), "pose": dict(CO.LIMITS, **CC.SAME_LIMITS),
                       "render": dict(CR.LIMITS)},
            "brief": {k: v for k, v in CP.BRIEF_KEYS.items()} | {"hair": "short | long | any"},
            "methods": {"picture": CP.METHOD, "pose": CO.METHOD, "render": CR.METHOD}}


def _model():
    from .engine.scan import model as MD
    return MD


def _intake():
    from .engine.scan import intake as IN
    return IN


def _dataset():
    from .engine.scan import dataset as DS
    return DS


def cmd_schema(a, run: Run) -> None:
    d = schema()
    if a.setting:
        hit = [s for s in d["settings"] if s["name"] == a.setting or s["name"].startswith(a.setting + ".")]
        if not hit:
            raise Usage(f"no setting called {a.setting!r}.{_near(a.setting, [s['name'] for s in d['settings']])}")
        d = {"settings": hit}
    run.res["data"] = plain(d, True)


def cmd_looks(a, run: Run) -> None:
    from .engine.presets import looks
    run.res["data"] = plain(looks.list_looks(), True)


def cmd_features(a, run: Run) -> None:
    """Optional features (engine/features.py): ``features list``; ``features install ID`` downloads, converts and
    checks one model the Studio does not ship (sam-large, sam-tiny, lama, depth)."""
    from .engine import features as fx
    if a.action == "list":
        run.res["data"] = plain(fx.listing(), True)
        return
    if not a.id:
        raise Usage("features install: say which (" + ", ".join(fx.BY_ID) + ")")
    try:
        st = fx.install(a.id, say=run.say)
    except fx.FeatureError as e:
        raise NotPossible(str(e)) from None
    run.res["data"] = {"id": a.id, "status": st}


# ====================================================================================================== figure
FIGURE_ACTIONS = ("info", "regions", "measure", "check", "edit", "undo", "redo", "replay", "stills", "export",
                  "diet", "mend")
FIGURE_TOOLS = ("grab", "smooth", "inflate", "length", "width", "proportion", "eyes", "eye_colour", "cover", "heal",
                "clone", "soften", "blend_line", "even_seams", "turn", "pose_match", "close_seam", "relax", "hem", "heal_auto", "symmetry", "mass", "fit_outline", "decast", "skin_match")


def _floats(text, n: int | None, what: str) -> list:
    try:
        v = [float(x) for x in str(text).replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise Usage(f"--{what}: numbers separated by commas (got {text!r})") from None
    if n is not None and len(v) != n:
        raise Usage(f"--{what}: {n} numbers (got {text!r})")
    return v


def figure_step(a) -> dict:
    """The step a `figure edit` command line asks for (the same JSON the edit list keeps)."""
    if a.step:
        try:
            st = json.loads(a.step) if a.step.strip().startswith("{") else json.load(open(a.step, encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise Usage(f"--step: a step as JSON ({e})") from None
        if not isinstance(st, dict) or "tool" not in st:
            raise Usage('--step: {"tool": ..., "place": {...}, "numbers": {...}}')
        return {"tool": st["tool"], "place": st.get("place") or {}, "numbers": st.get("numbers") or {}}
    if not a.tool:
        raise Usage("figure edit: say which --tool (grab, smooth, inflate, length, width, heal, clone, soften, "
                    "blend_line), or give the whole --step as JSON")
    place, numbers = {}, {}
    if a.region:
        place["region"] = a.region
    if a.side:
        place["side"] = a.side
    if a.at:
        place["at"] = _floats(a.at, 3, "at")
    if a.path:
        pts = [p for p in a.path.split(";") if p.strip()]
        place["path"] = [_floats(p, 3, "path") for p in pts]
    if a.source:
        place["source"] = _floats(a.source, 3, "source")
    if a.parts:
        place["parts"] = [x.strip() for x in a.parts.split(",") if x.strip()]
    if a.move:
        if "=" in a.move:
            mv = {}
            for kv in a.move.split(","):
                k, _, v = kv.partition("=")
                try:
                    mv[k.strip()] = float(v)
                except ValueError:
                    raise Usage(f"--move: up=M, forward=M, left=M ... (got {a.move!r})") from None
            numbers["move"] = mv
        else:
            numbers["move"] = _floats(a.move, 3, "move")
    for k in ("amount", "radius", "strength", "soft", "width"):
        v = getattr(a, k, None)
        if v is not None:
            numbers[k] = v
    if a.which:
        numbers["which"] = a.which
    if a.symmetry:
        numbers["symmetry"] = True
    if a.eye:
        place["which"] = a.eye
    if a.measure:
        place["measure"] = a.measure
    for k in ("to", "by", "converge", "margin"):
        v = getattr(a, k, None)
        if v is not None:
            numbers[k] = v
    for k in ("mode", "preset", "how"):
        v = getattr(a, k, None)
        if v:
            numbers[k] = v
    if a.tool == "eyes" and isinstance(numbers.get("move"), dict):      # eyes turn / move: left, up, forward
        numbers.update(numbers.pop("move"))
    for kv in a.number or []:
        k, _, v = kv.partition("=")
        if not k or not _:
            raise Usage(f"--number: NAME=VALUE (got {kv!r})")
        try:
            numbers[k.strip()] = json.loads(v)
        except ValueError:
            numbers[k.strip()] = v
    if a.tool in ("eyes", "eye_colour") and "which" in numbers and numbers["which"] in ("both", "left", "right"):
        place["which"] = numbers.pop("which")
    return {"tool": a.tool, "place": place, "numbers": numbers}


def _figure_load(a, run: Run):
    from .engine.figure import editlist as EL, glb as FG
    path = a.figure.strip().strip('"')
    if not os.path.isfile(path):
        raise Usage(f"figure: {path} does not exist")
    try:
        fig = FG.Figure(path)
    except FG.FigureError as e:
        raise NotPossible(str(e)) from None
    edits = EL.EditList(path, fig, a.edits)
    try:
        edits.check_layout(fig)
    except FG.FigureError as e:
        raise NotPossible(str(e)) from None
    return fig, edits


def _figure_state(fig, steps: list, run: Run):
    from .engine.figure import editlist as EL
    last = [""]

    def progress(frac, msg=""):
        if msg != last[0]:
            last[0] = msg
            run.say(f"      {msg}")
    st, did = EL.replay(fig, steps, progress if len(steps) > 3 else None)
    return st, did


def _figure_stills(a, run: Run, fig, st, region: str | None, pair: bool, tag: str = ""):
    """The stills of a figure as it now is (sheet) and, when asked or after an edit, before/after."""
    from .engine.figure import stills as SS, regions as RG
    size = int(a.preview or a.size or 512)
    size = max(160, min(1600, size))
    regs = st.regions()
    out_dir = out_dir_of(a)
    base = os.path.splitext(os.path.basename(fig.path))[0]
    views = [v.strip() for v in (a.views or "front,side,three_quarter,close").split(",") if v.strip()]
    bad = [v for v in views if v not in SS.VIEWS]
    if bad:
        raise Usage(f"--views: {', '.join(SS.VIEWS)} (got {', '.join(bad)})")
    if region:
        RG.resolve(region, regs)
    from .engine.io.export import free_target
    written = []
    if not a.pair_only:
        img = SS.sheet(fig, st.X, views, size, regs, region, st.images or None)
        p = free_target(os.path.join(out_dir, f"{base}{tag}_stills_Studio.jpg"), fig.path, run.taken)
        SS.save_jpeg(img, p)
        run.output(input=fig.path, output=p, kind="figure_stills", views=views, region=region or "head",
                   width=int(img.shape[1]), height=int(img.shape[0]))
        written.append(p)
    if pair or a.pair_only:
        view = (a.views or "front").split(",")[0].strip() if a.pair_only and a.views else "front"
        img = SS.pair(fig, fig.X, st.X, view if view in SS.VIEWS else "front", size, regs, region,
                      None, st.images or None)
        p = free_target(os.path.join(out_dir, f"{base}{tag}_before_after_Studio.jpg"), fig.path, run.taken)
        SS.save_jpeg(img, p)
        run.output(input=fig.path, output=p, kind="figure_before_after", region=region,
                   width=int(img.shape[1]), height=int(img.shape[0]))
        written.append(p)
    return written


def _mend_methods() -> dict:
    from .engine.figure import mend as MDM
    return MDM.methods()


def cmd_figure(a, run: Run) -> None:
    """Rigged 3-D figures (GLB): look, measure and touch up, keeping the rig, the face shapes and the pictures valid
    (engine/figure, BUILD_PLAN_FIGURE.md). Edits are a list beside the figure; the original is never changed."""
    from .engine.figure import editlist as EL, glb as FG, measure as MS, regions as RG, tools as TL
    from .engine.figure import skin as SK
    from .engine.figure import cloth as CLM, eyes as EYM, proportion as PRM
    fig, edits = _figure_load(a, run)
    who = a.who or ("claude" if CALLER == "claude" else "command")
    act = a.action
    if act == "info":
        regs = RG.find(fig)
        imgs = sorted({fig.base_colour_image(int(m)) for m in np.unique(fig.tri_material) if m >= 0} - {None})
        run.res["data"] = {
            "figure": fig.path, "parts": [{"mesh": p.mesh_name, "points": p.count, "skinned": p.skinned,
                                            "shapes": len(p.target_pos)} for p in fig.parts],
            "points": fig.N, "places": fig.U, "triangles": int(len(fig.T)), "rigged": fig.rigged,
            "joints": len(fig.joints), "animations": len(fig.doc.get("animations", [])),
            "colour_pictures": [{"image": i, "size": list(fig.image_array(i).shape[1::-1])} for i in imgs],
            "faces": "+z" if regs.front > 0 else "-z", "up": "+y", "edits": plain(edits.steps, True),
            "edit_list": edits.path, "tools": {k: {"best_for": v[0], "weak_at": v[1]} for k, v in
                                               {**TL.METHODS, **PRM.METHODS, **EYM.METHODS, **CLM.METHODS,
                                                **SK.METHODS, **_mend_methods()}.items()},
            "notes": regs.notes + ["Skin touch-up changes the base-colour picture only; a maker that rebuilds the "
                                   "colour from its own skin layers would not keep it."]}
        return
    if act == "regions":
        st, _ = _figure_state(fig, edits.done(), run)
        regs = st.regions()
        run.res["data"] = {"regions": RG.summary(fig, regs), "front": regs.front, "notes": regs.notes,
                           "colours": {"cyan": "from the rig", "amber": "estimated", "violet": "the maker's marks"}}
        return
    if act == "check":
        from .engine.figure import mend as MDM
        st, _ = _figure_state(fig, [] if a.original else edits.done(), run)
        try:
            data = MDM.check(st, a.parts.split(",") if a.parts else None)
        except Exception as e:                            # noqa: BLE001  (a fault of the Studio: reported)
            slog.log_exception("figure check", log)
            slog.save_error_report(f"figure check ({e})")
            raise
        sm = data["garment"]
        for r in sm.get("open_seams", [])[:6]:
            run.note(f"open seam in the garment: {r['length_m'] * 100:.0f} cm at the {r['region']} ({r['kind']})")
        for r in sm.get("loose", [])[:6]:
            run.note(f"a garment piece not joined to the rest at the {r['region']} ({r['triangles']} triangles"
                     + (f"; swings {r['furthest_m'] * 100:.0f} cm clear of the body in {r['in_animation']}"
                        if r.get("swings_clear") else "") + ")")
        for ln in data["eyes"]["notes"] + data["proportions"]:
            run.note(ln)
        sp = data["skin_through_cloth"].get("spots")
        if sp is not None:
            run.note(f"{len(sp)} spot(s) of skin through the clothes" + (f"; the worst {1000 * sp[0]['through_m']:.1f}"
                     f" mm through at {sp[0]['at']}" if sp else ""))
        for nm, r in data["sheets"].items():
            if r.get("longest_fault_mm"):
                run.note(f"{nm}: hard colour edges in the skin picture, the longest {r['longest_fault_mm']:.0f} mm"
                         + (f" ({r['on_features']} more along brows or hair, not faults)" if r.get("on_features") else ""))
        for f_ in data["findings"]:
            run.note(f"finding: {f_['what']}; mend: " + (f_["mend"]["tool"] if f_.get("mend") else "none"))
        if a.pose:
            from .engine.figure import limbs as LMB
            data["posed"] = LMB.check_posed(st, a.pose, a.parts.split(",") if a.parts else None)
            for ln in data["posed"].get("lines", []):
                run.note(ln)
        run.res["data"] = data
        if a.preview:
            _figure_stills(a, run, fig, st, a.region or "head", False)
        return
    if act == "mend":
        from .engine.figure import mend as MDM
        src = a.from_check
        st, _ = _figure_state(fig, edits.done(), run)
        if src:
            try:
                with open(src, encoding="utf-8") as fh:
                    got = json.load(fh)
            except (OSError, ValueError) as e:
                raise Usage(f"figure mend: --from a check's JSON ({e})") from None
            found = MDM.from_json(got)
        else:
            found = MDM.check(st, a.parts.split(",") if a.parts else None)["findings"]
        if a.only:
            want = [x.strip() for x in a.only.split(",") if x.strip()]
            found = [f_ for f_ in found if any(f_["finding"] == w or f_["finding"].startswith(w + ":") for w in want)]
        X0, images0 = st.X.copy(), {k: v.copy() for k, v in st.images.items()}
        rep = MDM.run(st, found, a.parts.split(",") if a.parts else None, say=run.say)
        run.res["data"] = plain(rep, True)
        for t in rep["tried"]:
            run.note(f"{t['finding']}: {t['mend']['tool']} " + ("kept" if t.get("kept") else f"taken back ({t.get('why')})"))
        if a.dry_run or not rep["kept"]:
            if not rep["kept"]:
                run.note("no mend was kept: the edit list is as it was")
        else:
            for s_ in rep["kept"]:
                edits.add(s_["tool"], s_["place"], s_["numbers"], who)
            edits.save()
            run.output(input=fig.path, output=edits.path, kind="figure_edits", steps=len(edits.done()),
                       mended=len(rep["kept"]))
        if not a.no_stills:
            from .engine.figure import stills as SS
            from .engine.io.export import free_target
            out_dir = out_dir_of(a)
            base = os.path.splitext(os.path.basename(fig.path))[0]
            size = max(160, min(1600, int(a.preview or a.size or 480)))
            regs = st.regions()
            rows = []
            for view in ("front", "side", "back"):
                rows.append(SS.pair(fig, X0, st.X, view, size, regs, None, images0 or None, st.images or None)[:, :2 * size])
            img = np.concatenate(rows, 0)
            p = free_target(os.path.join(out_dir, f"{base}_mend_before_after_Studio.jpg"), fig.path, run.taken)
            SS.save_jpeg(img, p)
            run.output(input=fig.path, output=p, kind="figure_before_after", width=int(img.shape[1]),
                       height=int(img.shape[0]))
        return
    if act == "measure":
        steps = [] if a.original else edits.done()
        st, _ = _figure_state(fig, steps, run)
        m = MS.measure(fig, st.X, st.regions(), st.joint_pos())
        m["edited"] = bool(steps)
        m["lines"] = MS.plain(m)
        from .engine.figure import limbs as LMB
        m["palms"] = LMB.palms(st)
        for side, pl in m["palms"].items():
            m["lines"].append(f"The {side} palm faces {pl['faces']} (measured from the hand's joints).")
        run.res["data"] = m
        for ln in m["lines"]:
            run.note(ln)
        if a.preview:
            _figure_stills(a, run, fig, st, a.region or "head", False)
        return
    if act in ("undo", "redo"):
        did = edits.undo(a.steps or 1) if act == "undo" else edits.redo(a.steps or 1)
        if not did:
            run.note(f"nothing to {act}")
        else:
            edits.save()
            run.note(f"{act}: " + ", ".join(f"step {s['n']} ({s['tool']})" for s in did))
        run.output(input=fig.path, output=edits.path, kind="figure_edits", steps=len(edits.done()))
        run.res["data"] = {"steps": plain(edits.steps, True)}
        if a.preview:
            st, _ = _figure_state(fig, edits.done(), run)
            _figure_stills(a, run, fig, st, a.region, True)
        return
    if act == "edit":
        step = figure_step(a)
        st, _ = _figure_state(fig, edits.done(), run)
        try:
            r = EL.apply_step(st, dict(step))
        except ValueError as e:
            raise Usage(f"figure edit: {e}") from None
        new = None
        if not a.dry_run:
            new = edits.add(step["tool"], step["place"], step["numbers"], who)
            edits.save()
            run.output(input=fig.path, output=edits.path, kind="figure_edits", steps=len(edits.done()))
        run.res["data"] = {"step": plain(new or step, True), "did": plain(r, True)}
        run.note(f"{step['tool']}: " + json.dumps(plain(r, True))[:300])
        if a.preview or a.stills:
            region = a.region or (step["place"].get("region") if isinstance(step["place"].get("region"), str)
                                  else None)
            _figure_stills(a, run, fig, st, region, True)
        return
    if act == "replay":
        if not a.from_edits or not os.path.isfile(a.from_edits):
            raise Usage("figure replay: --from-edits OTHER.glb.figure.jsonl (the list of another figure)")
        other = EL.EditList(a.from_edits.replace(".figure.jsonl", ""), None, a.from_edits)
        try:
            other.check_layout(fig)
        except FG.FigureError as e:
            raise NotPossible(str(e)) from None
        steps = other.done()
        if not steps:
            raise Usage("figure replay: that list has no steps")
        st, _ = _figure_state(fig, edits.done() + steps, run)        # all of them work on this figure
        for s in steps:
            edits.add(s["tool"], s.get("place") or {}, s.get("numbers") or {}, s.get("who", who))
        edits.save()
        run.output(input=fig.path, output=edits.path, kind="figure_edits", steps=len(edits.done()),
                   replayed=len(steps))
        run.note(f"{len(steps)} step(s) replayed from {os.path.basename(a.from_edits)}")
        if a.preview or a.stills:
            _figure_stills(a, run, fig, st, a.region, True)
        return
    if act == "stills":
        steps = [] if a.original else edits.done()
        st, _ = _figure_state(fig, steps, run)
        _figure_stills(a, run, fig, st, a.region, bool(a.pair) and bool(steps))
        return
    if act == "export":
        steps = edits.done()
        st, _ = _figure_state(fig, steps, run)
        if not steps:
            run.note("no edits yet: the export is the figure as it was (with the Studio's mark)")
        folder = a.out or os.path.dirname(fig.path)
        os.makedirs(folder, exist_ok=True)
        from .engine.io.export import free_target
        base = os.path.splitext(os.path.basename(fig.path))[0]
        tag = "".join(c if c.isalnum() or c in "-." else "_" for c in (a.tag or "")).strip("_")
        p = free_target(os.path.join(folder, f"{base}{'_' + tag if tag else ''}_Studio.glb"), fig.path, run.taken)
        rep = FG.write(fig, EL.changes(st), p, {"edit_list": os.path.basename(edits.path)})
        run.output(input=fig.path, output=p, kind="figure_glb", **plain(rep, True))
        if a.preview or a.stills:
            _figure_stills(a, run, fig, st, a.region, True)
        return
    if act == "diet":
        from .engine.figure import diet as DT
        from .engine.io.export import free_target
        sizes, rep = DT.plan(fig, a.budget_mb, a.budget_of or "memory", a.floor or DT.FLOOR)
        run.res["data"] = plain(rep, True)
        run.note(f"{rep['measure']}: {rep['before_mb']} MB -> {rep['planned_mb']} MB (budget {rep['budget_mb']} MB); "
                 f"{len(sizes)} picture(s) shrunk" + ("" if rep["under_budget"] else "; " + rep.get("note", "")))
        if not sizes:
            run.note("already under the budget: nothing written")
            return
        if a.dry_run:
            return
        folder = a.out or os.path.dirname(fig.path)
        os.makedirs(folder, exist_ok=True)
        base = os.path.splitext(os.path.basename(fig.path))[0]
        p = free_target(os.path.join(folder, f"{base}_diet_Studio.glb"), fig.path, run.taken)
        FG.write(fig, FG.Changes(fig.X, images=DT.shrink(fig, sizes)), p, {"diet": {"budget_mb": a.budget_mb,
                                                                                    "measure": rep["measure"]}})
        after = os.path.getsize(p) / 1e6
        rep["file_after_mb"] = round(after, 1)
        rep["file_before_mb_whole"] = round(os.path.getsize(fig.path) / 1e6, 1)
        run.output(input=fig.path, output=p, kind="figure_glb", file_mb_before=rep["file_before_mb_whole"],
                   file_mb_after=rep["file_after_mb"], memory_mb_before=rep["memory_before_mb"],
                   memory_mb_after=rep["memory_after_mb"])
        run.res["data"] = plain(rep, True)
        return
    raise Usage(f"figure: one of {', '.join(FIGURE_ACTIONS)}")


# ====================================================================================================== check
CHECK_ACTIONS = ("picture", "pose", "render")


def _limits_from_sets(a, *tables) -> dict:
    """--set NAME=VALUE for a check's limits (schema: check.limits); a mistyped name names the nearest."""
    out = {}
    names = {}
    for t in tables:
        names.update(t)
    for kv in a.set or []:
        k, _, v = kv.partition("=")
        k = k.strip()
        if k not in names:
            raise Usage(f"--set {k}: not a limit of this check{_near(k, names)} (schema: check.limits)")
        try:
            out[k] = json.loads(v)
        except ValueError:
            raise Usage(f"--set {k}={v}: a number or a list of numbers") from None
    return out


def _brief(a) -> dict | None:
    if not getattr(a, "brief", None):
        return None
    try:
        b = json.loads(a.brief) if a.brief.strip().startswith("{") else json.load(open(a.brief, encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Usage(f"--brief: a brief as JSON, e.g. {{\"shoulders_to_hips\": [1.3, 1.6], \"hair\": \"short\"}} "
                    f"({e})") from None
    from .engine.check import picture as CP
    bad = [k for k in b if k not in CP.BRIEF_KEYS and k != "hair"]
    if bad:
        raise Usage(f"--brief: {', '.join(bad)} not known (known: {', '.join(list(CP.BRIEF_KEYS) + ['hair'])})")
    return b


def _check_view(a, run: Run, im, src: str, tag: str, kind: str) -> None:
    if getattr(a, "no_view", False):
        return
    from .engine.io.export import free_target
    from .engine.check import common as CC
    out_dir = out_dir_of(a)
    base = os.path.splitext(os.path.basename(src))[0]
    p = free_target(os.path.join(out_dir, f"{base}_{tag}_Studio.jpg"), src, run.taken)
    CC.save_jpeg(im, p)
    run.output(input=src, output=p, kind=kind, width=int(im.size[0]), height=int(im.size[1]))


def _check_open(path: str):
    from .engine.check import common as CC
    path = path.strip().strip('"')
    if not os.path.isfile(path):
        raise Usage(f"check: {path} does not exist")
    try:
        img = CC.load(path)
    except CC.NotReadable as e:
        raise NotPossible(str(e)) from None
    return img, CC.find_person(img)


def _finder_points(img, o) -> dict:
    """The body finder's 33 points (x, y, sureness) and the face mesh's 468 points (x, y), in the picture's pixels."""
    return {"size": [int(img.shape[1]), int(img.shape[0])],
            "body": None if o.get("pts") is None else np.round(np.asarray(o["pts"], float), 2).tolist(),
            "face": None if o.get("face") is None else np.round(np.asarray(o["face"], float)[:, :2], 2).tolist(),
            "how": "measured: the Studio's body finder and face mesh"}


def _say_verdict(run: Run, res: dict) -> None:
    run.note(f"verdict: {res['verdict']}")
    for r in res.get("reasons", []):
        run.note(r)


def cmd_check(a, run: Run) -> None:
    """Judge a start picture (picture), a bare and a dressed picture of one person (pose), or a finished figure's
    still against the picture it was made from (render): a plain verdict, pass / redo / look, with its reasons
    (engine/check, BUILD_PLAN_CHECK.md)."""
    from .engine.check import picture as CP, pose as CO, render as CR, common as CC
    act = a.action
    need = {"picture": 1, "pose": 2, "render": 2}[act]
    if len(a.inputs) != need:
        raise Usage(f"check {act}: {need} picture(s): " + {"picture": "PICTURE", "pose": "BARE DRESSED",
                                                           "render": "STILL PICTURE"}[act])
    if act == "picture" and a.portrait:
        from .engine.check import portrait as CPT
        lim = _limits_from_sets(a, CPT.LIMITS)
        img, o = _check_open(a.inputs[0])
        res = CPT.judge(img, o, lim)
        _say_verdict(run, res)
    elif act == "picture":
        lim = _limits_from_sets(a, CP.LIMITS, CC.SAME_LIMITS)
        img, o = _check_open(a.inputs[0])
        res = CP.judge(img, o, _brief(a), lim)
        if a.like:
            img2, o2 = _check_open(a.like)
            sp = CC.same_person(img, o, img2, o2, lim)
            res["same_person"] = sp
            for r in sp["reasons"]:
                res["reasons"].append(f"{sp['verdict']}: {r}")
            res["verdict"] = CC.worst(res["verdict"], sp["verdict"])
        _say_verdict(run, res)
        if a.points:                       # the finders' points, for a program that lines two pictures up itself
            res["points"] = _finder_points(img, o)
            if a.like:
                res["points_like"] = _finder_points(img2, o2)
        _check_view(a, run, CP.draw(img, o, res, os.path.basename(a.inputs[0])), a.inputs[0], "check", "check_view")
    elif act == "pose":
        lim = _limits_from_sets(a, CO.LIMITS, CC.SAME_LIMITS)
        img_a, oa = _check_open(a.inputs[0])
        img_b, ob = _check_open(a.inputs[1])
        res = CO.compare(img_a, oa, img_b, ob, lim)
        _say_verdict(run, res)
        _check_view(a, run, CO.draw(img_a, oa, img_b, ob, res, "pose: " + os.path.basename(a.inputs[1])),
                    a.inputs[0], "pose", "check_view")
    else:
        lim = _limits_from_sets(a, CR.LIMITS)
        img_s, os_ = _check_open(a.inputs[0])
        img_p, op = _check_open(a.inputs[1])
        res = CR.compare(img_s, os_, img_p, op, a.height_m, lim, skip_above_crown=bool(a.skip_above_crown),
                         surface_check=bool(a.surface), key=a.key)
        from .engine.figure import mend as MDM
        res["findings"] = MDM.render_findings(res, a.key)
        _say_verdict(run, res)
        _check_view(a, run, CR.draw(img_p, img_s, res, "render: " + os.path.basename(a.inputs[0])), a.inputs[0],
                    "render", "check_view")
    res.pop("_draw", None)
    res["inputs"] = list(a.inputs)
    run.res["data"] = plain(res, True)


# ====================================================================================================== skin
SKIN_ACTIONS = ("split", "measure", "match")
SKIN_MAKES = ("albedo", "melanin", "haemoglobin", "shading", "shine", "blown", "confidence", "view")


def _skin_mask(img, o):
    """The person's skin (parts model's skin classes, or the colour near the face) with the face's features (eyes,
    brows, lips) left out; and those features."""
    from .engine.check import skintone as STN
    from .engine.local import faces as ff
    from PIL import Image as _I, ImageDraw as _D
    parts = STN.picture_parts(img, o)
    skin = np.zeros(img.shape[:2], bool)
    for m in parts.values():
        skin |= m
    feat = np.zeros(img.shape[:2], bool)
    if o.get("face") is not None:
        im = _I.new("L", (img.shape[1], img.shape[0]), 0)
        d = _D.Draw(im)
        for poly in (ff.RIGHT_EYE, ff.LEFT_EYE, ff.RIGHT_BROW, ff.LEFT_BROW, ff.LIPS_OUTER):
            d.polygon([tuple(p) for p in o["face"][poly]], fill=255)
        feat = np.asarray(im) > 0
    return skin & ~feat, feat


def _write16(path, arr):
    a = np.clip(arr, 0, 1)
    return write_png_any(path, np.round(a * 65535).astype(np.uint16))


def cmd_skin(a, run: Run) -> None:
    """The skin model (BUILD_PLAN_SKIN_MODEL.md, BUILD_PLAN_CHECK.md 1.4): split a picture's skin into melanin,
    haemoglobin, shading and shine (split, the default: ``skin PICTURE --make ...``), read its tone by part
    (measure: a picture, a figure's still, or a figure's own colour pictures), or bring it to another's tone
    (match: a picture to a reference picture; a figure's body and hands to its face)."""
    from .engine.check import common as CC, skintone as STN
    from .engine.local import skinmodel as SKM
    from .engine.io.export import free_target
    ins = list(a.inputs)
    act = "split"
    if ins and ins[0] in SKIN_ACTIONS:
        act = ins.pop(0)
    if not ins:
        raise Usage("skin: [split | measure | match] PICTURE (or FIGURE.glb for measure and match)")
    lim = _limits_from_sets(a, STN.LIMITS)
    out_dir = out_dir_of(a)
    src = ins[0].strip().strip('"')
    if not os.path.isfile(src):
        raise Usage(f"skin: {src} does not exist")
    base = os.path.splitext(os.path.basename(src))[0]
    is_glb = src.lower().endswith(".glb")
    if act == "split":
        if is_glb:
            raise Usage("skin split: a picture (measure and match take a figure)")
        makes = [m.strip() for m in (a.make or ",".join(SKIN_MAKES)).split(",") if m.strip()]
        bad = [m for m in makes if m not in SKIN_MAKES]
        if bad:
            raise Usage(f"--make: {', '.join(SKIN_MAKES)} (got {', '.join(bad)})")
        img, o = _check_open(src)
        if o["pts"] is None or o.get("face") is None:
            raise NotPossible("no person with a face was found in this picture: no skin to read")
        skin, feat = _skin_mask(img, o)
        r = SKM.split(img, skin.astype(np.float32), features=feat)
        maps = {"albedo": r["albedo"], "shine": r["shine"], "blown": r["blown"].astype(float),
                "confidence": r["confidence_map"]}
        scales = {}
        for k in ("melanin", "haemoglobin", "shading"):
            v = np.where(skin, r[k], np.nan)
            lo, hi = (float(np.nanpercentile(v, 1)), float(np.nanpercentile(v, 99))) if skin.any() else (0.0, 1.0)
            scales[k] = {"zero": round(lo, 4), "one": round(hi, 4)}
            maps[k] = np.where(skin, (r[k] - lo) / max(hi - lo, 1e-6), 0.0)
        sh_hi = float(np.percentile(r["shine"][skin], 99.5)) if skin.any() else 1.0
        scales["shine"] = {"zero": 0.0, "one": round(max(sh_hi, 1e-3), 4)}
        maps["shine"] = r["shine"] / max(sh_hi, 1e-3)
        for k in makes:
            if k == "view":
                from PIL import Image as _I
                tiles = []
                for nm, col in (("melanin", (0.45, 0.28, 0.12)), ("haemoglobin", (0.75, 0.1, 0.12)),
                                ("shading", (1, 1, 1)), ("shine", (0.6, 0.8, 1.0))):
                    v = np.clip(maps[nm], 0, 1)[..., None]
                    t = 0.12 + v * (np.asarray(col) - 0.12) if nm != "shading" else 1.0 - v * np.ones(3)
                    t = np.where(skin[..., None], t, img * 0.25)
                    tiles.append(t)
                view = np.concatenate(tiles, axis=1)
                p = free_target(os.path.join(out_dir, f"{base}_skin_view_Studio.png"), src, run.taken)
                _I.fromarray((np.clip(view, 0, 1) * 255).astype(np.uint8)).save(p)
                run.output(input=src, output=p, kind="skin_view", how="estimated", colour="amber")
                continue
            p = free_target(os.path.join(out_dir, f"{base}_skin_{k}_Studio.png"), src, run.taken)
            _write16(p, maps[k])
            run.output(input=src, output=p, kind=f"skin_{k}", how="estimated", colour="amber",
                       scale=scales.get(k))
        res = {k: r[k] for k in ("tone", "light", "confidence", "confident", "skin_share", "blown_share", "notes",
                                 "from", "how", "colour")}
        res["directions"] = r["directions"].as_dict()
        res["method"] = SKM.METHOD
        if not r["confident"]:
            run.note(f"not confident ({r['confidence']}): " + "; ".join(r["notes"]))
        run.res["data"] = plain(res, True)
        return
    if act == "measure":
        if is_glb:
            from .engine.figure import glb as FG
            res = STN.measure_figure(FG.Figure(src), lim)
            res.pop("_texels", None)
        else:
            img, o = _check_open(src)
            if o["pts"] is None or o.get("face") is None:
                raise NotPossible("no person with a face was found in this picture: no skin to read")
            res = STN.measure_picture(img, o, lim, a.kind or "picture")
            masks = res.pop("_masks")
            if not o["readable"]:
                res["reasons"].append("look: the body finder read this picture with doubts: " + "; ".join(o["why"]))
                res["verdict"] = CC.worst(res["verdict"], "look")
            if not a.no_view:
                from PIL import Image as _I, ImageDraw as _D
                im, sc = CC.canvas(img * 0.5 + 0.25)
                ov = np.asarray(im).astype(np.float32) / 255.0
                cols = {"face": (0.2, 0.85, 0.9), "neck": (0.9, 0.9, 0.3), "chest": (0.95, 0.5, 0.2),
                        "arms": (0.6, 0.4, 0.95), "hands": (0.95, 0.3, 0.6), "legs": (0.4, 0.9, 0.4)}
                from scipy.ndimage import zoom as _z
                for n, m in masks.items():
                    mm = _z(m.astype(np.float32), (ov.shape[0] / m.shape[0], ov.shape[1] / m.shape[1]), order=0) > 0.5
                    ov[mm] = 0.4 * ov[mm] + 0.6 * np.asarray(cols[n])
                im = _I.fromarray((ov * 255).astype(np.uint8))
                lines = res["reasons"] + ["parts: " + ", ".join(f"{n} (" + ("cyan" if n == "face" else n) + ")"
                                                               for n in masks)]
                view = CC.banner(im, res["verdict"], lines, "skin: " + os.path.basename(src))
                p = free_target(os.path.join(out_dir, f"{base}_skin_measure_Studio.jpg"), src, run.taken)
                CC.save_jpeg(view, p)
                run.output(input=src, output=p, kind="skin_measure_view")
        from .engine.figure import mend as MDM
        res["findings"] = MDM.tone_findings(res, figure=is_glb)
        _say_verdict(run, res)
        run.res["data"] = plain(res, True)
        return
    # match
    if is_glb:
        from .engine.figure import glb as FG
        fig = FG.Figure(src)
        deltas = None
        if a.still:
            img, o = _check_open(a.still)
            if o["pts"] is None or o.get("face") is None:
                raise NotPossible("no person with a face was found in the still")
            ms = STN.measure_picture(img, o, lim, "still")
            ms.pop("_masks", None)
            ref = ms["tones"].get("face")
            if not ref:
                raise NotPossible("no face skin in the still to match to")
            deltas = {g: (ref["melanin"] - t["melanin"], ref["haemoglobin"] - t["haemoglobin"])
                      for g, t in ms["tones"].items() if t and g != "face" and "note" not in ms["parts"].get(g, {})}
            run.note("shifts measured in the still (its light and shaders included): " +
                     ", ".join(f"{g} melanin {d[0]:+.2f} haemoglobin {d[1]:+.2f}" for g, d in deltas.items()))
        only = [x.strip() for x in (a.only or "").split(",") if x.strip()]
        bad = [x for x in only if x not in ("chest", "neck", "arms", "hands", "legs")]
        if bad:
            raise Usage(f"--only: chest, neck, arms, hands, legs (got {', '.join(bad)})")
        try:
            images, rep = STN.match_figure(fig, deltas, lim, only=only or None)
        except ValueError as e:
            raise NotPossible(str(e)) from None
        folder = a.out or os.path.dirname(src)
        os.makedirs(folder, exist_ok=True)
        p = free_target(os.path.join(folder, f"{base}_Studio.glb"), src, run.taken)
        wrote = FG.write(fig, FG.Changes(fig.X, images=images), p, {"skin_match": rep})
        after = STN.measure_figure(FG.Figure(p), lim)
        after.pop("_texels", None)
        run.output(input=src, output=p, kind="figure_glb", pictures_changed=wrote["pictures_changed"])
        run.note(f"after: {after['verdict']}" + ("; " + "; ".join(after["reasons"]) if after["reasons"] else ""))
        run.res["data"] = plain({"shifts": rep, "from_still": bool(a.still), "after": after, "only": only or None,
                                 "how": "estimated", "colour": "amber"}, True)
        return
    if not a.to:
        raise Usage("skin match PICTURE --to REFERENCE (or skin match FIGURE.glb [--still STILL])")
    img, o = _check_open(src)
    ref, oref = _check_open(a.to)
    for nm, oo in (("picture", o), ("reference", oref)):
        if oo["pts"] is None or oo.get("face") is None:
            raise NotPossible(f"no person with a face was found in the {nm}")
    sk, _ = _skin_mask(img, o)
    skr, _ = _skin_mask(ref, oref)
    dirs = SKM.Directions()
    t1 = STN.tone_from(STN.part_stats(img, sk, dirs))
    t2 = STN.tone_from(STN.part_stats(ref, skr, dirs))
    if not t1 or not t2:
        raise NotPossible("too little skin in one of the pictures to match")
    dm, dh = t2["melanin"] - t1["melanin"], t2["haemoglobin"] - t1["haemoglobin"]
    from scipy.ndimage import gaussian_filter as _g
    w = np.clip(_g(sk.astype(np.float32), 1.5) * 1.5, 0, 1)
    out = SKM.match_pigments(img, w, dm, dh, dirs)
    p = free_target(os.path.join(out_dir, f"{base}_skinmatch_Studio.png"), src, run.taken)
    _write16(p, out)
    run.output(input=src, output=p, kind="skin_match", how="estimated", colour="amber")
    run.res["data"] = plain({"melanin_shift": dm, "haemoglobin_shift": dh, "before": t1, "reference": t2,
                             "how": "estimated", "colour": "amber", "method": SKM.METHOD}, True)


# ====================================================================================================== flatten
def cmd_flatten(a, run: Run) -> None:
    """Flatten light: the baked shading taken out of a skin or cloth colour picture, so it can be a surface colour
    (engine/local/flatten.py). Estimated (amber); the original is kept."""
    from .engine.local import flatten as FLT, skinmodel as SKM
    from .engine.io.export import free_target
    out_dir = out_dir_of(a)
    for src in a.inputs:
        src = src.strip().strip('"')
        if not os.path.isfile(src):
            run.problem(f"{src} does not exist", src)
            continue
        from PIL import Image as _I
        with _I.open(src) as im:
            im.load()
            rgba = np.asarray(im.convert("RGBA")).astype(np.float64) / 255.0
        img = rgba[..., :3]
        mask = rgba[..., 3] > 0.5 if (rgba[..., 3] < 0.99).any() else None
        light = None
        how = a.how or "auto"
        if how == "skin":
            from .engine.check import common as CC
            o = CC.find_person(img.astype(np.float32))
            if o["pts"] is None or o.get("face") is None:
                run.problem("flatten --how skin: no person with a face found; use --how auto", src)
                continue
            sk, feat = _skin_mask(img, o)
            r = SKM.split(img, sk.astype(np.float32), features=feat)
            field = FLT.light_field(img, mask, a.scale)
            s_med = float(np.median(r["shading"][sk])) if sk.any() else 0.0
            sk_gain = np.exp(-(r["shading"] - s_med))
            light = np.where(sk, sk_gain, field)
        flat, gain, rep = FLT.flatten(img, mask, a.strength, light, a.scale)
        base = os.path.splitext(os.path.basename(src))[0]
        p = free_target(os.path.join(out_dir, f"{base}_flat_Studio.png"), src, run.taken)
        arr = np.round(np.clip(flat, 0, 1) * 65535).astype(np.uint16)
        if mask is not None:
            arr = np.concatenate([arr, (rgba[..., 3:] * 65535).astype(np.uint16)], axis=-1)
        write_png_any(p, arr)
        run.output(input=src, output=p, kind="flat", **rep)
        q = free_target(os.path.join(out_dir, f"{base}_light_Studio.png"), src, run.taken)
        write_png_any(q, np.round(np.clip(gain / 4.0, 0, 1) * 65535).astype(np.uint16))
        run.output(input=src, output=q, kind="light_taken_out", how="estimated", colour="amber",
                   scale="value x 4 = the light (1 = unchanged)")
        run.note(f"{os.path.basename(src)}: light spread {rep['light_spread_stops']} stops taken out; lightness "
                 f"spread {rep['lightness_spread_before_stops']} -> {rep['lightness_spread_after_stops']} stops "
                 f"({how})")


# ====================================================================================================== audit
def cmd_audit(a, run: Run) -> None:
    """audit person: every check that applies over one finished person (engine/check/audit.py): one JSON, one
    contact sheet with the flags in colour."""
    from .engine.check import audit as AU, common as CC
    from .engine.io.export import free_target
    if a.action != "person":
        raise Usage("audit: person FOLDER (or --bare, --dressed, --figure, --stills)")
    found = AU.discover(a.folder) if a.folder else {"folder": None}
    for k, v in (("bare", a.bare), ("dressed", a.dressed), ("figure", a.figure_file)):
        if v:
            found[k] = v
    if a.stills:
        for k, f in (("still_front", "full_length_front.png"), ("still_waist", "waist_up.png")):
            pth = os.path.join(a.stills, f)
            found[k] = pth if os.path.isfile(pth) else found.get(k)
    missing = [k for k in ("bare", "dressed", "figure", "still_front") if not found.get(k)]
    for k in missing:
        run.note(f"not found: {k}")
    out_dir = out_dir_of(a)
    name = os.path.basename(os.path.abspath(a.folder).rstrip("\\/")) if a.folder else "person"

    def save(im, tag):
        p = free_target(os.path.join(out_dir, f"{name}_{tag}_Studio.jpg"), a.folder or out_dir, run.taken)
        CC.save_jpeg(im, p)
        return p
    res = AU.run(found, a.height_m, out_dir, save, a.budget_mb if a.budget_mb else 512.0)
    sheet = AU.contact_sheet(res, name)
    p = free_target(os.path.join(out_dir, f"{name}_audit_Studio.jpg"), a.folder or out_dir, run.taken)
    CC.save_jpeg(sheet, p)
    run.output(input=a.folder, output=p, kind="audit_sheet")
    for k, c in res["checks"].items():
        run.note(f"{k}: {c['verdict']}" + (f" ({c['reasons'][0]})" if c["reasons"] else ""))
    run.res["data"] = plain(res, True)


# ====================================================================================================== batch
def cmd_queue(a, run: Run) -> None:
    """The job queue (jobqueue.py): ``queue add stack focus ... --make surface`` returns at once; the job runs in a
    worker of its own until done. ``queue status [ID]``, ``queue start``, ``queue cancel ID|all``."""
    from . import jobqueue
    try:
        run.res["data"] = plain(jobqueue.command(a.action, a.rest), True)
    except ValueError as e:
        raise Usage(str(e)) from None


def cmd_batch(a, run: Run) -> None:
    """Many commands in one run: the Studio starts once, so a queue of small jobs costs no start-up each. The jobs
    file is a JSON list; each job is a list of arguments (["edit", "a.png", "--set", "exposure_ev=0.3"]), one
    command-line string, or {"args": [...], "id": anything}. Each job's own result comes back under "jobs"."""
    import shlex
    from .cli import build_parser
    try:
        text = sys.stdin.read() if a.jobs == "-" else open(a.jobs, encoding="utf-8").read()
        jobs = json.loads(text)
        assert isinstance(jobs, list)
    except OSError as e:
        raise Usage(f"batch: cannot read {a.jobs} ({e})") from None
    except (ValueError, AssertionError):
        raise Usage("batch: the jobs file is a JSON list of jobs") from None
    ap = build_parser()
    run.res["jobs"] = []
    for i, job in enumerate(jobs, 1):
        jid = job.get("id", i) if isinstance(job, dict) else i
        args = job.get("args") if isinstance(job, dict) else job
        if isinstance(args, str):
            args = shlex.split(args, posix=os.name != "nt")
        if not isinstance(args, list) or not args:
            run.problem(f"job {jid}: no arguments")
            run.res["jobs"].append({"id": jid, "ok": False, "problems": [{"text": "no arguments"}]})
            continue
        args = [str(x) for x in args]
        run.say(f"job {jid}: {' '.join(args[:6])}{' ...' if len(args) > 6 else ''}")
        if args[0] not in HANDLERS or args[0] == "batch":
            run.problem(f"job {jid}: {args[0]!r} is not a command batch can run ({', '.join(sorted(HANDLERS))})")
            run.res["jobs"].append({"id": jid, "ok": False, "problems": [{"text": f"unknown command {args[0]}"}]})
            continue
        try:
            ja = ap.parse_args(args)
        except SystemExit:
            run.problem(f"job {jid}: the arguments do not parse ({' '.join(args)})")
            run.res["jobs"].append({"id": jid, "ok": False, "problems": [{"text": "arguments do not parse"}]})
            if a.stop_on_error:
                break
            continue
        r = execute(ja, quiet=True)
        res = dict(r.res, id=jid)
        run.res["jobs"].append(res)
        run.res["outputs"] += [dict(o, job=jid) for o in res["outputs"]]
        if not res["ok"]:
            run.problem(f"job {jid}: " + "; ".join(p["text"] for p in res["problems"]))
            if a.stop_on_error:
                break


# ====================================================================================================== command line
HELP = {
    "edit": "any photo or picture + any settings -> a finished file",
    "clean": "remove noise (the Studio's Clean); best on raw files",
    "relight": "move the light, from the picture's depth (estimated)",
    "colourize": "black and white -> colour (a plausible guess)",
    "restore": "old photos and scans: dust and scratches, stains, printing dots, JPEG damage, colour",
    "jpeg-repair": "undo JPEG blocks and ringing inside what the file allows",
    "descreen": "remove the printing dots from a scan of a printed picture",
    "negative": "a film negative (scanned or photographed) -> a positive",
    "infrared": "infrared / full-spectrum raws: white balance, channel mix or black and white",
    "match": "give pictures the colour of a reference picture or of a look profile",
    "look-profile": "measure a look profile (colour statistics) from reference pictures",
    "depth": "depth map, normal map, coloured view, or depth layers (RGBA) for parallax",
    "cutout": "cut a subject out with a soft edge (RGBA), or write its mask",
    "find": "what the Studio finds in a picture, as data",
    "stack": "focus | superres | pano: frames in, one linear result out; focus --make surface: colour, height, "
             "normal, confidence and agreement maps for games; mosaic: hand-held views of a flat surface (a road, a "
             "floor, a wall) stitched into game surfaces with their measured height",
    "dualpixel": "what a Dual Pixel RAW can make: depth, halves, highlight recovery, 3-D views, a surface for games; "
                 "near-check: which way is near for this camera, voted from receding scenes",
    "stacks": "the focus stacks in a folder or on a card (data), or every stack through jobs (--run surface,depth): "
              "resumable, one JSON result with one entry per file",
    "blender": "a Blender scene (.blend) from a surface or model JSON or a glb: the displaced, textured plane or the "
               "model with its cameras (Blender's place from the Studio's setting, else the RPG Forge's)",
    "intake": "one call per folder of photos (for the RPG Forge): stacks that see one object become a 3-D model, "
              "other stacks and photos become game textures (measured, or estimated from one photo), all listed in "
              "one JSON",
    "model": "a 3-D model of one object from its hand-held stacks in any order (our own camera solver with the Dual "
             "Pixel depth): cameras, points, a textured glb with game LODs, and a Blender dataset when the scan is "
             "good enough",
    "foliage": "leaf cards (colour with alpha, albedo, normal), an atlas sheet and glb files for games, cut out by "
               "measured depth from focus stacks or Dual Pixel photos",
    "schema": "every setting, default, choice and command, as JSON (read this first)",
    "looks": "the looks on this PC",
    "batch": "run many of these commands from a jobs file, in one start",
    "features": "optional features: list them, or install one (download, convert and check a model the Studio does "
                "not ship: sam-large, sam-tiny, lama, depth)",
    "figure": "rigged 3-D figures (GLB): info, regions, measure (head, neck, shoulders, heights in heads), edit (grab, "
              "smooth, inflate, length, width, proportion to a target, eyes align, eye_colour, cover skin through "
              "clothes, and skin heal, clone, soften, blend_line), check, undo, redo, replay a list "
              "from another figure, stills (front, side, three-quarter, close, before/after), export NAME_Studio.glb, "
              "diet (pictures shrunk to a size budget, written as NAME_diet_Studio.glb); check also reports open seams "
              "and loose garment pieces; "
              "points only move, so the rig, face shapes and pictures stay valid",
    "check": "judge pictures of people before spending on them: picture (one start picture: whole person, facing, "
             "arms clear, legs apart, proportions in heads, build, extra limbs, a brief), pose (a bare and a dressed "
             "picture of one person: joint angles, scale, the same person), render (a finished figure's still "
             "against the picture it was made from: outline and cloth part by part, the feet); a verdict pass / "
             "redo / look with reasons, each number measured or estimated, and a picture of what was found",
    "skin": "the skin model (melanin, haemoglobin, shading, shine): split (the default: skin PICTURE --make albedo,"
            "melanin,haemoglobin,shading,shine,blown,confidence,view), measure (the tone by part in a picture, a "
            "figure's still, or a figure's own colour pictures, against the face), match (a picture to a reference "
            "picture's tone; a figure's body and hands to its face, written as NAME_Studio.glb); estimated, amber",
    "flatten": "flatten light: the baked shading taken out of a skin or cloth colour picture (a texture too: only "
               "its islands are read), so it can be a surface colour; writes NAME_flat_Studio.png and the light it "
               "took out (NAME_light_Studio.png); estimated, the original kept",
    "audit": "audit person FOLDER: every check that applies over one finished person of the 3-D tool (its bare and "
             "dressed pictures, its figure, its stills): one JSON and one contact sheet with every flag in colour",
    "queue": "the job queue for long work: add a command line (it runs on its own, one job after another, until done), start held jobs, status, cancel",
}
DATA_COMMANDS = ("schema", "looks", "find", "look-profile", "queue", "features", "figure", "check", "skin",
                 "audit")


def _edit_cmd(name):
    return lambda a, run: cmd_edit(a, run, PRESETS.get(name))


HANDLERS = {
    "edit": _edit_cmd("edit"), "clean": _edit_cmd("clean"), "relight": _edit_cmd("relight"),
    "colourize": _edit_cmd("colourize"), "restore": _edit_cmd("restore"), "jpeg-repair": _edit_cmd("jpeg-repair"),
    "descreen": _edit_cmd("descreen"), "negative": _edit_cmd("negative"), "infrared": _edit_cmd("infrared"),
    "match": _edit_cmd("match"), "look-profile": cmd_look_profile, "depth": cmd_depth, "cutout": cmd_cutout,
    "find": cmd_find, "stack": cmd_stack, "dualpixel": cmd_dualpixel, "schema": cmd_schema, "looks": cmd_looks,
    "batch": cmd_batch, "stacks": cmd_stacks, "foliage": cmd_foliage, "blender": cmd_blender, "model": cmd_model, "intake": cmd_intake,
    "queue": cmd_queue, "features": cmd_features, "figure": cmd_figure, "check": cmd_check, "skin": cmd_skin, "flatten": cmd_flatten, "audit": cmd_audit,
}
COMMANDS = tuple(HANDLERS)


def _parents():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print one JSON result on standard output")
    common.add_argument("--result", default=None, metavar="FILE", help="also write the JSON result to this file")
    inp = argparse.ArgumentParser(add_help=False)
    inp.add_argument("inputs", nargs="+", help="pictures (raw, TIFF, PNG, JPEG) and/or folders of them")
    inp.add_argument("--recursive", action="store_true", help="include subfolders")
    ed = argparse.ArgumentParser(add_help=False)
    ed.add_argument("--recipe", action="append", default=None, metavar="FILE_OR_JSON",
                    help="settings as JSON: a recipe file, inline JSON, or a photo's .psb.json (repeatable)")
    ed.add_argument("--set", action="append", default=None, metavar="NAME=VALUE",
                    help="one setting, e.g. --set light.shadows=30 (repeatable; 'schema' lists them)")
    ed.add_argument("--look", default=None, help="apply a look by name ('looks' lists them)")
    ed.add_argument("--auto", action="store_true", help="start from Make it good")
    ed.add_argument("--use-sidecar", action="store_true", help="start from the photo's own saved edit (.psb.json)")
    ed.add_argument("--fix-lens", action="store_true", help="measure and fix the lens (fringing, distortion)")
    ed.add_argument("--match", default=None, metavar="PICTURE_OR_PROFILE",
                    help="colour match to a reference picture, or to a look profile (.json from look-profile)")
    ed.add_argument("--match-amount", type=float, default=1.0, help="how much of the match to apply, 0..1.5")
    ed.add_argument("--match-sidecar", action="store_true", help="render the reference with its own saved edit")
    out = argparse.ArgumentParser(add_help=False)
    out.add_argument("--out", default=None, metavar="FOLDER", help="where results go (default: outputs/cli)")
    out.add_argument("--out-file", default=None, metavar="FILE", help="the result's exact name (one picture)")
    out.add_argument("--format", default=None, choices=["tiff", "png", "jpeg", "fits"])
    out.add_argument("--space", default=None, choices=["adobergb", "srgb", "prophoto", "displayp3"])
    out.add_argument("--bits", type=int, default=None, choices=[8, 16])
    out.add_argument("--quality", type=int, default=None, help="JPEG quality (default 95)")
    out.add_argument("--long-edge", type=int, default=None, help="resize so the long edge is this many pixels")
    out.add_argument("--compression", default=None, choices=["none", "zip"])
    out.add_argument("--sharpen-for", default=None, choices=["none", "screen", "glossy", "matte"])
    out.add_argument("--tag", default=None, help="a word put in the result's name: NAME_TAG_Studio.ext (so several "
                     "versions of one picture can sit in one folder)")
    out.add_argument("--scale", type=float, default=None, help="render smaller, 0.02..1 (the fast preview path)")
    out.add_argument("--preview", type=int, default=None, metavar="N",
                     help="a quick look: sRGB JPEG, long edge N pixels, named NAME_Preview_Studio.jpg")
    return common, inp, ed, out


def _surface_args(p, stack: bool) -> None:
    """The settings of --make surface / depth (engine/stack/surface.SurfaceParams)."""
    p.add_argument("--ratio", default=None, metavar="M", help="surface: magnification as shot, e.g. 1:2 or 1:1 (gives "
                   "the size of a pixel on the subject in mm)")
    if stack:
        p.add_argument("--step-mm", type=float, default=0.0, help="surface: how far the focus moved between frames, "
                       "in mm (a rail): the height is then in mm")
        p.add_argument("--near", default="auto", choices=["auto", "first", "last"],
                       help="surface: which end of the stack is nearest (auto: measured when the camera's Dual Pixel "
                            "reading is known, else the first frame)")
    p.add_argument("--normals-y", default="up", choices=["up", "down"], help="surface: normal map green = up "
                   "(OpenGL, Godot, Blender) or down (DirectX)")
    p.add_argument("--normal-strength", type=float, default=1.0, help="surface: steepness of the normal map when "
                   "the height is relative (1 = the steep tenth tilts about 45 degrees)")
    p.add_argument("--tileable", nargs="?", const="cut", default=None, choices=["cut", "blend"],
                   help="surface: a repeating texture, the same seams for every file: cut (default: a minimum-error "
                        "cut through each seam: brick, planks) or blend (even, random textures)")
    p.add_argument("--maps", default=None, help="surface: which files, comma list of colour, albedo, height, detail, "
                   "normal, ao, cavity, curvature, orm, roughness, confidence, agreement, gaps, or all (default: "
                   "colour, height, normal, confidence, agreement)")
    p.add_argument("--size", type=int, default=0, help="surface: a square game texture of this many pixels (2048, "
                   "4096 ...) from the measured area's best part (default: as shot)")
    p.add_argument("--scale", dest="scale_by", default=None, metavar="HOW", help="surface: real size from a coin in "
                   "the picture (coin or coin:us_quarter / us_penny / euro_1 ...) or two points a known distance "
                   "apart (click:U1,V1,U2,V2,MM)")


def _long_job_args(p) -> None:
    p.add_argument("--no-cache", action="store_true", help="analyse again even if these frames were analysed "
                   "before with these settings (the analysis cache, beside the app)")
    p.add_argument("--workers", type=int, default=None, help="most frames developed at once (default: a third of "
                   "the cores, as memory allows)")
    p.add_argument("--background", action="store_true", help="run below normal priority (long jobs from another "
                   "program)")


def add_parsers(sub) -> None:
    """Add the tool commands to cli.py's sub-parsers."""
    common, inp, ed, out = _parents()
    full = [inp, ed, out, common]

    p = sub.add_parser("edit", parents=full, help=HELP["edit"])
    p.add_argument("--save-recipe", default=None, metavar="FILE", help="write the settings used as a recipe")
    p.add_argument("--save-sidecar", action="store_true", help="save the settings as the photo's own edit")
    p.add_argument("--dry-run", action="store_true", help="work the settings out and report them; write no picture")

    p = sub.add_parser("clean", parents=full, help=HELP["clean"])
    p.add_argument("--strength", type=float, default=1.0, help="overall strength, 1 = matched to the measured noise")
    p.add_argument("--chroma", type=float, default=None, help="colour-noise strength (default 1.5)")
    p.add_argument("--method", default=None,
                   choices=["hybrid", "fusion", "starlet", "nlm", "mppca", "collab", "learned"])
    p.add_argument("--keep-grain", type=float, default=0.0, help="share of the removed grain put back, 0..1")
    p.add_argument("--auto-strength", action="store_true",
                   help="let each photo choose its own strength, detail first (needs a calibrated camera; "
                        "--strength then leans lighter or heavier from that choice)")

    p = sub.add_parser("relight", parents=full, help=HELP["relight"])
    p.add_argument("--amount", type=float, default=60.0, help="0..100")
    p.add_argument("--azimuth", type=float, default=135.0, help="where the light comes from, degrees")
    p.add_argument("--elevation", type=float, default=35.0, help="how far in front of the picture, degrees")
    p.add_argument("--soft", type=float, default=40.0, help="0 hard .. 100 soft")

    p = sub.add_parser("colourize", parents=full, help=HELP["colourize"])
    p.add_argument("--amount", type=float, default=1.0, help="0..1")
    p.add_argument("--warm", type=float, default=0.0)
    p.add_argument("--tint", type=float, default=0.0)

    p = sub.add_parser("restore", parents=full, help=HELP["restore"])
    p.add_argument("--scratches", type=float, nargs="?", const=50.0, default=None, help="dust and scratches, 0..100")
    p.add_argument("--scratch-size", type=float, default=8.0, help="largest mark to remove, pixels")
    p.add_argument("--stains", type=float, nargs="?", const=100.0, default=None, help="stains / foxing, 0..150")
    p.add_argument("--descreen", type=float, nargs="?", const=100.0, default=None, help="printing dots, 0..100")
    p.add_argument("--jpeg", action="store_true", help="JPEG repair")
    p.add_argument("--colourize", type=float, nargs="?", const=1.0, default=None, help="add colour, 0..1")

    sub.add_parser("jpeg-repair", parents=full, help=HELP["jpeg-repair"])
    p = sub.add_parser("descreen", parents=full, help=HELP["descreen"])
    p.add_argument("--amount", type=float, default=100.0)

    p = sub.add_parser("negative", parents=full, help=HELP["negative"])
    p.add_argument("--kind", dest="negative_kind", default="colour", choices=["colour", "bw"])

    p = sub.add_parser("infrared", parents=full, help=HELP["infrared"])
    p.add_argument("--filter", default="auto", help="auto (guessed from the raw), full, 550, 590, 665, 720, 850")
    p.add_argument("--preset", default=None, help="a look: swap_rb, blue_sky_590, goldie, aerochrome_like, "
                   "mono_best, mono_red, candle_glow (default: the filter's own)")
    p.add_argument("--strength", type=float, default=1.0)

    p = sub.add_parser("match", parents=[inp, out, common], help=HELP["match"])
    p.add_argument("--to", dest="match", required=True, metavar="PICTURE_OR_PROFILE")
    p.add_argument("--amount", dest="match_amount", type=float, default=1.0)
    p.add_argument("--match-sidecar", action="store_true")
    p.add_argument("--recipe", action="append", default=None)
    p.add_argument("--set", action="append", default=None)
    p.add_argument("--save-recipe", default=None, metavar="FILE")

    p = sub.add_parser("look-profile", parents=[inp, common], help=HELP["look-profile"])
    p.add_argument("--save", required=True, metavar="FILE.json")
    p.add_argument("--name", default=None)
    p.add_argument("--use-sidecar", action="store_true")

    p = sub.add_parser("depth", parents=full, help=HELP["depth"])
    p.add_argument("--make", default="map", help="comma list of: map, view, normals, layers (default map)")
    p.add_argument("--layers", type=int, default=3, help="how many depth layers (2..12)")
    p.add_argument("--cuts", type=lambda s: [float(x) for x in s.split(",")], default=None,
                   help="where the layers divide, depth values 0..1 (near = 1), e.g. 0.35,0.7 (default: equal areas)")
    p.add_argument("--feather", type=float, default=0.02, help="softness of a layer's edge, in depth units")
    p.add_argument("--fill", action="store_true", help="make layer 1 a whole background plate (Fill behind the "
                   "nearer layers: invented picture)")
    p.add_argument("--fill-size", type=int, default=768, help="long edge the fill is worked out at")
    p.add_argument("--fill-method", default="auto", choices=["auto", "lama", "patchmatch"],
                   help="auto = LaMa for the layout when installed, PatchMatch for the texture")
    p.add_argument("--normals-y", default="up", choices=["up", "down"], help="green = up (OpenGL, Godot, Blender) "
                   "or down (DirectX)")

    p = sub.add_parser("cutout", parents=full, help=HELP["cutout"])
    p.add_argument("--person", nargs="?", const="person", default=None,
                   choices=["person", "background", "skin", "face", "hair", "clothes", "arms", "legs", "torso"])
    p.add_argument("--click", action="append", default=None, metavar="U,V", help="a point on the object (repeatable)")
    p.add_argument("--avoid", action="append", default=None, metavar="U,V", help="a point NOT on it (repeatable)")
    p.add_argument("--model", default=None, choices=["classic", "tiny", "large"],
                   help="SAM 2.1 size, or the Studio's own method. For --click the default is classic; for --person "
                        "the default is Tiny when installed (fast), else Large, else classic")
    p.add_argument("--probability", action="store_true", help="--person: the old soft person probability instead "
                   "of a decided cut-out (what an adjustment mask uses)")
    p.add_argument("--who", default="largest", choices=["largest", "all"], help="--person: the largest person (a "
                   "portrait's sitter) or everyone")
    p.add_argument("--edge", default="guided", choices=["guided", "closed-form"], help="--person: how the edge "
                   "band is solved: the guided filter (fast; the bench's winner on dark, busy backgrounds) or "
                   "closed-form matting (Levin et al.; can do better on light, clean backgrounds; slower)")
    p.add_argument("--hair-gaps", default="none", choices=["none", "gaps", "all"], help="--person: also decide "
                   "the gaps between curls from the photo's colours (experimental; did not beat none on the bench)")
    p.add_argument("--graph-cut", action="store_true", help="--person without SAM: relabel a wide edge band by an "
                   "iterated graph cut on the photo's colours (experimental; did not beat the colour vote on the bench)")
    p.add_argument("--decontaminate", action=argparse.BooleanOptionalAction, default=True,
                   help="--person with rgba: write the subject's own colour in the edge, not the background's")
    p.add_argument("--depth-range", default=None, metavar="LO,HI", help="by distance, as the Studio's depth mask")
    p.add_argument("--depth-measured", action="store_true", help="the subject by its MEASURED depth (a focus "
                   "stack's result or a Dual Pixel RAW): the region at --click U,V, or the largest near one")
    p.add_argument("--luminance", default=None, metavar="LO,HI", help="by screen brightness 0..1")
    p.add_argument("--colour", default=None, metavar="HUE,WIDTH", help="by colour: OKLCh hue and width in degrees")
    p.add_argument("--chroma", type=float, default=0.03, help="for --colour: least colourfulness 0..1")
    p.add_argument("--skin", action="store_true")
    p.add_argument("--shape", action="append", default=None, metavar="JSON", help="any mask shape (repeatable)")
    p.add_argument("--combine", default="intersect", choices=["add", "subtract", "intersect"],
                   help="how a second selection joins the first (default intersect)")
    p.add_argument("--soft", type=float, default=0.1, help="softness of a range's ends")
    p.add_argument("--invert", action="store_true")
    p.add_argument("--feather", type=float, default=0.0, help="blur the edge, full-size pixels")
    p.add_argument("--hard", type=float, default=None, metavar="LEVEL", help="firm the edge up round this alpha "
                   "(e.g. 0.5): for leaves, fences and other see-through things")
    p.add_argument("--hard-width", type=float, default=0.2)
    p.add_argument("--make", default="rgba", choices=["rgba", "mask", "both", "trimap"])

    p = sub.add_parser("find", parents=[inp, ed, common], help=HELP["find"])
    p.add_argument("--what", default="size,stats", help="comma list of: " + ", ".join(FINDERS))
    p.add_argument("--ratio", type=float, default=None, help="crops: width / height wanted")
    p.add_argument("--method", default=None, help="crops: a composition method")
    p.add_argument("--n", type=int, default=3, help="crops: how many")
    p.add_argument("--full", action="store_true", help="include bulky data (bitmaps, every face point)")

    p = sub.add_parser("stack", parents=[common], help=HELP["stack"])
    p.add_argument("kind", choices=["focus", "superres", "pano", "mosaic"])
    p.add_argument("inputs", nargs="+")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--out", default=None, metavar="FOLDER", help="default: beside the first frame")
    p.add_argument("--set", action="append", default=None, metavar="NAME=VALUE",
                   help="a setting of that tool ('schema' lists them under stack)")
    p.add_argument("--mode", default="handheld", help="superres: handheld, clean, moon or sky")
    p.add_argument("--factor", type=float, default=1.0, help="pano: build smaller (0.25 = quarter size)")
    p.add_argument("--ruler", default=None, metavar="VIEW:U1,V1,U2,V2,MM", help="mosaic: two points of a ruler in "
                   "one view (0..1 of that view's picture) and their distance in mm: the size becomes exact")
    p.add_argument("--pieces", default=None, metavar="X0,Y0,X1,Y1;...", help="mosaic: boxes (0..1 of the result) "
                   "cut out with all their maps as decals")
    p.add_argument("--make", default="merge", help="focus: comma list of merge (the linear result), depth (height, "
                   "confidence, agreement + JSON: fast) and surface (colour, height, normal, confidence, agreement "
                   "+ JSON, for games); default merge")
    _surface_args(p, stack=True)
    _long_job_args(p)

    p = sub.add_parser("dualpixel", parents=[inp, common], help=HELP["dualpixel"])
    p.add_argument("--make", default="report,depth", help="comma list of: " + ", ".join(DP_MAKES))
    p.add_argument("--out", default=None, metavar="FOLDER")
    p.add_argument("--swap", action="store_true", help="the halves are the other way round (near / far swapped)")
    p.add_argument("--strength", type=float, default=1.0, help="hdr: highlight recovery strength")
    p.add_argument("--view-scale", type=float, default=0.5, help="anaglyph / sbs size")
    p.add_argument("--boost", type=float, default=1.0, help="wiggle: exaggerate the 3-D")
    _surface_args(p, stack=False)

    p = sub.add_parser("stacks", parents=[common], help=HELP["stacks"])
    p.add_argument("inputs", nargs="+", help="folders (searched down through sub-folders), a card, or files")
    p.add_argument("--run", default="", help="comma list of jobs for every stack: " + ", ".join(STACKS_RUN) +
                   " (default: none, only list the stacks)")
    p.add_argument("--out", default=None, metavar="FOLDER", help="where results go (default: a 'Studio surfaces' "
                   "folder beside the photos)")
    p.add_argument("--set", action="append", default=None, metavar="NAME=VALUE",
                   help="a Focus Stack setting ('schema' lists them under stack.focus)")
    p.add_argument("--strictness", default="normal", choices=["gentle", "normal", "strict"],
                   help="how readily Card to Stacks leaves a frame out")
    p.add_argument("--restart", action="store_true", help="start again instead of carrying on from the job file")
    _surface_args(p, stack=True)
    _long_job_args(p)

    p = sub.add_parser("foliage", parents=[common], help=HELP["foliage"])
    p.add_argument("inputs", nargs="+", help="the frames of one stack, one Dual Pixel photo, or folders of stacks")
    p.add_argument("--make", default="cards,atlas,glb", help="comma list of: " + ", ".join(
        ("cards", "atlas", "glb")) + " (default all)")
    p.add_argument("--out", default=None, metavar="FOLDER", help="default: beside the photos")
    p.add_argument("--size", type=int, default=0, help="the atlas sheet, a power of two (default: as small as holds "
                   "the leaves at full size)")
    p.add_argument("--pick", type=int, default=0, help="keep at most N leaves, largest first (default: all)")
    p.add_argument("--triangles", type=int, default=600, help="the bent leaf mesh's size (200..800 usual)")
    p.add_argument("--ratio", default=None, metavar="M", help="magnification as shot (1:2 ...): sizes in mm")
    p.add_argument("--scale", dest="scale_by", default=None, metavar="HOW", help="coin, coin:NAME or "
                   "click:U1,V1,U2,V2,MM: sizes in mm")
    p.add_argument("--set", action="append", default=None, metavar="NAME=VALUE", help="a Focus Stack setting")
    _long_job_args(p)

    p = sub.add_parser("model", parents=[common], help=HELP["model"])
    p.add_argument("inputs", nargs="+", help="a folder of one object's stacks (or several folders), or Focus Stack "
                   "results with their depth beside them, or Dual Pixel photos")
    p.add_argument("--make", default="cameras,points,glb,dataset", help="comma list of: cameras, points, mesh, glb, "
                   "obj, dataset (the Blender dataset: only when the scan passes the quality gate), or all")
    p.add_argument("--out", default=None, metavar="FOLDER", help="default: a 'Studio models' folder beside the photos")
    p.add_argument("--triangles", type=int, default=30000, help="the game mesh (LOD0) size")
    p.add_argument("--lods", action="store_true", help="also LOD1 (a quarter) and LOD2 (a fifteenth)")
    p.add_argument("--ground-cut", action="store_true", help="cut the model at the ground it stands on")
    p.add_argument("--atlas", type=int, default=4096, help="the texture's largest side")
    p.add_argument("--affine", default="auto", help="auto | on | off: describe views as if seen tilted, to match "
                   "views far round the object (auto: only where plain matching cannot join them)")
    p.add_argument("--no-depth", action="store_true", help="plain structure from motion, no Dual Pixel depth (for "
                   "comparison)")
    p.add_argument("--no-gate", action="store_true", help="write the Blender dataset even when the scan is not good "
                   "enough (the reasons are still written in it)")
    p.add_argument("--length-m", type=float, default=None, metavar="M", help="the object's longest side in metres, "
                   "when you know it (else the model is in relative units: the same shape, only the size unknown)")
    p.add_argument("--set", action="append", default=None, metavar="NAME=VALUE", help="a Focus Stack setting")
    _long_job_args(p)

    p = sub.add_parser("intake", parents=[common], help=HELP["intake"])
    p.add_argument("folder", help="one folder of photos (stacks, Dual Pixel photos, ordinary photos, Focus Stack results)")
    p.add_argument("--out", default=None, metavar="FOLDER", help="default: a 'Studio intake' folder inside it")
    p.add_argument("--size", type=int, default=2048, help="textures: the game size (square)")
    p.add_argument("--no-tile", action="store_true", help="textures: do not make them tile")
    p.add_argument("--leaves", action="store_true", help="also leaf cards from stacks of leaves")
    p.add_argument("--triangles", type=int, default=30000, help="models: the game mesh size")
    p.add_argument("--no-lods", action="store_true", help="models: no LOD1 / LOD2")
    p.add_argument("--affine", default="auto", help="auto | on | off (see 'model')")
    p.add_argument("--length-m", type=float, default=None, metavar="M", help="models: the object's longest side, "
                   "when known")
    p.add_argument("--no-reliefs", action="store_true", help="no front-only relief meshes for the views that do not "
                   "join an object")
    p.add_argument("--relief-depth", type=float, default=None, metavar="R", help="reliefs: depth as a share of the "
                   "subject's width (default: estimated, 0.5)")
    p.add_argument("--set", action="append", default=None, metavar="NAME=VALUE", help="a Focus Stack setting")
    _long_job_args(p)

    p = sub.add_parser("blender", parents=[common], help=HELP["blender"])
    p.add_argument("inputs", nargs="+", help="NAME_surface_Studio.json, NAME_model_Studio.json or a .glb")
    p.add_argument("--out", default=None, metavar="FOLDER", help="where the .blend goes (default: beside the input)")
    p.add_argument("--open", action="store_true", help="open Blender with the scene instead of saving it in the "
                   "background")

    p = sub.add_parser("schema", parents=[common], help=HELP["schema"])
    p.add_argument("setting", nargs="?", default=None, help="one setting or group, e.g. light or light.shadows")
    sub.add_parser("looks", parents=[common], help=HELP["looks"])
    p = sub.add_parser("features", parents=[common], help=HELP["features"])
    p.add_argument("action", choices=("list", "install"), help="list the optional features, or install one")
    p.add_argument("id", nargs="?", default=None, help="install: sam-large, sam-tiny, lama or depth")
    p = sub.add_parser("audit", parents=[common], help=HELP["audit"])
    p.add_argument("action", choices=("person",), help="person")
    p.add_argument("folder", nargs="?", default=None, help="the person's folder (the 3-D tool's work folder for them)")
    p.add_argument("--bare", default=None, help="the bare start picture (instead of finding it)")
    p.add_argument("--dressed", default=None, help="the dressed start picture")
    p.add_argument("--figure", dest="figure_file", default=None, help="the delivered figure (.glb)")
    p.add_argument("--stills", default=None, metavar="FOLDER", help="a folder of stills (full_length_front.png, "
                   "waist_up.png)")
    p.add_argument("--height-m", type=float, default=None, help="the figure's height in metres (sizes in cm)")
    p.add_argument("--budget-mb", type=float, default=None, help="the pictures' budget in MB in memory (default 512; "
                   "a tool that counts in MiB gives its budget converted)")
    p.add_argument("--out", default=None, metavar="FOLDER", help="where the sheet and views go (default outputs/cli)")

    p = sub.add_parser("flatten", parents=[common], help=HELP["flatten"])
    p.add_argument("inputs", nargs="+", help="colour pictures (PNG, JPEG, TIFF; an alpha channel says where the "
                   "surface is)")
    p.add_argument("--how", default=None, choices=("auto", "skin"), help="auto: the smooth light read from the "
                   "picture (default); skin: on a person's skin, the skin model's own shading")
    p.add_argument("--strength", type=float, default=1.0, help="0..1, how much of the light is taken out")
    p.add_argument("--scale", type=float, default=0.04, help="how large a change counts as light, as a share of "
                   "the picture (default 0.04; larger keeps more of the shading)")
    p.add_argument("--out", default=None, metavar="FOLDER", help="where results go (default outputs/cli)")

    p = sub.add_parser("skin", parents=[common], help=HELP["skin"])
    p.add_argument("inputs", nargs="+", help="[split | measure | match] then PICTURE (measure and match: or "
                   "FIGURE.glb); with no action word, split")
    p.add_argument("--make", default=None, help="split: comma list of albedo, melanin, haemoglobin, shading, shine, "
                   "blown, confidence, view (default all)")
    p.add_argument("--who", default="largest", choices=("largest", "all"), help="split: whose skin (the largest "
                   "person; all: not yet, the largest is used and said)")
    p.add_argument("--kind", default=None, choices=("picture", "still"), help="measure: a photograph or generated "
                   "picture (loose limits: light falls off down a body) or a still of a figure (tight limits)")
    p.add_argument("--to", default=None, metavar="PICTURE", help="match: the picture whose skin tone to take")
    p.add_argument("--still", default=None, metavar="PICTURE", help="match FIGURE.glb: measure the shifts in this "
                   "still of the figure (its light and shaders included) instead of in its colour pictures")
    p.add_argument("--only", default=None, metavar="GROUPS", help="match FIGURE.glb: only these parts are moved "
                   "(comma list of chest, neck, arms, hands, legs), e.g. --only hands")
    p.add_argument("--set", action="append", default=None, metavar="NAME=VALUE", help="a limit (schema: "
                   "skin.limits)")
    p.add_argument("--no-view", action="store_true", help="measure: do not write the picture of the parts")
    p.add_argument("--out", default=None, metavar="FOLDER", help="where results go (default outputs/cli; a figure "
                   "beside itself)")

    p = sub.add_parser("check", parents=[common], help=HELP["check"])
    p.add_argument("action", choices=CHECK_ACTIONS, help="picture PICTURE | pose BARE DRESSED | render STILL PICTURE")
    p.add_argument("inputs", nargs="+", help="the picture(s): PNG, JPEG or TIFF")
    p.add_argument("--brief", default=None, metavar="JSON_OR_FILE", help="picture: what the person should be, as "
                   "numbers: {\"shoulders_to_hips\": [1.35, 1.7], \"waist_to_hips\": [0.75, 0.9], \"heads_tall\": "
                   "[7, 7.8], \"hair\": \"short\"} (a single number means within 7 percent)")
    p.add_argument("--like", default=None, metavar="PICTURE", help="picture: another picture of the same person (the "
                   "dressed one the bare one was made from): is it the same person (face shape and skin)?")
    p.add_argument("--height-m", type=float, default=None, help="render: the figure's height in metres, for sizes in "
                   "cm (default 1.75, and the result says it was not given)")
    p.add_argument("--skip-above-crown", action="store_true", help="render: leave the picture's outline above its "
                   "crown out of what the still lacks (hair tied up that the figure is not meant to have)")
    p.add_argument("--surface", action="store_true", help="render: also the surface, part by part: the still's colour "
                   "against the picture's, the fine detail kept (and with --key the key's colour left on the cloth)")
    p.add_argument("--key", default=None, choices=("green", "blue", "magenta"), help="render: the share of the "
                   "cloth in this key colour (implies --surface)")
    p.add_argument("--portrait", action="store_true", help="picture: is it a portrait fit to bake onto a head (the "
                   "face turned or tilted, eyes, mouth, light, size, hair over the brows); each reason its own verdict")
    p.add_argument("--points", action="store_true", help="picture: also give the body finder's points and the face "
                   "mesh's points (pixels) in the result, and the --like picture's")
    p.add_argument("--set", action="append", default=None, metavar="NAME=VALUE", help="a limit (schema: "
                   "check.limits), e.g. --set arm_angle_min=20 or --set covered_deg=[2,4]")
    p.add_argument("--no-view", action="store_true", help="do not write the picture of what was found")
    p.add_argument("--out", default=None, metavar="FOLDER", help="where the picture of what was found goes "
                   "(default outputs/cli)")

    p = sub.add_parser("figure", parents=[common], help=HELP["figure"])
    p.add_argument("action", choices=FIGURE_ACTIONS, help="info, regions, measure, check (eyes, skin through the "
                   "clothes, proportions), edit (one step), undo, redo, replay (another figure's list), stills, export "
                   "(NAME_Studio.glb)")
    p.add_argument("figure", help="the figure: a rigged .glb (never changed; its edits are kept beside it in "
                   "FIGURE.glb.figure.jsonl)")
    p.add_argument("--tool", default=None, choices=FIGURE_TOOLS, help="edit: the tool")
    p.add_argument("--region", default=None, help="edit: the place by name (head, jaw, neck, shoulders, shoulder_l, "
                   "chest, waist, hips, upper_arm_l, lower_arm_r, hand_l, upper_leg_l, lower_leg_r, foot_l ..., or "
                   "mark:NAME from the maker's marks); stills: the region to show close")
    p.add_argument("--side", default=None, choices=("front", "back", "left", "right", "top", "bottom"),
                   help="edit: which side of the region a brush tool works on (default front)")
    p.add_argument("--at", default=None, metavar="X,Y,Z", help="edit: a point on the figure (metres, its own space; "
                   "'regions' gives each region's start and end)")
    p.add_argument("--path", default=None, metavar="X,Y,Z;X,Y,Z", help="edit: a brush stroke, points along it")
    p.add_argument("--source", default=None, metavar="X,Y,Z", help="clone and heal: where the skin is taken from")
    p.add_argument("--parts", default=None, metavar="A,B", help="blend_line: the two parts whose meeting line is "
                   "blended (mesh names, default the head and the body); cover and check: the skin part and the "
                   "cloth part (default: found by their names)")
    p.add_argument("--move", default=None, metavar="DX,DY,DZ|up=M,...", help="grab: the move, as three numbers "
                   "or as up=, down=, forward=, back=, left=, right= (metres, the figure's own left)")
    p.add_argument("--amount", type=float, default=None, help="length: -0.5..0.5 (-0.15 = 15 percent shorter); width: "
                   "-0.4..0.4")
    p.add_argument("--which", default=None, choices=("all", "side", "front", "cloth", "skin"), help="width: round "
                   "the bone (all), left-right only (side) or front-back only (front); cover: lift the cloth over "
                   "the skin (cloth, the default) or press the skin under (skin)")
    p.add_argument("--eye", default=None, choices=("both", "left", "right"), help="eyes, eye_colour: which eye "
                   "(default both)")
    p.add_argument("--mode", default=None, choices=("align", "turn", "move"), help="eyes: align (each eye behind the "
                   "middle of its opening, looking straight ahead; the default), turn (--move left=DEG,up=DEG), "
                   "move (--move left=M,up=M,forward=M)")
    p.add_argument("--converge", type=float, default=None, help="eyes align: look at a point this many metres in "
                   "front instead of straight ahead")
    p.add_argument("--preset", default=None, choices=("blue", "green", "hazel", "grey", "amber", "brown", "violet",
                   "custom"), help="eye_colour: the colour (custom: --number hue=245 --number sat=0.2 --number "
                   "light=0.6); --amount 0..1 how much")
    p.add_argument("--measure", default=None, choices=("neck", "heads_tall", "shoulders", "head_ratio",
                   "neck_to_jaw"), help="proportion: what to set (neck: a share of the head; heads_tall; shoulders: "
                   "in heads; head_ratio: width over height; neck_to_jaw: neck width over jaw width)")
    p.add_argument("--to", type=float, default=None, help="proportion: the value wanted (e.g. --measure neck --to "
                   "0.4)")
    p.add_argument("--by", type=float, default=None, help="proportion: a change of the measure as a share (-0.1: a "
                   "tenth less)")
    p.add_argument("--how", default=None, choices=("legs", "torso"), help="proportion heads_tall: by the legs (the "
                   "default) or by the chest and waist")
    p.add_argument("--margin", type=float, default=None, help="cover: how far clear of the skin the cloth sits, "
                   "metres (default 0.002)")
    p.add_argument("--number", action="append", default=None, metavar="NAME=VALUE", help="edit: any other number "
                   "of the tool (repeatable)")
    p.add_argument("--radius", type=float, default=None, help="brush tools: radius in metres")
    p.add_argument("--strength", type=float, default=None, help="brush tools: 0..1 (inflate -1..1)")
    p.add_argument("--soft", type=float, default=None, help="brush tools: the soft edge, 0 (hard) .. 1 (soft)")
    p.add_argument("--width", type=float, default=None, help="blend_line: how far each side "
                   "of the line is blended, metres (default 0.04)")
    p.add_argument("--symmetry", action="store_true", help="edit: the same on the other side of the body")
    p.add_argument("--step", default=None, metavar="JSON", help="edit: the whole step as JSON {tool, place, "
                   "numbers} (or a file holding it)")
    p.add_argument("--who", default=None, choices=("hand", "command", "claude"), help="edit: who made the step "
                   "(default: claude through the connector, else command)")
    p.add_argument("--dry-run", action="store_true", help="edit: try the step and report it; the list is not "
                   "changed")
    p.add_argument("--steps", type=int, default=None, help="undo / redo: how many steps (default 1)")
    p.add_argument("--from-edits", default=None, metavar="FILE", help="replay: another figure's "
                   "FIGURE.glb.figure.jsonl (same layout) whose steps are added to this figure's list")
    p.add_argument("--edits", default=None, metavar="FILE", help="keep the edit list here instead of beside the "
                   "figure")
    p.add_argument("--original", action="store_true", help="measure / stills: the figure as it was, without its "
                   "edits")
    p.add_argument("--views", default=None, help="stills: comma list of front, side, back, three_quarter, close "
                   "(default front,side,three_quarter,close)")
    p.add_argument("--pair", action="store_true", help="stills: also the before/after pair (what moved in cyan)")
    p.add_argument("--pair-only", action="store_true", help="stills: only the before/after pair (the first of "
                   "--views)")
    p.add_argument("--stills", action="store_true", help="edit, replay, export: also write stills of the result "
                   "and a before/after pair")
    p.add_argument("--size", type=int, default=None, help="stills: each view's size in pixels (default 512)")
    p.add_argument("--preview", type=int, default=None, metavar="N", help="stills at N pixels each, returned to the "
                   "model through the connector (any action)")
    p.add_argument("--budget-mb", type=float, default=512.0, help="diet: the pictures' budget in MB (default 512)")
    p.add_argument("--budget-of", default=None, choices=("memory", "file"), help="diet: memory (as a game engine "
                   "holds them: width x height x 4, with mipmaps; the default) or the file's own bytes")
    p.add_argument("--floor", type=int, default=None, help="diet: no picture's short side below this (default 256; "
                   "the head's colour picture 1024)")
    p.add_argument("--out", default=None, metavar="FOLDER", help="stills: where they go (default outputs/cli); "
                   "export: where NAME_Studio.glb goes (default beside the figure)")
    p.add_argument("--tag", default=None, help="export: a word in the name, NAME_TAG_Studio.glb")
    p.add_argument("--from", dest="from_check", default=None, metavar="CHECK.json", help="mend: the JSON of a check "
                   "(figure check, check render, skin measure, audit person: each finding names its mend); without "
                   "it, the figure is checked first")
    p.add_argument("--only", default=None, metavar="FINDINGS", help="mend: only these findings (comma list of "
                   "their names or kinds: sheet_edges, open_seam, sleeve, skin_through_cloth, eyes)")
    p.add_argument("--no-stills", action="store_true", help="mend: no before/after stills")
    p.add_argument("--pose", default=None, metavar="POSE|JSON", help="check: the garment checked again on the "
                   "figure posed (arms_down, arms_up, stride, knee_bend, twist, or {region: {forward, apart, "
                   "twist}}); the file is not changed")

    p = sub.add_parser("queue", parents=[common], help=HELP["queue"])
    p.add_argument("action", choices=("add", "start", "status", "list", "cancel"), help="add a job, start held jobs, "
                   "status (all, or one job by id), cancel (a job id, or all)")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="add: [--hold] then the command line of the job (e.g. stack "
                   "focus a.CR3 b.CR3 --make surface); status/cancel: a job id; start: job ids (default all held)")

    p = sub.add_parser("batch", parents=[common], help=HELP["batch"])
    p.add_argument("jobs", help="a JSON file of jobs ('-' reads standard input)")
    p.add_argument("--stop-on-error", action="store_true")


def execute(a, quiet: bool = False) -> Run:
    """Run one parsed command; every failure ends up in the result, never as a traceback on the screen."""
    run = Run(a, a.cmd, quiet)
    try:
        HANDLERS[a.cmd](a, run)
    except Usage as e:
        run.usage = True
        run.problem(str(e))
    except KeyboardInterrupt:
        raise
    except Exception as e:                                # noqa: BLE001
        run.problem(f"{a.cmd}: {e}", exc=e)
    run.finish()
    return run


def dispatch(a) -> int:
    if getattr(a, "json", False):
        console_to_stderr()
    run = execute(a)
    res = plain(run.res, True)
    if getattr(a, "result", None):
        os.makedirs(os.path.dirname(os.path.abspath(a.result)) or ".", exist_ok=True)
        tmp = a.result + ".partial"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        os.replace(tmp, a.result)
    if getattr(a, "json", False):
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
    else:
        if a.cmd in DATA_COMMANDS and run.code != 2:
            print(json.dumps(res.get("data", res["outputs"]), indent=2))
        n = sum(1 for o in res["outputs"] if o.get("output"))
        print(f"Done: {n} file(s) written, {len(res['problems'])} problem(s), {res['seconds']} s.")
    return run.code
