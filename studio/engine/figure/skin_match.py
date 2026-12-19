"""The body's and hands' colour pictures brought to the head's skin tone, as a step of the edit list
(BUILD_PLAN_MEND.md M12: the mend ``skin measure`` names for a tone finding).

It is ``skin match FIGURE.glb`` (check/skintone.match_figure: the skin model's melanin and haemoglobin moved, the
shading and shine left alone) worked on the pictures as the edits have left them, so it can be undone, replayed and
run by ``figure mend``.

    {"tool": "skin_match", "place": {"only": ["hands"]} (default: every part), "numbers": {}}

No Qt here.
"""
from __future__ import annotations

METHODS = {
    "skin_match": ("A body or hands lighter, pinker or paler than the face in the figure's own pictures: their "
                   "pigments moved to the face's, the shading and shine left as they are.",
                   "Moves pigment, not light: a lightness difference that comes from the bake's shading stays; skin "
                   "under the figure's own cloth is moved too (no still shows it)."),
}


class _Now:
    """The figure as the edits have left its pictures (what skintone reads through image_array)."""

    def __init__(self, st):
        self._st = st

    def __getattr__(self, k):
        return getattr(self._st.fig, k)

    def image_array(self, i):
        from .skin import picture
        return picture(self._st, int(i)).copy()


def tone(st) -> dict:
    """skin measure on the figure as it stands now."""
    from ..check import skintone as STN
    r = STN.measure_figure(_Now(st))
    r.pop("_texels", None)
    return r


def skin_match(st, step: dict) -> dict:
    from ..check import skintone as STN
    from .skin import picture
    place = step.get("place") or {}
    only = place.get("only") or (step.get("numbers") or {}).get("only")
    if isinstance(only, str):                             # from the command line: --number only=hands,arms
        only = [x.strip() for x in only.split(",") if x.strip()]
    before = tone(st)
    images, rep = STN.match_figure(_Now(st), None, None, only=only or None)
    for im, arr in images.items():
        pic = picture(st, im)
        pic[...] = arr
    after = tone(st)

    def by_part(r):
        return {g: {"verdict": p.get("verdict"), "reads": p.get("reads")} for g, p in (r.get("parts") or {}).items()}
    return {"shifts": rep, "only": only, "before": by_part(before), "after": by_part(after),
            "verdict_before": before["verdict"], "verdict_after": after["verdict"], "how": "measured"}


HANDLERS = {"skin_match": skin_match}
