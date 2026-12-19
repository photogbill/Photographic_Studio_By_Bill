"""The list of edits kept beside a figure (BUILD_PLAN_FIGURE 0.4 items 1, 2).

    FIGURE.glb.figure.jsonl      JSON Lines: a header line, then one line per stroke or command

    {"studio_figure_edits": 1, "figure": "model.glb", "sha256": "...", "layout": [["Body", 25249], ...]}
    {"n": 1, "tool": "length", "place": {"region": "neck"}, "numbers": {"amount": -0.15}, "who": "claude",
     "when": "2026-12-17 23:10:04", "state": "done"}

The edited figure is always the original plus the steps that are ``done``, worked out from the start (``replay``).
Undo marks the last done step ``undone``; redo marks the first undone step done again; a new step drops the undone
ones. The file is written whole beside its place and moved in, so it is never half-written. Nothing here deletes a
file. No Qt here.
"""
from __future__ import annotations

import json
import os
import time

from . import glb as G
from . import tools as TL

MARK = "studio_figure_edits"
WHO = ("hand", "command", "claude")
SKIN_TOOLS = ("heal", "clone", "soften", "blend_line")
EYE_TOOLS = ("eyes", "eye_colour")
CLOTH_TOOLS = ("cover",)
BODY_TOOLS = ("proportion",)
MEND_TOOLS = ("even_seams", "turn", "pose_match", "close_seam", "relax", "hem", "heal_auto", "symmetry", "mass", "fit_outline", "decast", "skin_match")
ALL_TOOLS = TL.SHAPE_TOOLS + SKIN_TOOLS + EYE_TOOLS + CLOTH_TOOLS + BODY_TOOLS + MEND_TOOLS


def list_path(figure_path: str) -> str:
    return os.path.abspath(figure_path) + ".figure.jsonl"


class EditList:
    """The steps of one figure, read from (and written to) the file beside it."""

    def __init__(self, figure_path: str, fig: "G.Figure | None" = None, path: str | None = None):
        self.figure_path = os.path.abspath(figure_path)
        self.path = path or list_path(figure_path)
        self.header: dict = {}
        self.steps: list = []
        if os.path.isfile(self.path):
            self._read()
        if fig is not None and not self.header:
            self.header = {MARK: 1, "figure": os.path.basename(fig.path), "sha256": fig.sha256,
                           "layout": fig.layout()}

    def _read(self):
        with open(self.path, encoding="utf-8") as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            try:
                d = json.loads(ln)
            except ValueError:
                raise G.FigureError(f"line {i + 1} of {os.path.basename(self.path)} is not JSON") from None
            if i == 0 and isinstance(d, dict) and MARK in d:
                self.header = d
                continue
            if not isinstance(d, dict) or "tool" not in d:
                raise G.FigureError(f"line {i + 1} of {os.path.basename(self.path)} is not an edit")
            self.steps.append(d)

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".partial"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(self.header, separators=(", ", ": ")) + "\n")
            for s in self.steps:
                fh.write(json.dumps(s, separators=(", ", ": ")) + "\n")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------------------ steps
    def done(self) -> list:
        return [s for s in self.steps if s.get("state", "done") == "done"]

    def add(self, tool: str, place: dict, numbers: dict, who: str = "command") -> dict:
        if tool not in ALL_TOOLS:
            raise ValueError(f"no tool {tool!r} (tools: {', '.join(ALL_TOOLS)})")
        if who not in WHO:
            who = "command"
        self.steps = self.done()                          # a new step after undo drops the undone ones
        step = {"n": len(self.steps) + 1, "tool": tool, "place": place or {}, "numbers": numbers or {},
                "who": who, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "state": "done"}
        self.steps.append(step)
        return step

    def undo(self, n: int = 1) -> list:
        out = []
        for _ in range(max(1, int(n))):
            d = [s for s in self.steps if s.get("state", "done") == "done"]
            if not d:
                break
            d[-1]["state"] = "undone"
            out.append(d[-1])
        return out

    def redo(self, n: int = 1) -> list:
        out = []
        for _ in range(max(1, int(n))):
            u = [s for s in self.steps if s.get("state") == "undone"]
            if not u:
                break
            u[0]["state"] = "done"
            out.append(u[0])
        return out

    def check_layout(self, fig: "G.Figure") -> None:
        lay = self.header.get("layout")
        if lay and [list(x) for x in lay] != fig.layout():
            raise G.FigureError("these edits were made on a figure with another layout (other parts or point "
                                "counts), so they cannot be replayed onto this one")


def apply_step(st: "TL.State", step: dict) -> dict:
    """One step onto the state; what it did."""
    tool = step.get("tool")
    if tool in TL.HANDLERS:
        r = TL.HANDLERS[tool](st, step)
    elif tool in SKIN_TOOLS:
        from . import skin
        r = skin.HANDLERS[tool](st, step)
    elif tool in EYE_TOOLS:
        from . import eyes
        r = eyes.HANDLERS[tool](st, step)
    elif tool in CLOTH_TOOLS:
        from . import cloth
        r = cloth.HANDLERS[tool](st, step)
    elif tool in BODY_TOOLS:
        from . import proportion
        r = proportion.HANDLERS[tool](st, step)
    elif tool in MEND_TOOLS:
        from . import mend
        r = mend.handler(tool)(st, step)
    else:
        raise ValueError(f"no tool {tool!r} (tools: {', '.join(ALL_TOOLS)})")
    st.steps += 1
    st.invalidate()
    return r


def replay(fig: "G.Figure", steps: list, progress=None) -> tuple:
    """The figure with these steps applied from the start: (state, what each step did)."""
    st = TL.new_state(fig)
    did = []
    for i, s in enumerate(steps):
        if progress:
            progress((i + 1) / max(len(steps), 1), f"step {i + 1} of {len(steps)}: {s.get('tool')}")
        did.append(apply_step(st, s))
    return st, did


def changes(st: "TL.State") -> "G.Changes":
    moves = {k: st.joint_off[k] for k in range(len(st.joint_off)) if (st.joint_off[k] != 0).any()}
    return G.Changes(st.X, dict(st.deltas), moves, dict(st.images), st.steps)
