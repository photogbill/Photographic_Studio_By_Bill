# Paint: the painter's workspace and blending brushes (build plan)

Written 2026-11-30 for Claude Opus to build from, phase by phase. It turns `BUILD_PLAN_PAINT.md` section B.2
(what the loved painting programs do) into work. Read section B there first for the reasons; this file is the how.

**Why now.** A painter tested Paint twice (0.1.20, 0.1.21, Linux, KDE, 1920 x 1080, Huion pen). Second report: side
panels pushed narrower cut their contents off (the colour wheel, the layer opacity slider); "one important thing in
art software is a workspace you can rearrange"; she points to Paint Tool SAI as the simple program done well. Bill
promised her: everything detachable, movable, several monitors, and a full-screen canvas mode.

**Order.** W1 -> W2 -> W3 are the workspace and go first, in that order. W4 (blending) is independent of them and
is the most valuable brush work. W5 to W7 are smaller. One phase per session is the right size; W2 may take two.
Stop at the end of a phase with everything passing rather than starting the next half-way.

---

## 0. Before any phase

### 0.1 Rules (from CLAUDE.md, the ones that bite here)

- After anything is built or fixed: one plain line in `docs/NEXT_UPDATE.md` (`- New:`, `- Fixed:`, `- Faster:`),
  written for painters, not programmers. A Status note at the end of this file per phase. `docs/PROGRESS.md` kept
  current. **Do not push; do not run git commands that write** (Bill pushes with `push.bat`).
- Nothing written to C:\ or the user profile: settings through `self.settings` (`studio/app/common.py: Settings`),
  files beside the app (`studio/paths.py`; Paint's own folder is `engine/paint/brushfile.brush_dir().parent`).
- Faults report themselves: inside an `except` for a fault of ours call `report_problem(what, exc)`.
- Bill does not use the command line and answers questions in chat. Do not ask him to open a file.
- **Tests: quick ones only.** Run `tests/test_paint_page.py` and `tests/test_paint_engine.py`, nothing else, unless
  a phase says so. New code gets a test with a known answer. Tests never write outside `outputs/` (the fixtures use
  `STUDIO_SETTINGS_DIR` and `STUDIO_PAINT_DIR` in a temporary folder: keep using the `page` fixture).
- Every method a person can choose says what it is best for and weak at. **In Paint this lives in tooltips** and in
  the Hints switch (`PaintPage.set_hints`, off by default): do not add always-visible explanatory text to panels.
- `.bat` files keep CRLF, `.sh` files LF. Edit files in place; never re-type a whole file.

### 0.2 Running the tests

- On Bill's PC: `.venv\Scripts\python -m pytest tests/test_paint_page.py tests/test_paint_engine.py -q`
  (the tests set `QT_QPA_PLATFORM=offscreen` themselves).
- In a Linux shell without Qt: `pip install --target /tmp/qt PySide6-Essentials pytest scipy Pillow`, the system
  libraries libegl1, libgl1, libglvnd0, libxkbcommon0, libfontconfig1, libdbus-1-3 (apt, or `apt-get download` and
  `dpkg -x` into a folder put on `LD_LIBRARY_PATH`), then
  `QT_QPA_PLATFORM=offscreen PYTHONPATH=/tmp/qt python3 -m pytest tests/test_paint_page.py -q -p no:cacheprovider
  --basetemp=/tmp/pt`. Use `--basetemp` outside the project: the project's own `outputs/pytest_tmp` cannot always
  be cleared. `test_exports_webp_and_profiles` needs `tifffile`; deselect it if that is missing.
- State today (2026-11-30): page tests 32 pass, engine tests 53 pass. Keep them passing; where this plan changes
  a behaviour a test pins, change the test in the same phase and say so in the Status note.

### 0.3 What exists (read these before changing them)

- `studio/app/paint/page.py`: `PaintPage(QWidget)`. `__init__` builds `self.bar` (`_toolbar`, a
  `widgets.ToolRow`), then a `QSplitter` `self.split` holding `self.left` (QTabWidget), `self.canvas`
  (`PaintCanvas`), `self.side` (QTabWidget). Ten panels are built by `_brush_tab`, `_colour_tab`, `_layers_tab`,
  `_fill_tab`, `_select_tab`, `_aids_tab`, `_reference_tab`, `_history_tab`, `_keys_tab` and `TabletCheck()`; all
  but History are wrapped in `_scroll()`. `set_layout("painter" | "one")` moves Colour and Brush between `left`
  and `side`; `show_tab(name)` brings a panel forward; `toggle_canvas_only` (Tab) hides `side`, `left`, `bar` and
  calls `window().hide_sidebar()`. Settings used: `paint_layout`, `paint_side_width`, `paint_left_width`,
  `paint_hints`, `paint_full_pack`, `paint_pressure_bar`, `paint_pen_curve`, `paint_pen_cal`, `paint_new`.
- `studio/app/paint/widgets.py`: `ToolRow` (a bar that never sets the window's minimum width: keep that property),
  `PenSlider` (press anywhere and it jumps there: use it for every slider in Paint), pickers, `CurveBox`.
- `studio/app/paint/canvas.py`: `PaintCanvas`. Pen samples are queued and painted once a frame (`_enqueue`,
  `_flush`); only changed rectangles are redrawn (`refresh(rect)`, `_screen_rect`). **Do not add anything that
  calls `self.update()` with no rectangle during a stroke**, and nothing that does panel work per pen event.
- `studio/app/paint/tabletcheck.py`: `TabletCheck`, `PressureMeter` (on the canvas), `PenSetup`.
- `studio/app/main.py`: `MainWindow` (`set_sidebar_folded`, `hide_sidebar`, F9, F11 `toggle_full_screen`),
  `_WheelGuard`, `FlexBar`. On Linux a maximized window whose minimum width grows past the screen is dropped out
  of maximized: **no change may let Paint's minimum width depend on text that changes**.
- `studio/engine/paint/brush.py`: `BrushSettings` (dataclass; new fields need defaults, and `brushfile.to_dict` /
  `from_dict` carry any scalar field without help), `Stroke` (`_dab`, `_stamp` wash / build-up, `_smudge` with
  `_stamp_paint`, `_thin_curve` for small plain round brushes), `make_stroke`. `bench.run(size, mode)` is the speed
  gate: a pen reports every 4.3 ms, so **p95 per event must stay under 4 ms at 8, 30 and 60 px on 2 cores**.
- `studio/engine/paint/pack.py`: `STARTER` (the 24 brushes shown first), `is_extra`, `pack()`. New built-in
  brushes are appended at the end of `pack()` so list places do not move (tests and saved state use places).
- `studio/engine/paint/keymap.py`: `ACTIONS` id -> (name, what it does, default keys); `PaintPage._actions` maps
  ids to functions. Digits 0, 1, 4, 5, 6 are taken (fit, 100 %, rotate).

---

## W1. Panels that never cut their contents (one session; ships relief at once)

**Goal.** Any panel can be made as narrow as 220 px and nothing in it is clipped: rows wrap, labels shorten with
an ellipsis, sliders and pickers shrink. This is independent of docks and is needed by them.

**Build.**
1. `widgets.FlowLayout(QLayout)`: lays children left to right and wraps to the next row (`hasHeightForWidth`,
   `heightForWidth`, `minimumSize` = the widest single child). Replace every `QHBoxLayout` of buttons in the
   panels (layer buttons, mask buttons, swatch buttons, tip row, select tools, transform buttons, adjustment row,
   reference buttons) with it.
2. Every `QFormLayout` in the panels: `setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)` and
   `setFieldGrowthPolicy(AllNonFixedFieldsGrow)`.
3. Every `QComboBox` in the panels: `setSizeAdjustPolicy(AdjustToMinimumContentsLengthWithIcon)`,
   `setMinimumContentsLength(6)`; its full text as the tooltip of the current item.
4. Long checkboxes and labels: a small `widgets.ElideLabel` / `ElideCheckBox` (text elided in `resizeEvent`, full
   text as tooltip), or word wrap for labels. No fixed pixel widths except the swatches.
5. Pickers (`ColourWheel`, `TrianglePicker`, `GamutPicker`), `CurveBox`, `MaskRing`: minimum 150 x 150, kept
   square by `hasHeightForWidth` / `heightForWidth`; remove `picker_stack.setFixedHeight(250)` and instead give
   the stack `heightForWidth` = width capped at 320, so the wheel grows and shrinks with the panel but never
   changes when labels beneath it change (the fault that made it shrink on a click must not come back: test it).
6. `_scroll()`: `setHorizontalScrollBarPolicy(ScrollBarAlwaysOff)`; the inner widget's `minimumSizeHint().width()`
   must come out at 220 or less for every panel.
7. `self.side.setMinimumWidth` / `self.left.setMinimumWidth`: from `max(panel.minimumSizeHint().width())`, not a
   number written by hand.

**Tests (tests/test_paint_page.py).** One test, for every panel widget at widths 220, 280 and 420 (resize, send
pending layout requests): no visible descendant's right edge is past the panel's width; the panel's
`minimumSizeHint().width() <= 220`; the colour wheel is square and its side is the same before and after
`page.set_colour(...)` and a stroke (recent colours filling in). Update the test that pins `side.minimumWidth() ==
270` and `picker_stack` height 250.

**Done when.** The tests pass and a screenshot at 220 px (offscreen `grab()`, looked at) shows no clipped control.

---

## W2. Docks: move, float, stack, second monitor (one or two sessions)

**Goal.** Each panel is a dock that can be dragged to the left, right or bottom, stacked with another as tabs,
floated (on any monitor), closed, and brought back from a Window menu; the arrangement is remembered.

**Design.**
- Inside `PaintPage`, an inner `QMainWindow` `self.win` used as a plain widget
  (`self.win.setWindowFlags(Qt.WindowType.Widget)`), central widget `self.canvas`, `setDockNestingEnabled(True)`,
  `setTabPosition(all areas, North)`. The page's layout becomes: `self.bar`, then `self.win`.
- One `QDockWidget` per panel, `objectName` `paint.dock.<id>` with ids `colour, brush, layers, fill, select,
  aids, reference, history, keys, tablet`; features Movable | Floatable | Closable; allowed areas Left | Right |
  Bottom. The dock's widget is what `_scroll(...)` returns today. Keep them in `self.docks: dict[id, QDockWidget]`.
- A custom title bar widget per dock (name, a "..." menu button, a close button; tall enough for a pen, 26 px).
  The menu: Dock left / right / bottom, Float, Stack with > (other docks), Close. **This menu is not optional:**
  on Wayland a floated dock often cannot be dragged back into the window, so every move must also be possible
  from the menu.
- Default arrangement "Painter": left = Colour over Brush (split vertically, not tabbed: both visible, as in her
  Krita); right = Layers on top, the rest tabbed below it with Fill in front; nothing at the bottom. "Compact":
  everything tabbed on the right.
- State: `self.win.saveState()` and `saveGeometry()` as base64 text in settings `paint_dock_state`, saved on
  `topLevelChanged`, `dockLocationChanged`, `visibilityChanged` (through one 500 ms single-shot timer, never per
  event) and in `on_quit`. Restored in `showEvent` the first time. A version number in `saveState(version)`; a
  state that does not restore falls back to "Painter" and says so in the status line (no error report: it is not
  a fault).
- Lock panels (a checkable item in the Window menu, setting `paint_dock_lock`): features become NoDockWidgetFeatures
  for every dock.
- Floating docks: `setWindowFlag(Qt.WindowType.Tool)` so they stay above the main window and do not get taskbar
  entries. On restore, a floating dock whose saved place is on no screen now (monitor unplugged) is moved onto the
  window's screen.
- `self.side` and `self.left` go away. Keep `show_tab(name)` working (`raise_()` and `show()` on the dock);
  `set_layout(kind)` applies the "Painter" or "Compact" arrangement; `toggle_canvas_only` is rewritten in W3 (for
  W2: hide every dock and the bar, remember which were visible, restore them).
- The Window menu: a `QToolButton` "Window" on the bar (after Size) with: each panel (checkable, its key from
  `keymap`), Lock panels, Painter layout, Compact layout, Reset layout.
- New `keymap.ACTIONS`: `panel_<id>` for each dock (defaults: F5 brush, F6 colour, F7 layers, others none),
  `lock_panels`, `reset_layout`.

**Do not.** Do not make the Studio's other pages docks. Do not let any dock set a minimum width above what W1
allows. Do not call `restoreState` before the docks exist or after the page is shown more than once.

**Tests.** Docks exist with the ten object names; default arrangement (areas, tabified pairs); `show_tab("Fill")`
raises it; closing a dock and choosing it in the Window menu shows it again; float then "Dock right" from the
title menu; `saveState` -> new `PaintPage` with the same settings -> same areas, same floating flags (the `page`
fixture's settings folder is shared within a test); Lock panels removes the features; a broken state text falls
back to Painter without raising; the page's `minimumSizeHint().width()` stays under 900 with all docks shown.
Update `test_two_sided_layout_and_one_sided`, `test_sidebar_folds_for_paint_and_tab_hides_it`,
`test_hints_...` for the new objects.

**Done when.** Tests pass; offscreen `grab()` pictures of Painter and Compact are looked at; the Status note says
plainly that dragging, Wayland and a second monitor were not tried by hand (they cannot be offscreen).

---

## W3. Workspaces, canvas-only that remembers, Focus (one session)

**Goal.** Named arrangements; Tab gives a canvas-only view that keeps what the painter chose to keep; one key
gives the whole screen to the painting.

**Build.**
1. Workspaces: settings `paint_workspaces` = `{name: {"state": b64, "geometry": b64, "bar": [...], "hints": bool}}`
   and `paint_workspace` (the current name). Window menu > Workspaces: the built-in "Painter" and "Compact" (made
   in code, cannot be deleted), the painter's own, "Save this arrangement as...", "Delete...", "Export..." and
   "Import..." (a small JSON file; exports are the painter's own file, saved where she chooses). Keys are **not**
   in a workspace (they are in `paint/keys.json` already and belong to the tablet, not the layout).
2. Canvas-only (Tab): two saved states, normal and canvas-only, each remembered (`paint_dock_state`,
   `paint_focus_state`). Entering saves the normal one, then restores the canvas-only one, whose default is every
   dock closed and the bar hidden; whatever she opens, floats or moves while in canvas-only is saved as the
   canvas-only state on leaving. So "canvas only with a small floating colour panel" is one drag, once. The
   Studio sidebar is hidden in canvas-only (`window().hide_sidebar`).
3. Focus (new action `focus`, default key Shift+Tab, a bar button with a tooltip): canvas-only plus
   `MainWindow.toggle_full_screen()` together; pressing it again leaves both, back to exactly how it was
   (maximized stays maximized). Esc also leaves Focus. A small note fades in for two seconds on entering:
   "Shift+Tab or Esc to come back" (painters get stuck in full-screen modes; Krita's bug list shows it).
4. The pop-up palette (`PaintPage.popup`) gets "Canvas only" and "Focus" items, and lists the painter's
   favourite brushes instead of all 136 (until W6 exists: the starter set).

**Tests.** Save a workspace, change the arrangement, switch back: same areas; export -> import under another name
-> same; built-ins cannot be deleted; enter canvas-only, float one dock, leave, enter again: that dock is
floating and the others closed, and the normal arrangement is untouched; Focus toggles `isFullScreen()` on a
`MainWindow` and returns `isMaximized()` to what it was; Esc leaves it.

---

## W4. Blending in the brushes (one or two sessions; engine first, then the panel)

**Goal.** The main brushes mix with the paint under them as you paint, the way SAI's brush and Rebelle's
"Paint & Blend" do, without switching to a smudge tool.

**Engine (`brush.py`).**
- New `BrushSettings` fields (defaults keep every existing brush bit-identical):
  `blending: float = 0.0` (0..1: how much of the colour under the brush enters the stroke),
  `dilution: float = 0.0` (0..1: thinned, more see-through),
  `persistence: float = 0.0` (0..1: how far picked-up colour trails),
  `keep_opacity: bool = True` (moving from paint onto bare paper does not thin the stroke out),
  `blend_pressure: bool = True` (a light touch blends more, a firm one lays more of the brush's own colour),
  `paint_mode: str = "paint"` (`paint`, `mix`, `blend`, `blend_only`; erasing stays `eraser`).
  `PAINT_MODES_NOTE` with best for / weak at for each, used by tooltips.
- A stroke with `blending > 0` or `paint_mode != "paint"`, in modes `wash` and `buildup`, takes a new path
  `_blend_dab(m, x0, y0, opacity, flow, pressure)`:
  1. `pick`: the mask-weighted mean colour under the dab, read from `self.sample` (this layer, or every layer
     when `smudge_all`). Read it at most once every `max(1, 0.25 * size)` px of travel, not per dab (reading is
     the cost). Where the weighted alpha is ~0 there is nothing to pick: `pick = None`.
  2. `carried = pick` on the first read; afterwards `carried = lerp(pick, carried, persistence)`.
  3. `B = blending * (1 - pressure)` when `blend_pressure` else `blending`; by mode: `paint` uses the sliders as
     set; `mix` forces `B >= 0.5 * (1 - pressure)`; `blend` forces `B = 1 - pressure`; `blend_only` forces
     `B = 1` and lays none of the brush's own colour.
  4. The colour laid: `colour.mix(brush_colour, carried_colour, B, self.b.space)` (so the Pigment space mixes
     like paint: this is where Paint is better than the programs it copies), alpha = `opacity * flow *
     (1 - dilution)`, and with `keep_opacity` off the alpha is also scaled by the carried alpha.
  5. Stamp through `_stamp_paint` (lerp towards the laid colour through the mask). Undo, clip, alpha lock and
     locked layers work as they do for smudge because that path already handles them.
- `_thin_ok()` returns False when blending is in use.
- `bench.run` gains `blending=` and the gate must pass (0.3): if it does not at 30 px, read the pick from a
  2x-reduced patch.

**Tests (known answers, `tests/test_paint_engine.py`).** blending 0, mode paint: bit-identical to a stroke
painted before the change (keep one reference array in the test, made by the dab path). Blue over a yellow
field: with blending 0.8 in Pigment space the stroke's hue lies between blue and yellow and is green-ish
(g > r and g > b at the middle), with blending 0 it is the brush's blue. Persistence: paint from a red field
onto white with persistence 0.9 and 0.1; the distance at which red in the stroke falls under 5 % is larger for
0.9. `blend_only` over a half red, half blue field: no pixel gains a colour outside the red-blue line, the
boundary is softer (gradient width grows), total alpha does not grow. `blend_pressure`: at pressure 0.2 more
canvas colour than at 0.9. Dilution 0.5 halves the laid alpha on bare paper. Undo bit-exact. The speed gate.

**Panel.** In the Brush dock (and W5's tool options): three `PenSlider`s Blending, Dilution, Persistence under
Opacity and Flow, shown for brushes where they apply; a row of four mode buttons (Paint, Paint and mix, Paint
and blend, Blend). New actions `mode_paint`, `mode_mix`, `mode_blend`, `mode_blend_only` with default keys
Alt+1 to Alt+4 (digits alone are taken). The brush editor's page for them, with the live preview stroke drawn
over colour bands when blending is on (as it already does for smudge brushes).

**Brushes.** Append to `pack()` and add to `STARTER` (replacing "Oil bristle (loaded)" and "Smudge (smear)" if the
set would pass 24): "Blending round" (SAI's brush: size and opacity by pressure, blending 0.5, persistence 0.3),
"Wet oil" (blending 0.6, persistence 0.6, Pigment space, mode mix), "Soft blender" (mode blend_only, hardness
0.2). Not tuned by a painter: say so in the Status note.

---

## W5. Tool options the painter chooses; smoothing and a key per brush (one session)

1. A "Tool options" dock (id `options`, default: top of the left column in Painter): Size, Opacity, Flow as
   `PenSlider`s, the mode buttons, and "More..." which lists every other brush setting with a tick box; ticked
   ones show in the dock (`paint_options_shown`, per paint mode family: plain, blending, watercolour, bristle,
   smudge). The Brush dock keeps the brush list and loses its long column of sliders (they are here now).
2. Size slider: non-linear (half the bar is 1 to 100 px). Do it inside `PenSlider` with an optional mapping
   (`set_map(to_value, from_value)`), so `value()` still returns pixels and nothing else changes.
3. `BrushSettings.smoothing: str = ""` and `smooth_strength: float = -1` ("" / -1 = use the painter's general
   setting). `select_brush` applies them; the smoothing box gets "Keep with this brush".
4. A key per brush: in the brush list's right-click menu "Give this brush a key..."; kept in `paint/keys.json`
   under `brush:<name>`; `keymap.assign` already takes a key away from whatever had it and says so.

**Tests.** Ticking a setting in More shows its slider and it survives a new `PaintPage`; the Size slider's middle
is about 100 px and `value()` round-trips; a brush with its own smoothing sets `canvas.smoothing` on selection
and the general one comes back with the next brush; a brush key selects that brush and is taken from an action
that had it.

---

## W6. A bar she can change, favourites and recent (one session)

1. The bar: `ToolRow` items come from a list in settings (`paint_bar`), default as now. "Change the bar..." in
   the Window menu: a two-list dialog (available, on the bar) with every `keymap` action, every panel, favourite
   brushes and the last swatch colours; separators; Reset. No drag and drop needed.
2. Favourites: a star on each brush row; favourites are **independent copies** (saved through `brushfile.save`
   under "Favourites"), so changing a favourite does not change the brush it came from. A Favourites row at the
   top of the brush list and in the pop-up palette.
3. Recent: the last 12 brushes used in this painting, a row under Favourites (not saved in the painting).
4. Brush list display: stroke picture with name (now), picture only (a grid), name only; a three-way button.

**Tests.** A changed bar survives a new page and can be reset; the bar's `minimumSizeHint().width()` is still
200; a favourite copy edited leaves the original unchanged; recent order; the grid mode hides names.

---

## W7. Pen setup at first start, mixing palette, right-click pick (one session)

1. First start of Paint (no `paint_pen_cal` and no `paint_pen_setup_seen`): a small non-blocking card on the
   canvas, "Set up your pen (20 seconds)" with Start and Not now; either sets `paint_pen_setup_seen`.
2. `PenSetup`: after Measure my hand, two buttons "Stronger" and "Lighter" (each moves Sensitivity by 15) beside
   the slider. Pressure smoothing as its own slider (0..1, default 0.2): an exponential filter on the pressure
   value in `PaintCanvas._sample`, apart from line smoothing; setting `paint_pressure_smooth`.
3. A Mixing palette dock (id `mixer`): a small `PaintCanvas`-like scratch area (its own tiny `Document`, 512 x
   384, not undone with the painting, kept as `paint/mixer.ora`) painted with the current brush in Pigment space;
   Alt + click (or the Pick button) takes a colour from it; Clear. Best for: finding a colour by mixing, as on a
   real palette. Weak at: it is not part of the painting.
4. Setting "Right click: pop-up palette / pick colour" (`paint_right_click`); the barrel button follows it.

**Tests.** The card shows once; Stronger raises the curve at the middle; pressure smoothing: a step in pressure
reaches 90 % later with 0.8 than with 0.0 and not at all changed with 0.0; mixing blue and yellow on the mixer
and picking gives green in Pigment space; right click picks when set.

---

## What this plan does not cover

- Tuning any brush with a painter's pen (needs her).
- Imports that carry texture and settings (`imports.py`): wait for her real .abr / .kpp / .bundle files; no
  reader for a format has ever been checked against a real file.
- A GPU canvas, animation, vector and text (`BUILD_PLAN_PAINT.md` P7 to P9).
- Flatpak packaging (its own plan when Bill asks for it).

## Status

- 2026-11-30: plan written. Nothing built. Next: W1.
- 2026-11-30, **W1 built.**
  - `widgets.py`: `FlowLayout` (wraps; minimum = widest child; `addWidget(w, stretch)` like a QHBoxLayout, sliders and
    text boxes share what is left on their line; `addStretch` / `addSpacing` do nothing), `ElideButton` and
    `ElideCheckBox` (text shortened with "…" in `resizeEvent`, `text()` always the full text, full text as tooltip
    only when cut and only if it has no tooltip of its own; horizontal policy Preferred so Qt lets them shrink),
    `fit_narrow(panel)` (forms WrapLongRows + AllNonFixedFieldsGrow, combos AdjustToMinimumContentsLengthWithIcon /
    6 with each item's text as its tooltip, plain labels word-wrapped unless marked `keep_line`), `_Square` mixin
    (150 to `CAP` px, height for width) on `ColourWheel`, `TrianglePicker`, `GamutPicker`, `CurveBox` (cap 260) and
    `MaskRing` (cap 180), and `PanelColumn` (see below).
  - `page.py`: every button row in the panels is a `FlowLayout` (27 rows; the Select tools' 3-column grid too); every
    panel button and tick box is an Elide one; `picker_stack.setFixedHeight(250)` is gone (the stack follows the
    pickers' height for width: min(width, 320)); `_scroll` has no sideways scroll bar and always keeps the vertical
    one's room (so a panel growing taller never makes its contents narrower); `panel_min_width()` sets
    `side` / `left` minimum widths from the panels (188 px here); `RefView` no longer holds a panel wide with its
    picture; brush names elide beside their stroke pictures (full name first in each brush's tooltip). Tablet check:
    its button row wraps, the drawing box's hint wraps.
  - The wheel-squeeze fault, found by the new test: Qt's scroll area sizes a panel from its plain minimum, which
    knows nothing of height-for-width, and re-reads it only when the scroll area itself is resized; when recent
    colours filled in, the wheel was squeezed from 182 to 167 px. `PanelColumn` (each scrolled panel's column)
    reports its height-for-width as its minimum and, when laid out shorter than its contents need, resizes the
    panel there and then (before anything is drawn, guarded against re-entry). Nothing of this runs per pen event.
  - Measured minimum widths before / after (inner panel, px): Colour 338 / 168, Brush 303 / 168, Layers 449 / 122,
    Fill 423 / 122, Select 446 / 122, Aids 280 / 116, Reference 270 / 98, History 239 / 92, Keys 285 / 104,
    Tablet check 264 / 102. Screenshot of all ten at 220 px (`outputs/w1_panels_220.png`) looked at: nothing clipped.
  - Tests: new `test_panels_never_cut_their_contents` (every panel at 220, 280, 420 px: no visible control past the
    panel's edge, each panel's minimum <= 220, the wheel's drawn side unchanged by five colours and a stroke) and
    `test_wrapping_row_and_shortened_texts` (known answers for FlowLayout and the Elide classes).
    `test_hints_are_off_...` changed: it pinned `side.minimumWidth() == 270` and the picker stack at 250 px; it now
    checks the minimum comes from `panel_min_width()` (<= 240). Page tests 34 pass, engine tests 53 pass
    (`test_exports_webp_and_profiles` deselected: no tifffile in that shell).
  - **Found on the way, fixed: PySide6 6.12.0 on Python 3.10 / 3.11 crashes the Studio** ("Fatal Python error:
    none_dealloc: deallocating None"). Upstream PYSIDE-3474: the 6.12.0 wheels were built against Python 3.12
    headers, so every Qt call that returns nothing (setText, update, resize, ...) loses one reference to None until
    it runs out; harmless from 3.12, where None is immortal. Measured here: one reference lost per call. Bill's
    `.venv` is Python 3.10.8 + PySide6 6.12.0. `requirements.txt` and `pyproject.toml` now say
    `PySide6-Essentials>=6.6,!=6.12.0; python_version < "3.12"` (unchanged from 3.12 on); `ensure_env.bat` / `.sh`
    reinstall when requirements.txt changes, so every install takes 6.11.x at its next start. The tests here ran
    on 6.11.3 (the shell's 6.12.0 crashed them). Lift the exclusion when a fixed 6.12.x is out.
  - Not tried by hand: a real pen, Windows, KDE / Wayland, a real 1920 x 1080 screen. Next: W2 (docks).
