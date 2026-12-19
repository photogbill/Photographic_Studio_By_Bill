# Photographic Studio By Bill: notes for Claude

Read these before changing anything in this folder:

- `BUILD_PLAN.md` section 0: the rules and Bill's decisions. It is the source of truth for the whole Studio.
- `BUILD_PLAN_TABS.md`: the build plan for the Dual Pixel Lab, Focus Stack and Super-Res Stack tabs (built, session 12).
- `BUILD_PLAN_PANO_IR.md`: the build plan for the Infrared / Full Spectrum and Panorama tabs (built, session 13, with
  flare ghosts in Develop > Lens and Fill in Retouch).
- `BUILD_PLAN_PLATE_GLOW_BURST_MACRO.md`: the next build (Bill, 2026-11-17): variable IR filter, then **card to
  finished stacks** (block F: mostly built in session 13b as Card to Stacks; F.8 says what is left), Best of burst,
  Macro planner, Plate Reader, Glow guard. Bill's real card for testing: `test_raws\DCIM\100CANON`.
- `BUILD_PLAN_NOISE.md`: Clean rebuilt on the camera's own calibration (Bill, 2026-11-18). **Sections 0.5 and 0.6
  say what is built** (0.5: deep calibration and the noise bank, truth with real noise and `tools/noise_bench.py`,
  the detail guard, the learned denoiser's runtime and training kit in `studio/lab/`; 0.6: the calibration used
  inside Clean, Auto strength, the Dual Pixel referee, "What Clean removed", fusion, the BM3D-class method, a
  general network) and what is not, with the reason (published networks as baselines, joint demosaic, more).
  The user guide is `docs/CLEAN.md`: keep it true when Clean changes. Bill's R5 pile (449 raws) is in
  `calibration_local\`. Optional packages for training go in `lab_packages\` (never committed); nothing in the
  Studio may need them to start.
- `BUILD_PLAN_PORTRAIT.md`: **the next build** (Bill, 2026-11-18, 20:00), to start once the noise work above is
  committed: Portrait, second pass. One skin model (melanin, haemoglobin, shading, shine) for Redness, Pigment,
  Freckles, Shine and white balance from skin; a light map for dodge and burn and automatic contouring; pitted
  skin; mixed-light white balance; and the faults found in the audit (hair guard, faces across a shoot,
  per-person settings). **Bill's priorities: the Shape track (face sliders, wide-angle faces, bodies found or
  shown) and Glasses come first.** Sections 0.4 to 0.6 say what is decided, what Bill's portraits are for and
  the patent facts; section M is the order. **Section P (2026-12-11): cut-out that decides** (trimap from the body
  envelope, segmenters that must agree, SAM from the pose, a closed-form edge, a coverage check); its place in M is Bill's.
- `BUILD_PLAN_DEPTH_STACK.md`: depth measured two ways in a hand-held focus stack of Dual Pixel RAWs, fused, with an
  agreement map, and surfaces for games (built, session 16: `engine/stack/depthfuse.py`, `engine/stack/surface.py`,
  `stack focus --make surface`, the Depth view in Focus Stack). Its "Status" section says what is not checked yet
  (a real Dual Pixel stack, which way is near on the R5).
- `BUILD_PLAN_DP3D.md`: Dual Pixel 3D (Bill, 2026-11-21 afternoon); **M0 to M6 built in sessions 17-18** (its
  "Status" sections say what is built, what differs and what is next: M7, then models from Bill's real sets). The
  camera solver, models and the Blender dataset live in `studio/engine/scan/`; Bill hand-holds 95 % of the time, and
  macro focus breathing changes each stack's focal length (both are what the solver assumes). Speed and a cache for Dual
  Pixel stacks, near/far read from Bill's scenes, macro gains (merge from measured depth, no ghosts, gap map), more game
  maps (AO, de-lit colour, scale), foliage cards, **our own camera position solver** for hand-held unordered Dual Pixel
  stacks, meshes, glTF for Blender and Godot 4, and a new 3D Scan sidebar section. Section 0.3 lists Bill's test
  folder (`D:\dual pixel raw test`, 594 raws) stack by stack; section J is the order.
- `BUILD_PLAN_OTHER_BRANDS.md`: what other brands put in their raw files (Bill, 2026-11-21): **the research pass (R)
  comes first** (sources and questions per brand, producing `docs/RAW_FEATURES.md`), then the build (maker-note
  readers, focus distance, focus brackets, pixel shift, PDAF pixels, embedded lens corrections, level and AF point).
  Every brand claim in it is unverified until R checks it.
- `BUILD_PLAN_MOSAIC.md`: Flat Mosaic (Bill, 2026-11-23): hand-held frames over a flat or gently curved surface
  (pavement, walls, floors) stitched exactly through plane poses, with differences in camera height part of the model,
  Dual Pixel height orthorectified into a height mosaic, scale from focus distance (amber) or a ruler (cyan), and game
  surfaces out through `surface.py` with a measured `repeat_m`. **M0-M6 built (2026-11-23)**: `engine/stack/mosaic.py`,
  `mosaicbuild.py`, `mosaicio.py`, the Panorama page's Kind switch, `stack mosaic`; its Status section says what is
  next (M7: Bill's real pavement set).
- `BUILD_PLAN_PAINT.md`: Paint, a digital painting section (Bill, 2026-11-23): match and beat Krita and Moko, for a
  friend painting on Linux with a Huion HS64. Section 0 has the research, licences (Krita GPL-3 portable,
  libmypaint ISC, spectral.js MIT, Mixbox not usable), the architecture, Bill's answers and the research verdicts
  (0.9). **P0, P1 (all but history on disk) and the start of P2 built (2026-11-23/24)**: groups, pickers, swatches,
  keys, exports, smudge, pigment mixing, the MyPaint engine; `studio/engine/paint/`, `studio/app/paint/`; its Status
  says what is next. Bill: quick tests only until the whole app is finished. **Section A (2026-11-29, after the
  first painter's test) is the next Paint build**: fit the screen, keep up with the pen, a short starter set of
  brushes, a painter's layout; nothing new before it.
- `BUILD_PLAN_PAINT_WORKSPACE.md`: **the next Paint build** (Bill, 2026-11-30, after the painter's second test and the
  research in `BUILD_PLAN_PAINT.md` section B): W1 panels that never cut their contents, W2 docks (move, float,
  second monitor), W3 workspaces and canvas-only / Focus, W4 blending in the brushes, W5 to W7 smaller refinements.
  Its section 0 has the rules, how to run the tests and a map of the Paint code; its Status says what is built.
- `BUILD_PLAN_SKIN_MODEL.md`: the skin model brought forward (Bill, 2026-12-12): Portrait blocks C.1 to C.4, C.6,
  C.7 and D.1's solver, plus a `skin` command that Polysmith (the 3-D tool) will call. The sliders that use the
  model stay in the Portrait plan's order. Not built yet; its Status section will say what is.
- `BUILD_PLAN_FIGURE.md`: Figure (Bill, 2026-12-17): touching up rigged 3-D figures (GLB from the 3-D tool) by
  hand in a 3-D view, from `studio-cli figure` and through MCP, all on one engine (`studio/engine/figure/`). **Points
  only move**: nothing is added or removed, so rig, face shapes and pictures stay valid. Section 0 has the decisions
  and the readings taken; its Status says what is built.
- `BUILD_PLAN_CHECK.md`: Check (the owner, 2026-12-18): commands that judge pictures and figures so the 3-D tool can
  check its own work before the expensive steps: `check picture | pose | render`, the skin model with `skin measure |
  match | split`, `flatten`, `figure diet` and seams in `figure check`, `audit person`. Verdicts pass / redo / look,
  every number measured or estimated, two measures must agree before a redo. Section 0 has the readings; its Status
  says what is built and what each check said on the real failures.
- `BUILD_PLAN_MEND.md`: Mend (the owner, 2026-12-19): tools that fix what Check finds, strong enough to change a
  body's build and a limb's position: seam-aware even skin pictures, auto heal, decast, close seams, hems, relax,
  turn a limb (the rest pose, joints with it), symmetry, mass, fit to a picture's outline, and every finding of
  `check` naming its mend (`figure mend --from check.json`), and three checks the 3-D tool's next builds use (M13 to
  M15: a still's surface against its picture, a portrait fit to bake, a figure checked in a pose). Section 2 is the
  order (revised 2026-12-19: `decast` and `hem` last); its Status says what is built.
- `docs/PROGRESS.md`: where things stand. Keep it current.
- `docs/CLI.md`: the Studio from the command line for other programs (the RPG Forge, Claude): `studio/cli_tools.py`,
  `studio-cli.bat`. A new tool gets its command there, with a test in `tests/test_cli_tools.py`. The MCP server
  (`studio/mcp_server.py`) builds its tools from those commands by itself: do not add tools there by hand.

Standing rules that are easy to forget:

1. **Write down what changed, as you build it.** After ANY part is built or fixed, add one plain line for
   photographers to `docs/NEXT_UPDATE.md` (`- New: ...`, `- Fixed: ...`, `- Faster: ...`). `push.bat` sends those
   lines as the comment, `Release.bat` files them in `CHANGELOG.md` under the new version, and GitHub shows them on
   the release page that "What's new" in the Studio opens. Bill does not write comments; this is how they get written.
2. **Do not push.** Bill pushes with `push.bat`, which also makes the update every tester receives.
3. **Bill does not use the command line.** Everything he runs is a `.bat` he can double-click. Ask him questions in
   chat, in plain words, with a recommendation; never make him open a file to answer.
4. **Nothing is written to C:\ or the Windows user profile by default.** Data lives beside the app (`studio/paths.py`).
5. **Exports are named `NAME_Studio.ext`** (`studio/engine/io/export.py: export_name`), and nothing the Studio did
   not write is ever replaced (`free_target`). Never write a file under the name of a photo.
6. **Errors report themselves.** Inside any `except` that catches a fault of the Studio, call
   `studio.app.common.report_problem(what, exc)` (engine and CLI code: `studio.log.save_error_report`). It writes
   `error_reports/error_YYYY-MM-DD_HH-MM-SS.txt`. Problems that are not faults (an unreadable raw, a read-only
   drive, no internet) are said where they happen and write no report.
7. **Every method the person can choose says what it is best for and weak at** (plan 23.1), and results are
   colour-coded by how they were produced (cyan measured, amber estimated, violet shared).
8. **Run the tests before saying something works** (`Run Tests.bat`, or `python -m pytest`). New code gets a test on
   synthetic data with known truth. Tests never write outside `outputs/`.
9. **Line endings:** `.bat` files keep CRLF, `.sh` files keep LF (`.gitattributes`). A `.bat` with LF endings breaks.
10. **Commits:** no Claude-Session link; a Co-Authored-By line is fine.
11. **Anything a person installs is a button, never a .bat** (Bill, 2026-12-11: "Users won't use the bat files"). A
    model or add-on the Studio does not ship goes into `studio/engine/features.py` (its source, size, best for / weak
    at) and so appears in **Optional features** (sidebar) with an Install button and in `studio-cli features`.
    Messages about something missing say "Optional features", not a .bat. `.bat` files are for developers only.
12. **Tests have no time limit** (Bill, 2026-12-11: "Sometimes testing will take hours"). Claude's Linux check shell
    stops each command at 3 minutes; that is the shell's limit, not the Studio's. Anything longer (SAM Large, a
    full-size bench, the whole suite, a long stack) goes through the Studio's own job queue on Bill's PC: the MCP tool
    `studio_queue_add` (or `studio-cli queue add ...`), which runs each job in a fresh Studio process until it is done,
    however long; follow it with `studio_queue_status`. Never skip or shrink a test because the shell would time out.
