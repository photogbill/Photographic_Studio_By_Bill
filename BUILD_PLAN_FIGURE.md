# Figure: touching up rigged 3-D figures (build plan)

The owner, 2026-12-17 (overnight build, nobody at the keyboard). A new sidebar section, **Figure**, that edits rigged 3-D
figures (GLB) by hand in a 3-D view, from the command line (`studio-cli figure ...`) and through the Studio's MCP
connector (`studio_figure`), all three calling the same engine functions in `studio/engine/figure/`.

## 0. Rules and decisions (read first)

### 0.1 Why
Figures for a game come out of a separate 3-D production tool as rigged GLB files (skeleton, skin weights, face
shapes as morph targets, materials and pictures). They come out close, and then need a touch: a neck a little too
long, a shoulder too wide, a visible line in the skin where two parts meet. The owner makes those touches himself,
with an artist's hand; Claude makes the same touches by command.

### 0.2 The one rule that keeps this small
**Points only move.** No point, face, bone, weight, shape (morph target) or UV is ever added or removed, so the rig,
the face shapes and the pictures stay valid and the figure goes straight back to the tool that made it. Re-meshing,
rigging and posing are out of scope (Blender's work).

### 0.3 Decisions already made (by the owner, in the request)
| Topic | Decision |
|---|---|
| Where | Its own sidebar section in the Studio. It does not drive Blender. |
| One engine | Every tool is one plain engine function (figure in, numbers in, figure out). The brush, the command line and the connector all call it. Nothing exists in the window only. |
| Originals | The original file is never changed. Edits are a list in a file beside the figure, one line per stroke or command (tool, place, numbers, who made it). The edited figure is exported as `NAME_Studio.glb`. The list can be undone step by step, read by Claude, and replayed onto another figure with the same layout. |
| Places | Named regions (head, jaw, neck, shoulders left and right, chest, waist, hips, upper and lower arms and legs, hands, feet) found from the figure's own bone weights, so any rigged figure works; a file of marks left beside the figure by its maker is read too. A command can say `neck` where a hand would point. |
| Never blind | Any command can return stills of the result from fixed views (front, side, three-quarter, close on the region) and a before/after pair. |
| Order of work | 1 engine, 2 shape tools, 3 stills and the command, 4 the view, 5 skin touch-up, 6 best-for / weak-at notes; so whatever the night reaches is usable. |
| House rules | CLAUDE.md standing rules: a line in `docs/NEXT_UPDATE.md` per thing built; no push; nothing to C:\ or the profile; faults report themselves; tests on made-up data with known truth; quick tests only (the owner runs the full suite); .bat files keep CRLF; the repository holds only software: no figure, picture or path of this computer, and no game or person named in code, comments or docs. |

### 0.4 Readings taken (no one to ask; each is reversible)
1. **The edit list** is `FIGURE.glb.figure.jsonl` beside the figure (the photo sidecar's pattern, `.psb.json`): JSON
   Lines, one step per line: `{"n", "tool", "place", "numbers", "who", "when", "state"}`. `who` is `hand` (the view),
   `command` (the command line) or `claude` (the MCP connector). Undo marks the last step `undone` (redo marks it
   done again); a new step after an undo drops the undone ones, as in every editor. The file is replaced whole
   (written beside, then moved in), never appended half-way.
2. **Replay**: the edited figure is always the original plus the list, worked out again from the start. The list
   carries the figure's *layout* (the point count of every part); replaying onto another figure checks the layout
   and refuses one that differs (brush places are positions, region tools are names, so a figure with the same
   layout but a different shape still takes them sensibly).
3. **Every shape tool is a field in space** applied to every point of every part (body, head, eyes, teeth,
   costume): points doubled along a picture seam, the body's parts that each carry their own copy of the same
   points, and the separate head and body meshes all move together without being welded, and clothes follow the
   body. Weakness: a brush near two limbs that touch moves both (the view's brush shows its reach).
4. **Region tools follow the rig**: lengthening a region is what scaling its bone would do (the bone's own part
   stretches by its weight, everything hung below it in the skeleton moves along with it), so the **joints of the
   moved bones move too** (node translation, inverse bind matrix, and every animation's translation keys for those
   bones, by the same local offset), or the head would pivot inside the old neck. Nothing is added or removed, so
   this is inside the one rule. Narrow / widen never moves a joint.
5. **Face shapes** (morph targets): each shape's delta is carried through the same field (new delta =
   field(point + delta) - field(point)), so a narrowed jaw still smiles with a narrowed jaw. The smooth tool is not
   a field; it leaves the deltas as they are.
6. **Normals** are made again only where points moved: the smooth normal of the welded surface is measured before
   and after, and each stored normal (and tangent, and each shape's normal delta) is turned by that change, so hard
   edges and custom normals made by the figure's maker survive, and untouched points keep their exact bytes.
7. **The file is patched, not rebuilt**: positions, normals, tangents, shape deltas, joint matrices and animation
   keys are written back into their own bytes; the JSON changes only in the accessors' min/max, the moved nodes'
   translations, and one `extras.studio_figure` entry at the root saying what touched it. The `asset.generator`
   stays the maker's. Only an edited picture changes the buffer's layout (the buffer is then repacked view by view,
   every other byte copied as it was).
8. **Regions** come from the skin weights: each point belongs to each region by the summed weight of that region's
   bones, so the edge between two regions is as soft as the rig's own weights. Bone names are matched by common
   naming (Mixamo, Rigify, Unreal, Daz-like, plain), left and right from the name or else from the side of the body.
   The jaw is the lower third of the head in front of the head joint (estimated, amber) unless a jaw bone exists. The
   chest and the waist split the spine chain between the hips and the neck (upper half chest, lower half waist).
   Marks: the 3-D tool's `marks\NAME.lift.json` files (`{"mark", "faces", "model_sha256"}`) in the figure's folder
   or the folder above it are read when their `model_sha256` matches the figure; their triangles become a region of
   that name (violet: from the maker). Colours: cyan measured from the rig, amber estimated, violet from the maker.
9. **Up and front**: glTF's +Y up; the front is the side the head's points lean to from the head joint (checked
   per figure, said in `info`).
10. **Measurements** (in metres and as shares, colour-coded): figure height, head height (chin to crown), head width,
    neck length (chin to the pit of the neck, measured on the front centre line) and its share of the head height,
    neck width, jaw width, shoulder width (outside of the shoulders at the arm joints), heights in heads. Each comes
    with the figure-drawing guide the owner gave for the 3-D tool (neck 1/3 to 1/2 of a head, neck a little narrower
    than the jaw, head about 2/3 as wide as tall, adults 7 to 7.5 heads) and a plain verdict.
11. **Stills** are drawn in software (the Studio's own rasteriser) with the figure's colour pictures and simple
    light, so the command line, the connector and the job queue need no window and no graphics card.
12. **The view** draws with OpenGL through Qt (QOpenGLWidget, part of PySide6: no new package) when the PC offers
    it, and falls back to the software still-drawer when it does not. The brush works on the engine directly.
13. **Long work** (export of a big figure with picture edits, replay of a long list) goes through the job queue from
    MCP (`studio_queue_add` with `studio_figure`); the command itself is the same.
14. **Skin touch-up** writes into a copy of the base-colour picture of the material under the brush, worked out on
    the surface (every texel's place on the figure), so heal, clone and soften cross picture seams. The other
    pictures (normal, roughness, the 3-D tool's own skin layers) are not changed: a figure whose colour is rebuilt
    from those layers by its maker would lose the touch-up (said in `info`).
15. **The repository holds no figure**: tests build a made-up rigged figure (a jointed body of capsules with a
    separate head, a seam, a face shape and two animations) with known truth.

## 1. The work, in order

1. **Engine** (`studio/engine/figure/`): `glb.py` read and write GLB keeping everything it does not touch;
   `editlist.py` the edit list; `regions.py` regions by name and the rig; `measure.py` the measurements.
2. **Shape tools** (`tools.py`): grab (push and pull), smooth, inflate / deflate, lengthen / shorten and narrow /
   widen a named region along its bone; each with radius, strength, soft edge and left-right symmetry. Seams and
   separate meshes move together; face shapes still work; normals are made again.
3. **Stills** (`stills.py`) and the **command** `figure` in `studio/cli_tools.py`: info, regions, measure, edit,
   replay, undo (and redo), stills, export. A line in `docs/CLI.md` and a test in `tests/test_cli_tools.py` each.
4. **The view**: `studio/app/figure.py`, a sidebar section with orbit, pan and zoom, the brush with size and
   strength, a symmetry switch, the edit list as undoable steps, before/after. Measured on a real delivered figure.
5. **Skin touch-up** (`skin.py`): heal, clone, soften painted on the surface into a copy of the colour picture,
   across picture seams; and **blend the line** between two parts over a chosen width. Same functions, command and
   list.
6. Every method a person can choose says what it is best for and weak at (rule 7): `tools.METHODS`.

## 2. Added the same night (the owner, 2026-12-17, 21:49 to 21:57)

Asked during the build: "eye alignment as well. Eye color change. and a spot remover type tool for 3d models for
when nipples poke through"; "anything body related should have adjustable sliders (or for you text commands) that
enable percentage based changes ... consider what would work best for you and add that"; "All models should start
with centered and aligned eyes, not looking off to the right or something. So the eye tool should be able to
center them."

Readings taken:
16. **Eyes are found by their parts' names** (a mesh named with "eye", not lashes, brows, lids, shadow or tear),
    each side's points fitted to a sphere. Which way an eye looks is read, best first, from: the painted pupil in
    the iris picture (the dark blob, found in the picture and placed on the figure through the texture
    coordinates), the clear cornea's own sphere, a bulge to the front. **The painted iris decides**, because it is
    what a viewer sees; a cornea the maker placed away from its iris is reported and turned with it.
17. **"Centred" means**: each eye sits behind the middle of its own visible opening in the face (seen straight from
    the front, the eyeball pixels the lids leave showing), both look straight ahead along the figure's front, and
    both sit at one height (the mean). Each part of an eye (eyeball, iris, cornea) is turned to that direction on
    its own, so parts the maker placed apart come together. Eye bones move with the eyes, so a rig that turns eyes
    by bone still turns them about their new centres. The step is a field tool, so face shapes follow.
18. **Eye colour** is changed in the iris picture only: the iris disc on each eye (by angle from the look
    direction, its size from the cornea), moved in OKLab toward the colour chosen, keeping the iris's light and dark
    pattern and the pupil. Presets match the photo side's Eyes tool. When both eyes share one picture, one colour is
    said and used.
19. **Skin through clothes** ("cover"): skin and cloth are told apart by the parts' names (costume, cloth, dress,
    shirt, ... against body, skin); which way the garment faces is voted once for all of it; a skin point counts
    when it is under the garment's surface (or within the margin, 2 mm), within 1 cm of it, and facing the same way.
    Points within 1.5 cm make one spot. The fix lifts only the garment, a smooth bump as wide as the spot, just
    clear of the skin; a second look round the same spots only. `which: skin` presses the skin in instead.
    Nothing is cut: a garment with holes keeps them.
20. **Body proportions by target** ("proportion"): for a command and for Claude, a number to reach is plainer than a
    slider: "the neck 0.40 of a head", "7.5 heads tall", "shoulders 1.75 heads wide", "the head 0.65 as wide as tall",
    "the neck 5 % narrower against the jaw". Each measure is changed in one way (neck: its length; height: the legs,
    or the chest and waist; shoulders: their length; head ratio: the head's width left-right; neck to jaw: the neck's
    width), found by secant steps on a copy (at most six), applied once and measured again. The step stores the
    target, so a replay onto another figure makes its own change. The percent changes the owner first asked for
    already exist as length and width on any region (the panel's Amount slider; `--amount` on the command).

## Status

(kept true as the build goes; newest first)

### 2026-12-17 night, later: eyes, skin through clothes, proportions (section 2)

**Built**: `eyes.py` (find, report, align / turn / move, eye_colour), `cloth.py` (pokes, cover), `proportion.py`
(five measures by target); `editlist.py` runs them as steps; the command's new action `check` and tools `eyes`,
`eye_colour`, `cover`, `proportion` (with `--eye`, `--mode`, `--converge`, `--preset`, `--measure`, `--to`,
`--by`, `--how`, `--margin`, `--number NAME=VALUE`); the panel's groups Proportions, Eyes and Skin through clothes;
opening a figure says when its eyes are not centred. Each says what it is best for and weak at.

**Tests** (quick, on the made-up figure, now with eyes, an iris picture, a clear cornea and a garment over a
planted 9 mm bump): `tests/test_figure.py` +5 (19), `tests/test_figure_page.py` +1 (6), `tests/test_cli_tools.py`
+2 (10). Truth found: the planted 8 degree inward turn and 2 mm height difference read exactly; after Align both
eyes within 0.5 degree and level; one spot found, at the bump, none after cover, the body unmoved; 7.5 heads
reached within 0.05.

**On the real delivered figure** (stills looked at before and after):
* Eyes: the right eye looked 31 degrees to the side and its clear cornea sat 28 degrees off its painted iris (a
  double crescent in the front still); the left 4 degrees. Its iris sat 6.7 mm off the middle of its opening.
  After Align: both 0.0 degrees, irises within 0.1 mm of the middle of their openings, no double crescent; both
  eyes look straight out of the face in the front still. Moved at most 6.2 mm.
* Eye colour green: the iris changed, the whites and the pupil did not (both eyes share one picture).
* Skin through clothes: 4 spots found (the heels through the shoes, worst 9.7 mm); Fix all moved 797 garment points
  at most 11 mm, the shoes keep their shape. The other dressed figure: 3 spots.
* Proportions: heads tall 7.63 to 7.30 (by the legs), shoulders 1.79 to 1.70 heads, head ratio 0.67 to 0.64, neck
  to jaw 0.886 to 0.843, each in 0.7 to 2.8 s; a neck target lands within one 5 mm reading step of the chin and pit
  (0.405 for 0.40), and says so.
* **Run on Windows** with the PC's own Python (`.venv`): the four steps above replayed from their list and
  exported in 25 s (41,604 points, 27 face shapes, 48 joints and one picture changed). **Imported into Blender 5.3**
  (run in the background, so the open scene is untouched): the original and the export both load with 8 meshes,
  89,657 points, 70 bones, 200 shape keys, 108 actions and 15 pictures.

**Fixed on the way**: the working bar shared by several sections kept its cancel flag under the name `event`, which
Qt calls on every event to the widget: closing a window printed errors (renamed). A test that pinned the sidebar's
order now includes Figure.

**Not built / not checked**
* Eyes found only by part names; an eye drawn inside the head mesh with no part of its own is not found (`check`
  says no eyes). Eyes turned only as a whole; eyelids are not reshaped to fit.
* Cover lifts garments by name; a garment named only "Mesh.003" needs `--parts`. Nothing is cut or hidden.
* The panel's new buttons have not been pressed on Windows.

### 2026-12-17 night (the overnight build): all six parts built; what is not checked

**Built** (quick tests only, on this build's Linux copy with PySide6 6.11.3; the owner runs the full suite):
1. Engine, `studio/engine/figure/`: `glb.py` (reads every point set, weld, skeleton and weights; writes back by
   patching bytes: positions, normals, tangents, face-shape deltas, inverse bind matrices, moved nodes' translations,
   animation translation keys; an edited picture repacks the buffer view by view), `editlist.py` (JSON Lines beside
   the figure, undo / redo / replay with a layout check), `regions.py` (20 regions from the rig's weights by name,
   the front voted from toes, eyes and feet, the jaw estimated, the maker's `marks\*.lift.json` read when their
   `model_sha256` matches), `measure.py` (chin and pit of the neck from the front centre-line profile, widths,
   shoulders, heights in heads, verdicts against the owner's figure-drawing guide).
2. Shape tools, `tools.py`: grab (capped so it cannot fold), smooth (Taubin, open edges smoothed along themselves),
   inflate / deflate, length (joints, inverse bind matrices and every animation's translation keys move with it),
   width (all, side or front); radius, strength, soft edge, symmetry (mirrored dabs interleaved, so a stroke
   painted live equals its replay). Doubled points, the body's parts that each carry a copy of all its points, and
   the separate head and body meshes move together; face shapes follow the field tools; normals are turned only
   where something moved, so untouched points keep their exact bytes.
3. Stills without a window (`stills.py`, the Studio's own rasteriser, the figure's colour pictures, key / fill /
   rim light): front, side, back, three-quarter, close on a region, before / after / what moved. The command
   `figure` (info, regions, measure, edit, undo, redo, replay, stills, export) in `cli_tools.py`, `studio_figure`
   through MCP by itself (who: claude), docs/CLI.md "Figures", 8 tests in `tests/test_cli_tools.py`.
4. The view, `studio/app/figure.py`: sidebar section **Figure** after 3D Scan. OpenGL through Qt (QOpenGLWidget,
   GLSL 120, no new package), the engine's still when the PC gives no OpenGL. Orbit (right), pan (middle or Shift +
   right), zoom (wheel), Front / Side / 3/4 / Back / Frame, the brush outline, size / strength / soft edge,
   symmetry, the edit list (who made each step in colour), Undo / Redo (Ctrl+Z / Ctrl+Y), "Hold: before" (B), the
   along-a-bone buttons with "Show the region", Blend the line, the measurements colour-coded, Export.
5. Skin, `skin.py`: soften, clone and heal painted on the surface (texels placed on the figure; neighbours found on
   the figure in a voxel grid, so strokes cross picture seams and the line between meshes; clone and heal lay both
   places flat on their own tangent planes), triangles drawn with one colour (no picture area) treated as one
   texel, changes spread into the gutter round islands; blend_line between two parts over a chosen width.
6. Every tool says what it is best for and weak at (`tools.METHODS`, `skin.METHODS`; in `info` and the panel).

**Tests**: `tests/test_figure.py` (14), `tests/test_figure_page.py` (5), the 8 figure tests in
`tests/test_cli_tools.py`, all on the made-up figure `tests/figure_synth.py`; `test_app.py` counts 15 sections.
Measured truth on the made-up figure: crown exact, chin within 1.5 cm (its chin is round), pit within 1 cm;
shortening the neck 30 % moves the head joint, its node and its animation keys by exactly 3.9 cm; a sideways face
shape scales exactly 1.2 with a 20 % wider head.

**On a real delivered figure** (a dressed person from the 3-D tool: 121,863 points in 20 parts, 70 joints, 67 face
shapes, 108 animations, 26 pictures; not in the repository):
* Measured: head 0.217 m, neck 0.30 of a head (inside the guide, so it was not shortened), head 0.67 as wide as
  tall, 7.6 heads tall, shoulders 0.388 m. The chin and pit sit within a few millimetres of where the side still
  shows them.
* Edits made by command and looked at in the stills: Blend the line (width 5 cm): within 8 mm of the neck line the
  two sides went from 4.3 to 2.0 levels apart (8-bit); the line is softer but still visible, because the whole
  head-and-neck is a different colour from the body over a wider band and the head mesh's edge sits over the body
  as a small shading step. Soften along the top of the chest: hardly visible, because that skin is drawn with one
  colour per triangle (no picture area): each triangle can hold only one colour, so the blocky look is the
  figure's layout, better fixed in its maker. Shorten the shoulders 5 %: shoulders 0.388 to 0.378 m, 46 joints moved
  with them. A test shortening of the neck by 20 % before that: the head and its joints went down 2.1 cm, the
  body's neck stayed, the head mesh's lower neck slid over it as it should.
* The export validates (the Studio's glTF checks), keeps every count (accessors, views, meshes, skins, materials,
  textures, images, nodes, 108 animations), and **the 3-D tool's own reader loads it**: the same points, faces,
  texture coordinates and materials, the largest move 5.3 mm.
* Speed (software OpenGL, llvmpipe on 2 cores under Xvfb: a pessimistic stand-in; **not measured on the owner's
  graphics card**): open 0.5 s, first frame 0.8 s (pictures), drawing 19 ms a frame, pick 20-30 ms (throttled to
  every 40 ms), grab press 4 ms, a smooth dab 21 ms of work, a soften dab 0.5 s, clone 0.2 s and heal 0.9 s for a
  2 cm brush on the face, shorten a region 0.36 s, blend the line 7-10 s (a background job), export 8-12 s.

**Fixed on the way**: smoothing once pulled points that no triangle uses to the origin (16 cm on the real figure);
they are left alone now, with a test. Export again replaced `NAME_Studio-2.glb` beside the first: the Studio now
knows its own touched-up figure by `extras.studio_figure` (the maker's `asset.generator` is kept).

**Readings taken** (section 0.4) stand as written. Also: the edited figure's hair (a separate `hair.glb` beside a
delivered person) is not changed; when the hair is hung on the Head bone it follows a moved head joint.

**Not built / not checked, and why**
* Not run on Windows or with the owner's graphics card (no Windows session tonight): run `Run Tests.bat`, then open
  a delivered figure in Figure and look at the "ms a frame" figure under the view.
* Not imported into Godot. (Blender: imported later the same night, see above.)
* Skin tools change the base-colour picture only; normal and roughness pictures and the maker's own skin layers
  (pigment, pores ...) are not touched, so a maker that rebuilds the colour from those loses the touch-up.
* Painting skin in the view runs each dab in the window's thread (0.2-0.9 s on a face); a background painter would
  keep the view moving while it works.
* The `regions` neck on this rig holds at most 0.38 of its weight (the body's neck skin is weighted to the chest),
  which is why length and width work along the bone in space, gated by the weights, rather than by weights alone.
* Pre-existing, not from this build: `test_mcp_server.py::test_connecting_to_claude_keeps_everything_else` needs the
  `tools` folder and three `test_app.py` panel tests need models; both fail the same on the untouched copy here.
