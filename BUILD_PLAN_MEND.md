# Mend: tools that fix what Check finds (build plan)

The owner, 2026-12-19. Check (`BUILD_PLAN_CHECK.md`) judges pictures and figures; Figure (`BUILD_PLAN_FIGURE.md`)
touches figures up by hand and by command. This build adds the tools that **fix** the faults Check finds on the 3-D
tool's people, strong enough to change a body's build and a limb's position, and ties each finding to the tool that
mends it, so the 3-D tool can mend in place before it spends again.

## 0. Rules and decisions (read first)

### 0.1 Why: the faults left on the 3-D tool's people (read on its real failures, 2026-12-18 and 19)
| Fault | Seen as | No tool for it today |
|---|---|---|
| Patch edges in a head's skin picture | 20 hard colour edges 45 to 174 mm long on the head's Skin sheet; seams at the hair line in the face stills | `heal` takes one spot and a source at a time; `soften` blurs the pores away |
| A small pale spot on a palm | one hard edge 23 mm long (the rule is 20) | `heal` needs a source chosen by hand |
| Dark cloth tinted toward the key | 44 % of a black leotard's texels tinted green; a suit's trousers greenish; black cloth tinted purple under a blue key | nothing |
| An open seam no still shows | 85 cm open at the hips and thighs of a suit | `figure check` reports it; nothing closes it |
| A ragged collar | a shirt collar's edge zig-zags | `smooth` on a region evens the whole surface, not the edge |
| A garment's forearm bent forward | a suit's sleeves carried 14 degrees forward of the arms | `grab` can drag it, by many strokes; nothing turns a limb |
| A body's build or pose not the picture's | arms out at a different angle than the library's; a lopsided generated body; a body heavier or leaner than the character | `grab`, `inflate`, `width` one region at a time, by hand |
| A seam where the head meets the body | a lighter band round the neck at the join | `blend_line` along a line given by hand |

### 0.2 The rules this build keeps
| Topic | Decision |
|---|---|
| Points only move | As Figure's rule (0.2 there): no point, face, bone, weight, shape or UV added or removed. The pictures may change (as `heal`, `clone`, `soften` change them). Joints may move with what they carry (as `length` moves them, 0.4.4 there): their translation, inverse bind matrix and animation keys by the same offset, so the rig and every animation still fit. |
| One engine | Each tool is one plain function in `studio/engine/figure/` (figure in, numbers in, figure out), a step in the edit list, `figure edit --tool NAME` on the command line, and so an MCP tool by itself. Nothing in the window only. |
| Never blind | Each tool returns stills before and after (`--stills`), and the numbers it changed. |
| Best for / weak at | Each tool's two lines in `METHODS` (rule 7), shown by `figure info` and in `docs/CLI.md`. |
| Colour by how | Numbers measured (cyan), estimated (amber). |
| Tests | One made-up figure or picture with known truth per tool, in `tests/` (a seam of known length closed, a tint of known size taken out, a limb turned by a known angle reads that angle). Quick tests only; the owner runs the full suite; anything long goes through the job queue (rule 12). |
| House rules | CLAUDE.md: a line in `docs/NEXT_UPDATE.md` per thing built; no push; nothing to C:\ or the profile; faults report themselves; the repository holds only software: no figure, picture, person, game or path of this computer. |
| Real failures | Each tool is tried on the 3-D tool's real faults (read only; nothing of them enters the repository): stills before and after read side by side. A tool that makes a still worse is not done. |

### 0.3 Sources worth borrowing from (overlooked or unusual on purpose)
- **Seam-aware gradient-domain blending**: Liu, Ferguson, Jacobson and Gingold, "Seamless: Seam erasure and seam-aware
  decoupling of shape from mesh resolution" (SIGGRAPH Asia 2017): texels on the two sides of a UV seam are tied as
  one, so a correction solved in the gradient domain is continuous on the surface, not only inside each island.
  With Pérez, Gangnet and Blake's Poisson image editing (2003) for the solve.
- **As-rigid-as-possible deformation** (Sorkine and Alexa, 2007) for moves that must keep the surface's own detail
  while its shape changes a lot (`fit_outline`, `turn` of a garment alone).
- **Taubin's lambda/mu smoothing** (1995) for relaxing without shrinking.
- **Chroma removal by hue in OKLab** (Ottosson, 2020): a cast toward one hue taken out without greying the rest.
- **Shape from silhouettes**: a body's outline from the front and the side pictures drives its width row by row
  (the visual hull idea, Laurentini 1994, used here only to move points, never to make a mesh).

## 1. The tools

Each: what it does, its place and numbers, and the fault it is for. Names are proposals; a session may better them.

### Skin pictures
- **M1 `even_seams`**: the hard colour edges of a part's sheet (the same rule as Check: a step of 14 CIELAB within
  3 texels, longer than 20 mm), and the UV seams between its islands, evened out by a low-frequency correction
  solved in the gradient domain with seam texels tied across islands (0.3). Pores, lips, brows and fine detail are
  kept (only the correction is smooth). Place: `{"region": "head"}` or `{"part": "Head/Skin"}` or the edges a
  `check` file names; numbers: `strength`, `reach` (mm). For: the head's patch edges; the band at the neck join.
- **M2 `heal --auto`**: `heal` with its source found by itself: the nearest stretch of the same region's skin with
  the same normal direction and lightness, outside every edge Check names. Place: a spot, or every spot a `check`
  file names. For: the palm's spot; small marks the bake left.
- **M3 `decast`**: a colour cast taken out of cloth pictures: in OKLab, the chroma toward one hue (the key's, named,
  or measured as the cast's hue in the cloth's dark texels) removed on the texels of the cloth parts darker than a
  lightness, by an amount that fades with their own chroma. Skin parts never touched. For: green-, rose-, teal- or
  purple-tinted black cloth.

### Garment shape
- **M4 `close_seam`**: an open seam drawn shut: the loop `figure check` names is split into its two sides, each point
  paired with the nearest on the other side, and both moved half way to meet, with a falloff into the cloth behind.
  Nothing is welded (points only move), so the faces meet edge to edge. For: the suit's 85 cm opening at the hips.
- **M5 `hem`**: a ragged edge made clean: an open loop (a collar, a cuff, a hem) smoothed along itself (a 1-D
  Laplacian on the loop, the zig-zag taken out, its length kept), the points kept on the cloth's surface, a band
  behind it relaxed so no fold forms. For: the ragged collar.
- **M6 `relax`**: lumps relaxed by Taubin smoothing within a region, volume kept, the edges of the garment fixed.
  For: a lumpy coat, a bumpy chest.

### Position
- **M7 `turn`**: a limb turned about its joint by degrees: `{"region": "forearm_l"}`, numbers `{"forward": deg,
  "apart": deg, "twist": deg}`. Every part moves by its own skin weights (linear blend, as the rig would pose it),
  and the joint below it, its inverse bind matrix and its animation keys go with it, so this changes the rest pose,
  not a frame. `"parts": ["costume"]` turns only the garment's points, carried onto the arm (the joints stay), for a
  sleeve that sits off its arm. For: the suit's forearms 14 degrees forward of the arms; arms that came out at
  another angle than the body's.
- **M8 `pose_match`**: the arms' rest angle set to a number (`apart_deg`, both sides alike or each), by `turn` on
  the upper arms and the garment with them. For: figures that must share one rest pose (library poses, sleeves cut
  from another picture).

### Build (strong sculpting)
- **M9 `symmetry`**: each point and its mirror across the body's middle plane (found from the spine's joints, or
  given) moved toward their average, by `amount` 0 to 1, region by region or all; pictures untouched. For: lopsided
  shoulders, uneven legs from a generator.
- **M10 `mass`**: a region heavier or leaner along its own normals, in centimetres, with a smooth falloff to its
  neighbours and the joints' outline kept (inflate's region version, measured in cm, not a share). For: thighs,
  arms, belly, chest made to the character.
- **M11 `fit_outline`**: the figure's outline drawn to a picture's: the front picture (and the side, when given) of
  the character, scaled to the figure's height by the feet and the crown; row by row, the figure's left and right
  edges (and front and back) moved to the picture's, carried inward by an as-rigid-as-possible field (0.3) so the
  surface's own detail survives; `protect` regions (head, hands by default), `strength` 0 to 1, at most `most_cm`.
  For: a body whose build is plainly not the character's: the big hammer. Weak at: loose clothes in the picture
  (it would fit the body to the coat); hair.

### Check names the mend
- **M12 `mend` in every finding**: each finding of `check` (`figure check`, `check render`, `skin measure`, `audit
  person`) carries the step that fixes it, when one exists: `"mend": {"tool", "place", "numbers"}` (an open seam:
  `close_seam` on that loop; a hard edge: `even_seams` on that part; a tinted cloth: `decast`; a sleeve off its arm:
  `turn` with the garment's parts). And **`figure mend FIGURE.glb --from check.json`** runs the named mends once,
  draws the stills before and after, runs the check again, and keeps each mend only when its finding reads better
  and no still reads worse; the rest are taken back. The 3-D tool's gates then call one command, not a table of
  their own.

### Checks the 3-D tool's next builds ask for (added 2026-12-19)
The 3-D tool's builds J (cloth painted from the picture), K (the head is the portrait) and L (the figure that moves)
each read their own work and want the Studio as the second witness, since a redo needs two measures that agree.
- **M13 `check render --surface`**: beside the outline readings of `check render`, part by part: the still's colour
  against the picture's (CIELAB, the median), the share of a named key colour left on cloth (`--key green`), and the
  detail kept (the still's fine detail as a share of the picture's own). For: cloth the generator smeared or tinted;
  a painted costume that is the picture's. Weak at: a still under a strong light (ask for an unlit still).
- **M14 `check picture --portrait`**: is a portrait fit to be baked onto a head: the face turned or tilted, an eye
  shut, the mouth open, the light uneven (the two cheeks' shading by the skin model, a hard shadow's edge across the
  face), the face small in the frame, hair over the brows or eyes. Each reason with its own verdict.
- **M15 `figure check --pose`**: the garment readings of `figure check` (open seams, skin through the clothes, a loose
  piece) on the figure posed by bone turns given by name (`arms_down`, `arms_up`, `stride`, `knee_bend`, `twist`) or
  as numbers, the file untouched (the pose is `turn`'s own blend, read and thrown away); and in `figure measure`, each
  palm's facing. For: a seam that only opens when the arm comes down; hands that hang palms forward.

## 2. Order

Revised 2026-12-19, the same day, before any tool was built. The 3-D tool's build J takes the causes of two faults
away (the cloth is painted from its picture, so no cast is left; the cut runs along a smooth line, so no edge is
ragged), so `decast` and `hem` go last: they stay for figures already made and as the fallback. What the 3-D tool's
gates call as mends, and the three checks its builds use as a second witness, come first.

1. M12's shape (the `mend` field and `figure mend`), with M1 and M7: the head's seams and the sleeve's angle are the
   faults on the people made so far.
2. M4, M6, M2: what the 3-D tool's gates call as mends (an open seam, lumps, a spot).
3. M13, M14, M15: the three checks.
4. M9, M10, M11, M8: the strong sculpting and the rest pose.
5. M3, M5: the fallbacks.

Whatever a night reaches is usable: each tool stands alone.

## Status

(kept true as the build goes; newest first)

### 2026-12-19, later: the three things left open, finished

1. **M12 for the other checks.** `skin measure` (on a figure, a picture or a still), `check render` and `audit person`
   now write `findings` with their mends (`engine/figure/mend.py`: `tone_findings`, `render_findings`):
   * a part's skin tone off the face: on a figure, the new step **`skin_match`** for that part
     (`engine/figure/skin_match.py`: `skin match`'s pigment move, as an edit step on the pictures as the edits left
     them, so it can be undone, replayed and run by `figure mend`); under the figure's own cloth: no mend (no still
     shows it); on a picture or a still: no step, the command `skin match` named;
   * skin where the picture has cloth on a limb (`check render`): `close_seam` on that limb's region, which now finds
     the widest opening there by itself (no place needed); on the torso or the feet: no mend;
   * the key's colour left on cloth (`check render --surface --key`): `decast` with that key.
   `audit person` gathers these with the figure's own `figure check` findings (the skin tone included), so
   `figure mend FIGURE.glb --from audit.json` mends a person in one command. `figure mend` reads the tone (each
   part's OKLab distance from the face) and the cast (decast's share of tinted dark texels) when a finding needs them.
   Tests: `test_mend.py` +2 (the made-up figure's hands, lighter and pinker than its face, are a finding whose
   `skin_match` is kept and halves the distance; a slit dress shut by region alone, 10 mm to under 2), `test_cli_tools.py`
   +1 (`skin measure FIGURE.glb` names `skin_match`).
2. **The Figure panel's Mend group** (`studio/app/figure.py`): Check (every finding with its mend first, ticked;
   those with no mend say "look"; the full text and any command in the tooltip), Mend the ticked (kept steps go into
   the edit list; what was taken back is said with why), one press each for even skin seams, heal spots, match skin to
   face, take out a green cast, close a seam and relax (on the region chosen under Along a bone), even both sides,
   Turn (forward, apart, twist; Garment only), Set arms (pose_match), Mass (cm) and Fit to a picture (asks for the
   front picture). Each button's tooltip says what it is best for and weak at, and the note under them repeats it for
   the last one pressed. Test: `test_figure_page.py` +1 (Check lists cover and skin_match; Mend the ticked with only
   the cloth ticked keeps cover and no spot is left; Turn and Match skin to face go into the list), run offscreen
   with PySide6 6.12. The group was looked at drawn offscreen: it fits the panel, the findings wrap.
3. **fit_outline on a bare body**: the suited singer's bare body as made (before the costume), with his bare picture.
   * **Fixed on the way:** it read the two sides 1.15 and 0.89 (on the dressed suit earlier, 1.03 and 0.80): the
     figure's middle was taken from the hips joint, which on this body sits 3 cm off the middle of its flesh. Each
     outline's middle is now read from the outline itself (its torso rows); after: 1.007 and 1.013, as a body made
     from that picture should read.
   * On the body as made, the fit moves at most 3.9 cm and the stills (front, side, back) read the same as before.
   * **With known truth on real geometry:** the same body given 2 cm of mass on the thighs, waist and hips, then
     fitted to his picture: the front outline's row widths were off the made body's by 3.24 cm on average, after the
     fit by 2.30 cm; the thighs and hips come back to within 0 to 0.6 cm of their made widths, the waist less (its rows
     share heights with the hands). The head moved 1.3 mm. In the stills the build is the picture's again from the
     front; from the three-quarter view the thighs keep their added depth (a front picture alone does not change depth:
     now said in its weak-at, as is mass's slimmer line where regions given mass one after another meet, seen here
     across the belly).

Quick tests on this Linux copy: the figure, mend, check, skin model, cover, Figure page and command tests pass (136);
`test_app`'s paste-a-look test fails here with or without this build (not this build's). Not run on Windows.

### 2026-12-19: all fifteen built, in section 2's revised order; what each did on the 3-D tool's real faults

**Built** (quick tests only, on a Linux copy: NumPy 2.5, SciPy 1.18; the owner runs the full suite; not run on
Windows or through the connector, whose tool list is made when the Studio starts: restart it to see the new flags):

| | Tool | Where | Test (made-up, known truth) |
|---|---|---|---|
| M12 | `mend` in `figure check`'s findings; `figure mend --from check.json` | `engine/figure/mend.py`, `cli_tools.py` | `test_mend.py` (a mend that helps kept, one that bares the body taken back; findings read back from the JSON), `test_cli_tools.py` |
| M1 | `even_seams` (and the hard-edge rule, `sheet.py`) | `even.py`, `sheet.py` | a pale square patch on noisy skin: no edge over 20 mm after, the patch the skin round it (within 4 dE), the noise kept texel for texel (correlation over 0.85) |
| M7 | `turn` | `limbs.py` | a forearm turned 20 degrees forward reads 20 (within 0.5), the hand joint lands within 3 mm of where the turn puts it, the elbow stays, the written file carries it; a garment-only turn moves no joint and no body point |
| M4 | `close_seam` | `garment.py` | a dress cut along its length with a 10 mm gap: gap 10.0 mm before, 0 after; the seam check's open length down to a fifth |
| M6 | `relax` | `garment.py` | lumps of up to 4 mm round a dress: their spread down by a third or more, the mean radius within 2 % |
| M2 | `heal_auto` | `heal_auto.py` | a pale spot 14 texels across: found, a source found by itself, no edge over 20 mm after |
| M13 | `check render --surface --key` | `engine/check/render.py` | the same person twice reads the same (0 dE, pass); cloth tinted to the key reads it on both readings: redo |
| M14 | `check picture --portrait` | `engine/check/portrait.py` | a 9 degree tilt reads 9 (within 0.5); both eyes shut redo; the mouth open named; no face: look, never pass |
| M15 | `figure check --pose`, palms in `figure measure` | `limbs.py` | the posed reading leaves the figure as it was; an unknown pose is refused |
| M9, M10 | `symmetry`, `mass` | `build.py` | a thigh made 1 cm fuller reads 1 cm at its middle and nothing at the knee; symmetry halves the mirror gap and more |
| M11 | `fit_outline` | `build.py` | an outline of the figure with thighs 20 % wider: the fit gets two thirds of the way or more; the head unmoved |
| M8 | `pose_match` | `limbs.py` | both upper arms set to 30 degrees read 30 (within 0.5) |
| M3, M5 | `decast`, `hem` | `decast.py`, `garment.py` | a green cast in black cloth down to under a third, its lightness kept, dark red and bright cloth untouched; a collar zig-zagged 4 mm: raggedness down by two thirds, its height kept |

`test_mend.py` 10 tests, `test_check.py` +2, `test_cli_tools.py` +1, all pass; `test_figure.py`,
`test_check_figure.py` pass. (`test_mcp_server`'s connect test needs `tools\` that this Linux copy lacks: not this
build's.)

**Readings taken** (no one to ask; each is reversible):
* **The hard-edge rule** is copied into the Studio as Check's own (`sheet.py`: 14 dE across 3 texels, 20 mm, skin
  within 35 dE of the part's tone, sheets read at most 2048 wide, the finger ends left out). Edges along **hair-like
  features** (much darker than the skin and textured: brows, a moustache) are counted apart and are not faults, and no
  mend changes those texels; a smooth shadow is not a feature.
* **even_seams** solves its smooth correction at most 1024 wide inside the reach (12 mm by default; a closed patch
  smaller than the reach is evened whole), then a second solve at the picture's own size in a strip a few texels
  wide along each edge, so the step is cancelled where it is. The rule's edge texels are grown along weaker steps
  (half the limit, joined to them), since noise breaks a real step into pieces.
* **turn** moves the joints below the pivot by offsets (as `length` does); the bones' own directions are not turned.
* **The sleeve reading** (M12) is read on the **forearms only**: on the upper arms the shoulder's bulk and a body cut
  away under its garment moved the reading 4 to 35 degrees from one slicing to the next on the real suit.
* **figure mend** judges "no still reads worse" by the check's own numbers and one new one read from stills: the
  share of bare skin in six views (front, both sides, back, both three-quarters). A mend that only leaves new spots
  of skin through the cloth is tried once more with `cover` after it (both kept, or neither).
* **Open seams under 5 cm** name no mend (`close_seam` drew a 3 cm opening at the real suit's collar shut and folded
  the cloth's edge into a dark notch by the shirt): a person looks.
* **fit_outline** uses a smooth row-by-row scale field about the body's middle line (smoothed over 4 cm of height),
  not the as-rigid-as-possible field the plan names; ARAP is left for a later build.
* **decast**'s hue is green by default (the only key the 3-D tool keeps); "measured" is asked for by name, since on
  real sheer tights the cloth's commonest tint is their own warm brown.
* **check render --surface** reads cloth only (the head and hands are left to `skin measure`); a part whose picture
  has no fine detail of its own is not judged for detail.

**On the 3-D tool's real faults** (its closing note; read only, from copies; nothing of them is in the repository;
stills read before and after side by side):
* *The suited singer's head sheet*: the rule reads 37 edges over 20 mm, the longest 219 mm (the 3-D tool's gate
  counted 20, 45 to 174 mm: it lists 20 at most). `even_seams` (27 s): 7 left, all along the moustache and brows
  (held as features, 21 to 90 mm), **no fault left**. In the stills the scalp's painted patches (orange skin in the grey
  hair, hard grey polygons at the back) are soft blends now, the temple's dark crescent is softer, the face, the
  moustache and the brows are as they were. Not worse anywhere; the face's own oval (a soft edge) still shows, as
  before.
* *The palm's 23 mm spot* (the rule here: 21.1 mm): `even_seams` 21.1 to 11.7 mm; `heal_auto` 21.1 to 10.1 mm (its
  source found 4.5 cm away on the same palm). Both: the pale spot is gone, the creases kept.
* *The 85 cm open seam at the hips*: `close_seam` alone: gap 10.9 mm to 0.2 mm, 99 % of the loop shut, the hips seam
  gone from the check, the skin-coloured gap at the seat gone in the back still, front and side unchanged. In
  `figure mend` it first left 3 more spots of skin through the cloth: tried again with `cover`, both kept.
* *The whole suited singer through `figure mend`* (20 findings, 5.3 minutes on the Linux copy): kept both skin
  pictures' mends, 10 of the 12 seams it may mend (open seams 2.39 m to 0.26 m; one taken back for leaving skin
  through the cloth, three that did not read better), the eyes' Align (5.5 degrees to 0), and `cover` with the first
  seam (spots of skin through the cloth 10 to 3, the worst 6.3 to 5.1 mm). Bare skin in the stills 12.49 % to
  12.47 %. Front, side, back and three-quarter stills read side by side: the seat's gap shut, the scalp evened,
  nothing worse.
* *The garment's forearms carried forward*: the reading gives 9.7 and 18.9 degrees off the arms (forward 9.7 and
  14.2: the 3-D tool's carry read 13.5 and 14.3). **But turning the sleeves back by it is worse**: it pulls the cuffs
  off the wrists and bares the forearms in the stills (bare skin 12.5 % to 13.4 %, spots of skin through the cloth
  3 to 5), so `figure mend` takes both turns back, and the finding stays a look. The body's arm under the sleeve is
  the cut-away body's points, which are not where the visible hands hang: the sleeves follow the hands, not those
  points. `turn` itself works (made-up truth above); this figure's fault is not a turned sleeve.
* *The green tint in dark cloth*: on the suited singer's burgundy suit `decast` (green) finds 0.5 % of the dark texels
  leaning to the key: the olive blotches on his trousers are a colour of their own, not a cast, and it leaves them
  (a mend for them is not in this plan). The dancer's delivered black leotard: 0.0 %. The 3-D tool's colour-only
  trial costume: 0.0 % toward green. No real cast was found to take out; the tool is tested on made-up truth only.
* *Ragged collar*: `hem` built and tested on made-up truth; not tried on the suit's collar (the 3-D tool's build J
  takes its cause away, and the collar's loop is the 3 cm opening above, which no mend touches).
* *M13* on the suited singer: his dressed picture's face and skin are painted key green, so the body finder cannot read
  it: `look`, never pass (as Check found). On the dancer's front still against her dressed picture: cloth within
  2 to 9 dE everywhere but the **left forearm, 17 dE and 9 % of the picture's fine detail: the open sleeve Check
  found** (skin where the picture has cloth); no key on any cloth.
* *M14* on the suited singer's portrait: pass on turn (0.8 degrees, both readings), tilt, eyes, mouth, size; **look on
  the light** (the cheeks 30 apart in lightness and a step of 9.6 across the face: the portrait is lit from one side,
  which reads plainly in the picture). His face still from the gate: turned 9 to 11 degrees (look), light look.
* *M15* on the suited singer: arms down 45 degrees: open seams as at rest, 39 spots of skin through the clothes
  (10 at rest: the armpits); both palms face the front (the fault the plan names: hands that hang palms forward).
* *M9, M10, M11, M8 on the suit* (tried, nothing kept): `mass` +1.5 cm on the thighs reads as fuller trousers, no
  tear. `symmetry` over the whole dressed figure makes the overlapping jacket front and the face mirror-averaged:
  **worse** (its weak case: use it by region on a bare generated body). `fit_outline` of the dressed suit to his
  bare picture: **worse** (its weak case, clothes on one side and none on the other; it also read the two sides 1.03
  and 0.80, the middles disagreeing: fixed later the same day, see above, where it was also tried on his bare body). `pose_match` 60 degrees: the arms
  read 31.7 and 33.6 before, 60.0 after.

**Not built / not checked, and why**
* Not run on Windows or through the connector; the connector's tool list is made at the Studio's start.
* ~~M12 for the other checks~~ and ~~the Figure panel's buttons~~: done later the same day (above).
* ARAP for `fit_outline` (see the readings).
* `even_seams` across two parts' sheets (the neck's join) is built (seam pairs between sheets by their place on the
  figure) but was not tried on the real neck: the 3-D tool's head joins its body under the collar here.
* The 3-D tool's builds J, K and L ran beside this one; nothing of the 3-D tool was changed.

### Earlier

Not started before 2026-12-19.
