# Check: commands that judge pictures and figures (build plan)

The owner, 2026-12-18 (overnight build, nobody at the keyboard). Commands that judge a picture of a person, a pair of
pictures, a finished figure's still and a figure itself, so that a tool which makes 3-D people in steps can check
its own work at every step, **before** it spends the expensive steps. Everything here is a command first
(`studio/cli_tools.py`, so the MCP connector and other programs get it by themselves); no window work is needed.

## 0. Rules and decisions (read first)

### 0.1 Why
The 3-D tool makes a person in steps: a picture of the person bare, a picture of them dressed in the same pose, a
body from the first, a garment cut from the second, then a head, skin, rig and delivery. Its generators are small
models and fail at random. Faults found so far were all found late, after the expensive steps:
* a start picture that drew each sleeve twice became a four-armed body;
* a lean man's bare picture came out as a woman with her hair in a bun;
* the dressed picture held its arms 5 to 16 degrees away from the bare one, and the sleeve came out open;
* the finished figure's chest and hands are lighter and pinker than its face.

**The owner's rule: redundancy makes up for small models. Check before spending, and have two independent measures
agree.**

### 0.2 What every command here does
| Topic | Decision |
|---|---|
| Verdict | One plain verdict: `pass`, `redo` or `look`, with the reasons (`reasons`: one plain line each). `redo`: plainly wrong, do not spend on it. `look`: a person should look (a measure is near its limit, two measures disagree, or the finders could not read the picture). `pass`: every check inside its limit. |
| Numbers | Every number says how it was got: `{"value", "how": "measured" \| "estimated", "colour": "cyan" \| "amber"}`. Measured = read straight off the picture's outline or points; estimated = from a rule (the eye line halves the head, the shoulder points sit at the pit of the neck ...). |
| Two measures | A fault that sends a picture back (`redo`) is found by two independent measures that agree; one measure alone gives `look`. |
| Never a false pass | When the body finder cannot read the picture (no person, low confidence, points off the person) the verdict is `look`, never `pass`, and the JSON says `readable: false` and why. |
| A picture of what it found | `--make view` (on by default) writes `NAME_check_Studio.jpg` (or `_pose_`, `_render_`, `_audit_`): the picture with the points, the measures and the flags drawn on it, colour-coded (green pass, amber look, red redo; cyan measured, amber estimated). |
| Limits | Every limit has a `--set NAME=VALUE` name, listed in `schema` under the command. |
| Best for / weak at | Each command and method says it, in its JSON (`method`) and in `docs/CLI.md` (rule 7). |
| House rules | CLAUDE.md: one line in `docs/NEXT_UPDATE.md` per thing built; a line in `docs/CLI.md` and a test in `tests/test_cli_tools.py` per command; no push; nothing to C:\ or the profile; faults report themselves; tests on made-up data with known truth; quick tests only (the owner runs the suite; long work through the job queue); .bat files keep CRLF; **the repository holds only software: no figure, picture or path of this computer, nothing that names a game or a person.** |
| Real failures | Every command is tried on the 3-D tool's real failures and plainly right cases (read only; nothing of them enters the repository). A check that fails a plainly right picture or passes a plainly wrong one is a bug in the check: fixed, and the case kept as a made-up test. |

### 0.3 Readings taken (no one to ask; each is reversible)
1. **Command names.** `check picture PICTURE`, `check pose BARE DRESSED`, `check render STILL PICTURE` (the message's
   "compare pose" and "compare render" are actions of one `check` command, so one MCP tool `studio_check` carries all
   three); `skin measure`, `skin match` and `skin split` (the skin plan's `skin PICTURE --make ...` still works: with
   no action word, `skin` splits, which is what the 3-D tool's build S3 asks for); `flatten PICTURE`; `figure diet`
   and the new findings of `figure check`; `audit person`.
2. **The head** is measured from the face: chin from the face mesh, the crown by the figure-drawing rule that the eye
   line halves the head (estimated). The top of the hair is measured separately (the outline above the face), so a
   bun or tall hair never makes the head look long. Head width is the face's width at the cheekbones (estimated as
   the skull's).
3. **The pit of the neck** is the middle of the two shoulder points (estimated); the neck's width is measured on the
   outline half-way between chin and pit.
4. **Build** is measured on the outline at three heights found from the points: shoulders (the outline just under
   the arms' roots, arms cut away by their tubes), waist (the narrowest place between ribs and hips) and hips (the
   widest place round the hip points); each as a share of the height and as shoulder / hip and waist / hip. A brief
   (`--brief JSON`) gives ranges to hold them to; without a brief only the guide's proportions are judged.
5. **Extra limbs**, two measures: (a) arcs round each shoulder and each hip, on the outer side, at two distances
   (0.6 and 1.1 of the upper arm's or thigh's length), counting separate runs of the person outline that cross each
   arc (an arm or leg makes one); (b) the share of the person outline that lies outside the outline drawn from the
   body points (the cut-out's body envelope). Both over their limits: `redo`; one: `look`.
6. **Pose difference** (check pose): the angle at each shoulder (upper arm against the torso's down line), elbow,
   hip (thigh against the torso's down line) and knee, and the upper arm's and thigh's own direction in the picture;
   the difference between the two pictures in degrees. Scale (torso length) and position (torso centre, in shares of
   the height). A joint is **estimated** when its point is unsure, or when cloth hides it: the outline shows no
   gap between the limb and the body or the other limb at that joint, or the parts model calls it clothes over a
   width wider than the limb.
7. **Render against picture** (check render): both are found, the still is lined up on the picture by the body
   points (a similarity fit on the torso and limb points that both see), the two person outlines are compared, and
   every mismatch is given to its nearest body part; skin against cloth is compared per part too (a still showing
   skin where the picture shows cloth is "cloth missing"). Sizes in cm, from the figure's height (`--height-m`,
   1.75 when not said, and the JSON says which).
8. **The skin model** is BUILD_PLAN_SKIN_MODEL.md's K1 and K2, as written there; `skin measure` reads the tone by
   part (face, neck, chest, arms, hands, legs) from the skin the parts model and the body points find; `skin
   match` moves the melanin and haemoglobin of one picture's skin to another's (per pixel, in the log domain), the
   shading left as it is. For a figure, the head's skin is the reference and the body's and hands' colour pictures
   are moved to it, written as `NAME_Studio.glb` beside the figure.
9. **Flatten light** takes the baked shading out of a colour picture as a smooth, edge-aware light field (on skin,
   the skin model's shading), keeps the original, and writes `NAME_flat_Studio.png` and the light it removed. Always
   estimated (amber).
10. **Figure diet**: pictures are halved, the one with the largest size times least-seen first, until under the budget;
    never below a floor (256 px; 1024 px for the head's colour picture). "Seen" is the share of the figure's
    surface the picture covers, weighted by role (colour 1, normal 0.6, others 0.4) and by place (head and hands
    1, body 0.7, a part that lies under cloth 0.3). Written as a copy; before and after in MB.
11. **Seams and loose pieces** (figure check, report only): open edges in a garment part are grouped into loops; a
    loop that goes round a limb, the neck or the body (it covers most of the way round its nearest bone) is a cuff,
    neckline or hem; any other open loop longer than 2 cm is reported with where it lies. Garment pieces not joined
    to the rest are reported, and each animation is sampled to find pieces that swing clear of the body (further
    than 4 cm from it).
12. **Audit person**: a folder of the 3-D tool's person (or the files named one by one) is searched for its bare
    picture, its dressed picture, its delivered figure and its stills; every check that applies is run; one JSON and
    one contact sheet with every flag in colour.

## 1. The work, in order
1. `check picture` (`studio/engine/check/picture.py`).
2. `check pose` (`pose.py`).
3. `check render` (`render.py`).
4. The skin model (`studio/engine/local/skinmodel.py`), `skin measure`, `skin match`, `skin split`.
5. `flatten` (`studio/engine/local/flatten.py`).
6. `figure diet` (`studio/engine/figure/diet.py`); seams and loose pieces in `figure check` (`seams.py`).
7. `audit person` (`studio/engine/check/audit.py`).

## Status

(kept true as the build goes; newest first)

### 2026-12-18 night (the overnight build): all seven parts built; what each said on the real failures

**Built** (quick tests only, on a Linux copy: NumPy 2.2.6, SciPy 1.15.3; the owner runs the full suite):
1. `check picture` (`studio/engine/check/common.py`, `picture.py`): in frame, facing, arms clear (angle at each
   shoulder, and background between arm and body), legs apart (a skirt that hides them is `look`), proportions in
   heads (estimated, `look` at most), build ratios, hair above the crown, a brief (`--brief`), the same person
   (`--like`), and extra limbs by three counts (arcs round each shoulder at the forearms' distance, rows across the
   body, the outline outside the body's own outline); two must agree for a redo.
2. `check pose` (`pose.py`): angle, bend and where the wrist / ankle went, per joint; tight limits under a sleeve
   (redo from 3 degrees when the wrist moved too); estimated joints (loose cloth, unsure points) never a redo alone;
   scale and position; the same person (face shape by Procrustes, skin by face and hands, OKLab).
3. `check render` (`render.py`): a similarity fit on the body points, outlines part by part in cm, cloth missing by
   the parts model and by colour (both for a redo), the feet.
4. The skin model (`studio/engine/local/skinmodel.py`, K1 and K2) and `skin [split] | measure | match`
   (`studio/engine/check/skintone.py`): split writes the K3 files and JSON keys the 3-D tool's build S3 names;
   measure reads lit skin by part against the face (pictures, stills, a figure's own colour pictures); match moves
   pigments (picture to picture; a figure's body and hands to its head, from its pictures or from a still).
5. `flatten` (`studio/engine/local/flatten.py`).
6. `figure diet` (`studio/engine/figure/diet.py`); open seams, loose pieces and the swing test in `figure check`
   (`seams.py`, `pose.py`: a figure posed at a time of its animation).
7. `audit person` (`studio/engine/check/audit.py`): one JSON, one contact sheet.

Tests (made-up data, known truth): `tests/check_synth.py` (a person drawn from capsules, with points, face mesh,
classes, sleeves, extra arms, an open sleeve), `tests/test_check.py` (9), `tests/test_skinmodel.py` (8, four
complexions), `tests/test_check_figure.py` (1: a closed sleeve has two cuffs, a cut one an open seam),
`tests/test_cli_tools.py` +13 (check, skin, flatten, diet, garment, audit). Each real failure below is kept there as a
made-up case. test_mcp_server passes (the new tools appear by themselves).

**Readings added during the build** (0.3 stands; these were settled on the real pictures):
* Arms in the 3-D tool's start pictures sit 23 to 28 degrees from the body (the words ask 45; the points read the
  shoulder joint): `arm_angle_min` is 15, redo under 8.
* Extra arms show only from the elbows down (the doubled arms split there), so the arcs are at 1.4 and 1.9 upper-arm
  lengths and the rows run from the chest to below the hips.
* Build ratios do **not** tell the woman from the man in the two bare pictures (shoulders / hips 1.48 against 1.54,
  waist / hips 0.80 against 0.80): the wrong-sex picture is caught as "not the same person" against the dressed
  picture (face shape and skin), not by the brief.
* Skin tone is read on each part's lit skin (its 60th to 92nd lightness percentiles), so shadowed eye sockets and
  legs further from the light do not count; a still (one light) has tight limits, a picture loose ones; a part with
  under 15 percent of the face's skin pixels is not judged (sheer tights read as skin).

**What each command said on the 3-D tool's real material** (read only; none of it is in the repository):
* *The start picture that drew each sleeve twice* (dancer A): bare picture **redo**, more than two arms (arcs 2
  and 2, rows 2 and 2; 2.1 % outside the body's outline); its dressed start picture **redo** too (the same count).
* *The lean man's bare picture that came out as a woman with a bun* (dancer B, first try): alone it passes (the build
  ratios read like a man's, see above; with `--brief '{"hair": "short"}'` it is `look`: hair 0.31 head above the
  crown). With `--like` the dressed picture, and in `check pose`: **redo**, not the same person (face shape 0.046
  against under 0.040 for the same person drawn twice; face 0.22 lighter, hands 0.08 lighter).
* *The dressed picture holding its arms away from the bare one* (dancer B): `check pose` **redo**, worst joint
  the left shoulder: 3.4 and 3.5 degrees under the sleeves, wrists 0.07 torso lengths; ankles 0.11 and 0.08 (`look`,
  the slippers); the face's and hands' skin 0.10 and 0.07 lighter in the bare picture (`look`).
* *The open sleeve against the dressed picture* (the delivered dancer's front still): `check render` **redo**: cloth
  missing on the left forearm (35 % of its cloth shows skin, 5 cm across, model and colour agree); right upper arm and
  forearm `look` (model only); the torso shows skin on 15 % of the leotard (the delivered V is deeper than the
  picture's); the still has 9 cm more outline at the right upper arm (the feather cape); feet within 1.4 cm. Its
  garment in `figure check`: open seams at both shoulders (58, 29 and 23 cm) and the left upper arm (10 cm), small
  ones at the thighs; the neckline found as an opening; no loose pieces.
* *The chest and hands lighter and pinker than the face*: the dancer's front still, `skin measure --kind still`:
  **redo**, the chest lighter and paler than the face (OKLab 0.053, pigments 0.15, both agree), hands `look` (0.038,
  0.27), neck `look`. The waist-up still: neck **redo** (0.059, 0.14), chest and hands `look`. In the figure's own
  colour pictures: **redo**, the arms (0.064, 0.20), chest, hands and legs `look`. `skin match` on the figure from its
  pictures: after, every part's pigments within 0.01 of the face, a lightness difference left (`look`: shading is
  left alone by design); `--still` takes the shifts from the still instead (there the arms are mostly sleeve, so the
  arms were barely moved and stay `redo` in the pictures).
* *Plainly right pictures*: every other bare start picture **passes** (two men in uniform, four women in white dresses, dancer B); the dressed ones pass or `look` (legs hidden by
  a skirt: `look`, never redo; the uniform's right arm at 13 degrees: `look`). Pose of the plainly right dress pairs
  (three of the women): `look` only (legs under the skirt estimated), never redo.
* *Found on the way, not on the list*: One woman's bare picture is a pale woman made from a dark-skinned one:
  **redo**, the skin is not the same person's (face 0.27 lighter, hands 0.10, both agree). One uniformed man's bare picture
  is 12 % larger than its dressed one, arms 3 to 6 degrees apart under the sleeves: **redo**. Another woman's latest front still lacks the long sheer overskirt of its dressed picture (20 cm of outline missing on the right shin):
  **redo**.
* *How often the finders could not read a picture*: all 18 start pictures read (confidence 1.0). Of 14 others: both
  waist-up stills are "unreadable" for whole-body checks (the legs are out of frame: correct, and `skin measure`
  still reads them, saying so); 3 of 6 green-keyed garment pictures have no face found (the face is painted key
  green): those get `look`, never a pass.
* *Flatten* on the dancer's pictures: the body's colour 1.1 stops of light taken out; the costume's 4.3 (mostly black
  cloth: its weak case). *Figure diet* on the dancer: 590 MB of pictures in memory to 489 (budget 512; four 3072 x
  2048 pictures halved), the file 88.4 to 81.5 MB, 12 s. `audit person` on the dancer: one sheet, 8 checks, **redo**.

**Not built / not checked, and why**
* Not run on Windows or through the connector (no Windows session tonight): run `Run Tests.bat`; the commands appear
  in the connector by themselves.
* K4 (the skin views in the Portrait window) not built: no window work was asked for tonight.
* The patent look-up the skin plan asks before D.1's code (K2) was not done: the shine solver written is the classic
  dichromatic least squares (Shafer 1985) with neighbours' pigments, not the 2017 paper's method; the owner may want
  the look-up before it ships.
* `skin split --who all` uses the largest person only (said in the help).
* The swing test of loose garment pieces is built and tested only by construction: the dancer's garment has no loose
  piece, so no real animation was sampled.
* `check render` has no plainly right real still to pass (both real stills tonight show real faults); its pass is
  tested on made-up data.
* Environment, not code: on this Linux copy the stack tests cannot delete files in the shared folder; they were left
  out of the quick run.
* The 3-D tool's own build ran beside this one and rolled the dancer back in its folder during the night; his
  delivered figure was read from its `_moved` copy.

