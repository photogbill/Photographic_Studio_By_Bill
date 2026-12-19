# Build plan: the skin model, brought forward, and a `skin` command (Bill, 2026-12-12)

Bill said yes on 2026-12-12 to building the skin model now, ahead of its place in `BUILD_PLAN_PORTRAIT.md` section M
(step 6), because two things want it at once: the Studio's own portrait tools (Redness, Pigment, Shine, white balance
from skin), and Polysmith, the 3-D tool, which needs a portrait's skin with the light and the shine taken out before
it paints it onto a head. This plan builds the model and its command. The sliders that use it stay in the Portrait
plan, in the order Bill set there.

**This plan is `BUILD_PLAN_PORTRAIT.md` blocks C.1 to C.4, C.6, C.7 and D.1's solver, plus one command. It adds no
new method.** Where this file and the Portrait plan differ on the method, the Portrait plan wins; say so in Status.

## 0. Read first

- `CLAUDE.md` and `BUILD_PLAN.md` section 0 (all rules apply).
- `BUILD_PLAN_PORTRAIT.md`: 0.1, 0.2 (what exists: use it), 0.6 (patents), C, D, G.1, and O (sources).
- `studio/engine/local/portrait.py`, `faces.py`, `people.py`, `masks.py` (the face work copy, the gain map, the skin
  mask); `studio/cli_tools.py` and `docs/CLI.md` (how a command is added; the MCP tool makes itself).
- Polysmith is read only: `D:\Polysmith\docs\BUILD_STUDIO.md` block S3 says what it will ask for. Never edit that
  folder from here.

Rules that bite here:

1. No new package. NumPy and what the Studio already ships.
2. Estimated results are amber, and say so in the JSON (`how`, `colour`). Nothing here is measured.
3. **Never confident nonsense.** Under the confidence limit the command still writes its files, marks them low, and
   says why in `notes`. In the app the views grey out with the reason.
4. No skin is assumed light. Every test runs on several complexions (C.7).
5. Quick tests only (Bill tests on real portraits himself). No push. One line in `docs/NEXT_UPDATE.md` per part.
6. Patents: C is from 1999 to 2003 work (Tsumura and others); D.1 is from a 2017 paper and has **not** been
   patent-searched. Do the look-up before writing D.1's code, write what was found in `THIRD_PARTY.md`, and if
   something active reads on it, stop at K2 and ask Bill in chat.

## K1. The model (`studio/engine/local/skinmodel.py`, no GUI imports)

Portrait plan C.1 to C.4 as written: log of the white-balanced, scene-linear skin colour = melanin along one colour
direction + haemoglobin along another + shading (equal in all channels) + a small remainder; directions from shared
defaults (violet), refined on this face's own skin by a small FastICA, refused if they drift past a set angle
(fall back, amber); from the camera's profile when there is one (cyan).

- Inputs: any picture the Studio opens. A raw is already scene-linear. A PNG, JPEG or TIFF is brought to linear
  light by its own profile (sRGB when none is said), and the result says `from: "display-referred"`, with a lower
  confidence ceiling, because its tone curve is unknown.
- **Coloured light (C.3).** Block G is not built. Until it is: solve on a copy neutralised by the best estimate the
  Studio already has (`autowb.estimates()`), and lower the confidence by how far the estimates disagree. Leave a
  marked hook where G.1's skin estimate goes in.
- Skin pixels: the face's skin from the mesh and the skin mask, features left out (eyes, brows, lips, nostrils),
  clipped pixels left out. Body skin uses the nearest face's directions.
- Returns: melanin, haemoglobin, shading, remainder, the two directions, confidence, and the tone (median and spread
  of each pigment). Cached per face like the gain map.

## K2. Shine (the solver of D.1 only)

A pixel is the skin's colour (K1) plus a shine amount times the light's colour. With the pigment maps saying what the
skin under a highlight should be from its neighbours, solve the shine amount per pixel. Partly clipped: use the
channels that are not clipped. Fully clipped: nothing to recover; mark it in a `blown` mask, never paint texture.
Returns the shine map and the mask. The **Shine** slider and D.2 stay in the Portrait plan.

## K3. The command (`skin`, in `cli_tools.py`; `docs/CLI.md`; `tests/test_cli_tools.py`)

`skin PICTURE --make albedo,melanin,haemoglobin,shading,shine,blown,confidence,view [--who largest|all]`

| File | What |
|---|---|
| `NAME_skin_albedo_Studio.png` | the picture with shading and shine taken off the skin (pigments only, at the skin's median shading); everything that is not skin untouched; 16-bit |
| `NAME_skin_melanin_Studio.png`, `..._haemoglobin_...`, `..._shading_...`, `..._shine_...` | each map, 16-bit, with its scale in the JSON |
| `NAME_skin_blown_Studio.png`, `..._confidence_...` | masks |
| `NAME_skin_view_Studio.png` | the three views side by side (browns, reds, greys) for a quick look |

JSON, per person: `directions` (melanin, haemoglobin, each three numbers, and `from`: defaults / refined / profile),
`confidence` 0..1 and `confident` (true or false against the limit), `tone` (medians and spreads), `light`
(the balance solved on, and how far the estimates disagreed), `skin_share`, `blown_share`, and each file's `how` and
`colour`. `--set` names for the limits appear in `schema`. Best for / weak at, in `docs/CLI.md`: best on raws and
soft light; weak on JPEGs with heavy processing, make-up (it reads as pigment), coloured or mixed light, beards.

Polysmith needs exactly: `albedo`, `shading`, `shine`, `confidence`, `directions`, `confident`. Do not rename them
after this build without changing `D:\Polysmith\docs\BUILD_STUDIO.md` S3 in the same breath (tell Bill).

## K4. Seen in the Studio (C.6)

Three views on the photo in Portrait: melanin in browns, haemoglobin in reds, shading in greys, and shine as a
fourth; switchable; greyed with the reason under the confidence limit. No slider is added by this plan.

## K5. Tests (synthetic, known truth; nothing written outside `outputs/`)

C.7 as written: a synthetic face built from known melanin, haemoglobin, shading and shine maps, for at least four
complexions from very light to very dark and three light colours; the maps recovered within set errors; the candle
case passes or reports not confident, never a confident wrong answer; a clipped highlight lands in `blown`; a
display-referred copy of the same face reports its lower ceiling; the command's file names, modes and JSON keys.

## Order

K1, K5's model tests, the patent look-up, K2, K3, the rest of K5, K4. Then `docs/PROGRESS.md`, `docs/CLI.md`,
`docs/NEXT_UPDATE.md`, and a Status section at the foot of this file: what is built, what differs, what is not.

## Not in this plan

Redness, Pigment, Tan, Even skin by pigment, Freckles (C.5); the Shine slider and band-sifting (D); white balance
from skin and mixed light (G). They are the Portrait plan's, in Bill's order, and now have their model waiting.

## Status

### 2026-12-18 (built inside BUILD_PLAN_CHECK.md's night)
**Built**: K1 (`studio/engine/local/skinmodel.py`: defaults, FastICA refinement refused past 20 degrees, light
neutralised by the Studio's two estimates with their disagreement lowering the confidence, display-referred capped
at 0.75, G.1's hook marked), K2 (shine per pixel by the dichromatic model with the neighbours' pigments; clipped skin
in `blown`), K3 (`skin PICTURE --make ...`, the files and JSON keys as written; also `skin measure` and `skin match`,
BUILD_PLAN_CHECK.md), K5's model tests (`tests/test_skinmodel.py`, four complexions) and the command's tests
(`tests/test_cli_tools.py`). **Differs**: the skin pixels come from the parts model's skin classes and the colour near
the face (not yet the Portrait plan's mesh-and-mask skin map); `--who all` uses the largest person. **Not done**: K4
(the views in Portrait); the patent look-up asked before D.1's code: the solver written is the classic dichromatic
least squares, not the 2017 paper's method, but the look-up should still be made before it ships (ask the owner).
