# BUILD_PLAN_PAINT.md: Paint, a digital painting section for the Studio

Bill, 2026-11-23 evening: "a comprehensive digital painting section, with support for drawing tablets", first for a
friend in Brazil who paints on **Linux** with a **Huion HS64**. "I want to match it and beat it" (Krita), and the
new Moko app too. "It may take many sessions." Language: English is fine.

This plan says what Krita and Moko do, what Paint will do, in what order, and how we will know each part works.
Read section 0 before building anything.

---

## 0. Decisions, facts and rules

### 0.1 What we are matching (researched 2026-11-23)

**Krita** (krita.org/en/features, docs.krita.org; GPL-3.0, KDE, 20+ years, ~67,000 commits):
- Interface: movable dockers and saveable workspaces, custom shortcuts, 30+ dockers, dark and light themes.
- Brushes: 100+ presets, three stabilizer methods plus a Dynamic Brush tool with drag and mass. **18 brush
  engines:** Pixel, Color Smudge, Bristle, Chalk, Clone, Curve, Deform, Dyna, Filter, Grid, Hatching, MyPaint,
  Particle, Quick, Shape, Sketch, Spray, Tangent Normal. Brushes are organised with tags.
- Wrap-around mode for seamless textures; resource manager with bundles.
- Vector and text: vector library, comic word bubbles, editable anchor points, text tool, SVG-based vectors.
- 2D animation: timeline (thousands of frames), audio, onion skin, opacity/position tweening, FPS, drop frames,
  export to video or image sequence.
- Drawing assistants: vanishing point, straight line, ellipse, fisheye (curvilinear perspective).
- Layers: paint, vector, filter, group and file layers. Selections: add/subtract, feather, invert, global
  selection mask.
- Colour: LCMS ICC management, OpenColorIO for EXR, HDR and scene-referred painting.
- GPU canvas (OpenGL / Direct3D 11) for rotation and zoom. PSD open and save. Python scripting.

**Moko** (Cubebrush / Marc Brunet; beta late 2026, full release planned late Nov / early Dec 2026, Windows and Mac
first, Linux "may follow"):
- Live on-canvas preview of a brush stroke once a brush and colour are picked; brush edits preview live too.
- Pencil, ink, standard brushes, bristle oils, thin oils, acrylics. Custom brushes from images, with pressure
  response, texture and scatter.
- **Natural Paint:** paint tracked on each bristle. The brush picks up colour, carries it, puts it down and runs
  dry. Palette knives push raised paint, and the light can be moved to show the surface.
- A pigment mixing mode (a compact mathematical model, GPU).
- Imports Photoshop `.abr` and Clip Studio `.sut` / `.sutg` brushes.
- Painting-first, but with photo editing in the same app. No subscription, no AI art tools.

**What neither has, and the Studio does:** a full raw developer and photo engine (Develop, Retouch, depth, relight,
subject masks, colour-managed screen and soft proof for prints), and it already runs on Linux. That is where we
beat them, besides matching the painting.

### 0.2 Her tablet: Huion HS64 on Linux (checked)

- Pen: battery-free EMR, **8192 pressure levels**, 5080 LPI, ≥233 reports per second, 160 x 102 mm, 4 press keys.
  Huion's page leaves tilt blank: plan for **no tilt** on her pen. Tilt is supported when a pen has it.
- Linux: the kernel's own `hid-uclogic` driver has supported the HS64 (USB 256c:006d) since mid-2019 (Linux 5.1
  stable and later), so **no Huion driver is needed** on any current distribution. Pressure reaches programs
  through libinput (Wayland and X11).
- Qt (what the Studio is built on) gives every program `QTabletEvent`: pressure 0..1, x/y tilt (-60..60 degrees),
  rotation, tangential pressure (airbrush wheel), eraser end. On Windows it reads Windows Ink and WinTab (Wacom),
  on Linux libinput/XInput2/Wayland tablet. Nothing extra to install.
- Express keys arrive as ordinary key presses (set in the desktop's tablet settings), so Paint maps keys, not
  "Huion buttons".
- **Build a "Tablet check" panel first** (P0): it draws pressure, tilt and speed live and says what the pen
  reports. If pressure does not reach Paint, it says why and what to do. That alone saves her an evening.

### 0.3 Licences: what we may use

The Studio is GPL-3.0. So:
- **Krita** is GPL-3.0: we may read it, port its algorithms and use its file-format knowledge, with credit in
  `THIRD_PARTY.md` and the file's docstring. We port ideas and maths, not the C++ wholesale; Python + NumPy needs its
  own shapes anyway.
- **libmypaint** (MyPaint's brush engine) is ISC: we may port it. MyPaint brush settings (`.myb`) are public
  domain by MyPaint's policy, so MyPaint brush packs can be read and shipped.
- **spectral.js** (Kubelka-Munk pigment mixing, Ronald van Wijnen) is MIT: we may port it. Krita has a draft
  port of the same thing.
- **Mixbox** (real-pigment mixing) is CC BY-NC: **not usable** (non-commercial clashes with GPL). We do our own
  Kubelka-Munk instead, and measure it against spectral.js's results.
- **PSD:** Adobe's specification licence (since 2006) only covers working with Adobe software. Krita and GIMP read
  and write PSD from reverse-engineered knowledge. We do the same through Krita's GPL code as reference, never
  Adobe's spec text. **Bill's call before we write PSD** (P5); OpenRaster (`.ora`) is the open layered format and
  comes first.
- `.abr` (Photoshop brushes) and `.sut` (Clip Studio, an SQLite file) readers: from Krita/GIMP's GPL readers and
  public notes. Tips only (the sampled images and basic spacing); their dynamics differ from ours.

### 0.4 Rules that make Paint good (and keep it Bill-proof)

1. **The pen comes first.** Latency from pen to pixel under 16 ms on a normal laptop; never drop a pen event;
   smooth curves between events (not straight segments); pressure curve per person.
2. **Never lose a painting.** Autosave every minute to beside-the-app storage (`studio/paths.py`, never C:\ or the
   user profile), crash recovery on start, unlimited undo by memory budget, history kept on disk.
3. **Every brush and method says what it is best for and weak at** (plan 23.1).
4. **Low-end machines matter.** Her PC may be modest. Everything has a CPU path that works on 2 cores and 4 GB;
   the GPU path is a speed-up, never a requirement.
5. **Linux is first-class**, not a port: `start-studio.sh` can open straight into Paint; every test runs on the
   Linux test machine.
6. **No AI art.** Painters care. Nothing generates or "finishes" a painting. Studio helpers that only measure or
   select (a subject mask, depth for a reference) are offered as tools, off by default. **Bill's call** (0.6).
7. File names: a painting is the artist's own file (`NAME.ora`), saved where she chooses; exports follow
   `NAME_Studio.ext` and `free_target` as everywhere else.
8. Errors report themselves (`report_problem`); tests on synthetic strokes with known truth.

### 0.5 Architecture (decided here, checked in P0)

- **Canvas:** tiled (256 x 256), each layer a sparse dict of float32 RGBA tiles (premultiplied), so huge canvases
  and undo cost only what was touched. Undo stores the tiles a stroke changed.
- **Colour while painting:** three blend spaces, chosen per brush, said plainly:
  - *Classic* (perceptual, gamma-encoded, how Photoshop, Krita and Clip Studio mix: what painters expect);
  - *Light* (linear: glows and light mix like real light);
  - *Pigment* (Kubelka-Munk: blue + yellow = green, like paint).
- **Brush engine core** in NumPy: dab stamping with sub-pixel placement, spacing by distance and time, a dab cache
  per brush and size. Physics-heavy engines (bristles, watercolour) run on a small working region around the pen.
- **Speed gate (P0):** a benchmark draws a 2,000-dab stroke at 60 px with each engine. If the CPU path cannot keep
  under 16 ms per pen event on the Linux test machine, the core moves to OpenGL shaders through Qt (PySide6 has
  QOpenGLWidget), with NumPy kept as the fallback. No C extension: Bill cannot build one, and it would break his
  one-double-click install.
- **Display:** the canvas is shown through the Studio's colour-managed screen (`color/display.py`), so what she
  sees is what she prints, with soft proof.
- **Code:** `studio/engine/paint/` (no Qt: canvas, tiles, brushes, layers, files), `studio/app/paint/` (canvas
  widget, panels). CLI commands for scripted use and the MCP server, as for every tool (`docs/CLI.md`).

### 0.7 Research: papers that shape how Paint works (Bill, 2026-11-23: "no generative stuff")

Bill's four links, judged:
- **Birth of a Painting** (Jiang et al., arXiv 2511.13191, 2025): single- and dual-colour Bezier strokes drawn by a
  differentiable paint renderer, plus a smudge operator for blending and shading. **Use:** the stroke model
  (two-colour strokes, smudge as an operator) for P2's smudge and the live stroke preview. **Not used:** fitting
  strokes to an image and its texture-generation module (that is reconstruction/generation).
- **Quantum Brush** (Ferreira et al., arXiv 2509.01442, 2025): four open-source brushes whose strokes drive quantum
  algorithms. **Use, as a curiosity:** "Quantum" experimental brushes run on a classical simulator (P2, last).
  Nothing generative; Bill likes the unexpected.
- **Animated Chinese still-life paintings with global effects** (Deng & Akleman, arXiv 2312.05401, CC BY 4.0):
  moving light over a painting by compositing lit renderings. **Use:** P3's impasto light and P10's relight of a
  finished painting with the Studio's relight engine.
- **Loomis Painter** (arXiv 2511.17344): a video diffusion model that invents painting steps. **Generative: not
  used.**

Bill's second batch (21:20), judged so nobody checks them again:
- Parameterized Brushstroke Style Transfer (arXiv 2603.07776): neural style transfer with Bezier strokes. Not used
  (generative); the two-colour Bezier stroke idea is already taken from Birth of a Painting.
- Vectorized Region Based Brush Strokes (arXiv 2506.09969, CC BY-NC-ND): turns a photo into a painting sequence.
  Not used (it paints for you).
- IMPASTO, robotic oil painting (arXiv 2603.29315, CC BY 4.0): a robot arm with a learned canvas model. Not used;
  only its note that a stroke is start, length, bend, angle and **force** confirms pressure as a first-class input.
- Sketch & Paint (arXiv 2502.20119): invents a stroke order for a finished image. Not used; Paint records her real
  process instead (P9 timelapse).
- TIJER 2304449: the results sections are unfilled templates. Not used.

Found in the search (all simulation or measurement, none generative):
- **Watercolour:** Curtis et al., "Computer-Generated Watercolor" (SIGGRAPH 1997): shallow-water flow on a paper
  model, three layers, Kubelka-Munk compositing, edge darkening, granulation, glazing; the base for P3. Van
  Laerhoven & Van Reeth, "Real-time simulation of watery paint" (2005): the same effects interactively (wet-on-wet,
  dark edges, glazing). Sun et al., i3D 2018: GPU diffusion of mineral vs. vegetable pigments (Fick's law and
  Brownian motion) on Xuan paper, for ink and colour-ink painting. Chu & Tai, **MoXi** (SIGGRAPH 2005): ink
  dispersion in absorbent paper.
- **Thick paint:** Baxter et al., **IMPaSTo** (2004): simplified paint physics with Kubelka-Munk and live lighting
  of the paint surface, on the GPU; the base for impasto. Chen et al., **Wetbrush** (SIGGRAPH Asia 2015): bristles
  plus paint as particles near the brush and a density field away from it; the reference for P3's bristle engine
  (we keep its ideas in 2D for speed).
- **Pigment mixing:** Sochorová & Jamriška, "Practical Pigment Mixing for Digital Painting" (SIGGRAPH Asia 2021):
  Kubelka-Munk mixing while staying RGB-in / RGB-out. Its code (Mixbox) is non-commercial, so we build our own
  RGB-in/RGB-out Kubelka-Munk (spectral.js's single-constant model, MIT) and compare against the paper's figures.
  Lu et al., **RealPigment** (Princeton): layering learned from a physical colour chart the artist paints.
- **Brushes from her own paint:** Lu et al., **RealBrush** (SIGGRAPH 2013): new strokes made from scans of the
  artist's real strokes, smears and overlaps, by patch synthesis (no neural network). **Use:** P3 "Scan your own
  brush": she paints a few strokes on paper, photographs them, and paints with that medium.
- **Line art fill:** Sýkora et al., **LazyBrush** (Eurographics 2009): colour scribbles fill hand-drawn line art
  even with gaps (an optimisation, built from what ink-and-paint artists asked for); P1's fill and P7 comics.
- **Smudge done better:** "Region-Aware Color Smudging" (arXiv 2405.02759): a study of how professionals and
  novices actually use smudge tools, then a smudge that respects regions. P2.
- **How the pen should feel:** Ng et al., "In the Blink of an Eye" (CHI 2014): commercial stylus latency was 65-120
  ms; Annett et al., "How low should we go?" (GI 2014): while inking, people notice delay from about 50 ms, judged
  against the pen and hand. **Target:** pen to pixel under 16 ms (one screen frame), never above 50 ms.
- **How artists draw:** Grimm, "Results of an observational study on sketching" (2011): how and why artists make
  the marks they do. PaintCopilot (arXiv 2605.20941) logs real stylus traces (big brushes early, small late);
  we use only the observation for defaults (brush size history, quick size keys), never its continuation model.

**Patents to keep clear of** (check again before P3): Adobe's procedural polygon watercolour (DiVerdi et al.,
US 8,917,282 and 8,917,283, active) and Adobe's erodible "stateful brush tip" (US 10,217,253). Our watercolour
follows the 1997 grid method (Curtis et al.) and Van Laerhoven, not polygons; our pencil tooth is a paper height
map, not an erodible tip mesh.

### 0.6 Bill's answers (2026-11-23, 21:34)

1. **Yes:** Paint is a sidebar section of the Studio, plus a `Start Paint` launcher (.bat and .sh) that opens straight
   into it.
2. **Yes:** no AI that paints. Subject masks and depth only as tools, off by default.
3. **Yes:** PSD read and write from Krita's reverse-engineered knowledge, after `.ora`.
4. Her sample painting and brushes: not known yet. Bill: **"include every brush type we can track down"**, and
   build the brushes on **studies of traditional brush strokes over the centuries** (section 0.8).

### 0.8 The Brush Atlas: brushes built from how painting was really done (Bill, 2026-11-23)

Every preset in Paint is grounded in a **real brush, a real medium and a real technique**, with a short note on
where it comes from in the history of painting. It is the brush library's spine and something neither Krita nor
Moko has: their brushes are named by feel, ours by what painters actually used.

**A brush = shape x hair x medium x technique.** Each is a separate, measurable layer in the engine:
- *Shapes* (from brush makers' references, e.g. Blick's shape guide): round, pointed round, flat, bright (short
  flat), filbert, angle, fan, rigger/liner, dagger/striper, cat's tongue, mop, mottler/spalter, hake, Chinese and
  Japanese brushes (lanhao, jianhao, sumi), quill, plus palette and painting knives.
- *Hair:* hog bristle (stiff, grabs and carries thick paint, energetic marks), sable (springy, holds a point, smooth
  glazes), squirrel and mop hairs (absorbent, big washes), badger and mongoose (soft blending), synthetics, mixed.
  Classical painters chose stiffness on purpose: stiff hog for sculpting thick paint and alla prima, soft hair for
  blending, glazing and clean edges.
- *Media:* oil, egg tempera, fresco, encaustic, watercolour, gouache, acrylic, ink (Western and East Asian),
  pastel, charcoal, graphite, silverpoint, conte.
- *Techniques:* glazing, scumbling, impasto, alla prima, sfumato, dry brush, wet-in-wet, tempera hatching,
  pointillism, the Impressionist *tache*, stippling, sgraffito, and East Asian texture strokes (*cun*).

**History that changes how brushes behave** (facts the presets follow):
- Before the mid-19th century artists' brushes were mostly round. The metal ferrule could be flattened, which made
  flats, brights and filberts possible; the Impressionists used flat brushes for the *tache*, a broad, flat, even
  stroke. The 1841 collapsible paint tube made outdoor oil sketching easy. So an "1860s plein air" set offers flats
  and filberts with fast, loaded strokes; a "Renaissance" set offers rounds, quills and glazes.
- Chinese painters codified *cun* (texture strokes) into many types, including 25 basic ones, for trees, rocks,
  raindrops, mountains and more. Each named *cun* becomes a preset with its ink load and paper behaviour.

**Measured, not guessed.** Art historians and image scientists have measured real brushwork:
- Li, Yao, Hendriks & Wang (IEEE PAMI 2012) extracted van Gogh's brushstrokes automatically and found them strongly
  rhythmic: regularly shaped strokes tightly arranged, with traits that changed across his periods. Earlier work
  (Johnson et al., IEEE Signal Processing 2008, on 101 scans from the Van Gogh and Kroller-Muller museums) measured
  each stroke's curvature, orientation and size, and their averages and spread, to model an artist's brushwork.
- Conservation scans measure paint relief: 3D topography of Rembrandt and Van Gogh surfaces (TU Delft), RTI and
  photogrammetry of Rembrandt's *Man with a Sheet of Music* (National Gallery of Art, 2025), roughness studies of
  brushstroke surfaces.
- **How we use it:** a "brushwork meter" in the test kit measures strokes made with our presets (length, width,
  curvature, orientation spread, rhythm/spacing, relief height) and compares them with the published measurements
  and with public-domain museum scans (open-access collections, CC0). A preset is tuned until its strokes measure
  like the real ones. Measurement only, never a model that paints.
- The impasto height channel takes its range and edge shapes from the relief scans, so a knife ridge or a hog
  bristle furrow looks right under a moving light.

**Era and technique checklist** (Bill's links 2026-11-23: gordonbruceart.com "Brushstrokes of History" and
tresejudd.com "The Evolution of Brushstrokes". Both are uncited blog posts, and one has illustrations labelled "AI
rendered" and doubtful claims (e.g. Egyptians using no brushes). So they are a **checklist of what to cover**; each
item is checked against museum and conservation sources before its preset is tuned):
- Prehistoric: fingers, twigs, reeds, blown pigment -> finger, reed and spray-mouth tools.
- Egypt: fresco on wet plaster, plant-fibre brushes and reed pens.
- Greece: encaustic (pigment in hot beeswax, smooth transitions, built texture) -> a wax medium that cools as you
  paint and can be re-melted with a "heat" tool.
- Byzantine/medieval: egg tempera on panel, fine hatching, gold leaf -> tempera hatching brush, gold-leaf layer that
  catches the moving light (P3 lighting).
- Renaissance: buon fresco (paint only while the day's plaster is wet: a "fresco day" mode where only today's patch
  takes paint), sfumato (thin layered glazes, hazy edges).
- Baroque: visible, textured strokes; thick fluid strokes and bold colour (Rubens); strong light and dark.
- 19th-century academic (Bouguereau): thin layers, no visible brushmarks, edges sharp at key features and soft where
  forms turn into shadow -> a dedicated **edge tool** (sharpen/lose an edge along a stroke), useful to everyone.
- Impressionism: broken colour placed side by side instead of mixed on the palette; the flat *tache*.
- Modern: any object as a brush (Picasso) -> stamp tips from any photo; Pollock's drip and fling -> a drip tool where
  paint leaves the brush on a trajectory and lands with splatter.

**Every brush type we can track down** (licence-checked packs to ship or import):
- MyPaint brush packs: raw brush settings are public domain by MyPaint's policy.
- David Revoy's Krita bundles 2023-01 and 2025-01: CC0 (his 2021 and Krita 4 Extras packs are CC BY 4.0: shippable
  with credit).
- Krita's shipped gbr/gih tips come from David Revoy's Chaos and Evolutions set and Ramon Miranda's Gimp Paint
  Studio; licences checked file by file before shipping.
- GIMP brushes (GPL), and import of her own `.abr`, `.sut`, `.kpp`, `.myb`, `.gbr`/`.gih`.
- Our own Atlas presets from the shapes x hair x media x techniques above (target: 300+ by the end of P3).

### 0.9 Bill's research notes judged (2026-11-23, 22:00-23:12; three pasted surveys, partly from Gemini)

Bill: "a lot of this could be BS from gemini ... let me know if anything is worthwhile." The papers are real; the
hype was in the promises ("zero latency", "120 FPS"). Verdicts, so nobody checks them again:

- **In, P1-P2:** 1-euro filter as the "Speed-adaptive" smoothing mode (**built**, smoothing.py); Oklab as a blend space
  for airbrush, gradients and smudge (the Studio already has Oklab code); **branching undo** (fork a painting, compare,
  cherry-pick layers: cheap because undo already stores changed tiles); our own Kubelka-Munk (Mixbox stays out,
  CC BY-NC); coherence-enhancing diffusion (Weickert 1999) for a smudge that follows contours; Gabor noise (Lagae et al.
  2009) for directional texture brushes; starlet multi-scale frequency separation (the Studio already has starlet);
  paper tooth (Sousa & Buchanan 1999, Van Haevre) for pencil, charcoal and pastel.
- **In, later:** P3 Curtis 1997 watercolour, MoXi ink, IMPaSTo, Wetbrush ideas in 2D; P4 MLS (Schaefer 2006) and bounded
  biharmonic warps (Jacobson 2011), ARAP, Poisson / mean-value cloning, PatchMatch fill, and **keep a layer's original
  pixels plus its transform and resample once** (the real fix for repeated-transform blur, not "Drizzle"); P6 Euler
  spiral / clothoid curves for ink and rulers (Raph Levien's work); P7 LazyBrush flats and Vector Graphics Complexes
  (Dalstein 2014, shared edges); P10 sliced optimal transport in Oklab for palette transfer (Pitie 2005, Rabin 2011),
  2D Radiance Cascades light (GPU only), Frangi line extraction from sketchbook photos, Jakob-Hanika spectral
  upsampling to show a painting under daylight vs. tungsten (metamerism).
- **LPM, Lorentz Pigment Mixing** (Ivkovic et al., IntechOpen 2025, DOI 10.5772/acrt.20250065; code GPL-3.0,
  github.com/RatkoIV/LPM, one MATLAB/Octave file): a shaped curve between RGB channels, not physics, evaluated only by
  eye. **In as a cheap extra blend style**; our Kubelka-Munk stays the "mixes like paint" mode, and the brushwork meter
  decides which looks better.
- **Out:** pen-tip prediction / Kalman lead (**Bill, 22:14: "a nogo, that would piss me off"**: Paint draws only where
  the pen has been); "Drizzle" for transforms (wrong tool); a CAD constraint solver for perspective (overkill);
  EbSynth-style propagation (it paints for the artist); StrokeAggregator sketch cleanup and "assistive vision" only as
  optional tools, off by default, if Bill asks.
- **Native libraries (Bill, 23:12: "Why can't we include C libraries and rust libraries?"):** we can. Three ways that
  never make Bill build anything: packages already on PyPI as prebuilt wheels; our own wheels built by a free GitHub
  Actions job on every push (maturin for Rust, ctypes or cffi for C) and fetched by the installers; and a Python
  fallback for each, so a missing native file only makes Paint slower. Costs: a build job, two platforms to test, the
  MSI, licences (Apache-2.0, MIT, BSD, ISC, LGPL all mix with GPL-3). Worth it: libmypaint (C, ISC) for the MyPaint
  engine, kurbo (Rust) for curves, libigl (C++) for warps. Vello and Graphite would mean rebuilding the app around
  them: out. Rule: stay Python + GPU until the speed gate or a feature proves Python cannot keep up; libmypaint in P2
  is the likely first.

---

## P0. Ground work (first session)

- P0.1 **Tablet check** panel: live pressure / tilt / speed / eraser / keys, with a plain diagnosis.
- P0.2 Canvas widget: zoom, pan, rotate, mirror view, tablet + mouse input, event coalescing switched off (Qt
  compresses tablet events by default: turn `AA_CompressTabletEvents` off), timestamps kept.
- P0.3 Tile store and undo; the speed gate benchmark (0.5); decide CPU or GPU core. Write the numbers in Status.
- Tests: synthetic tablet events (pressure ramp) give the stroke widths the pressure curve says; undo restores
  bit-exact tiles; autosave + recovery round trip.

## P1. A canvas worth painting on

- Pixel brush engine: round and image tips, hardness, spacing, size/opacity/flow/hardness by pressure (and tilt,
  speed, rotation, random, fade, distance), each through an editable curve. Build-up (wash) vs. airbrush.
- Stroke smoothing: Basic, Weighted, Stabilizer (lag with catch-up) and Dynamic (drag and mass, as Krita).
  Plus a pulled-string mode (the pen drags the brush on a string).
- Eraser (pen's eraser end too), colour picker (Alt), fill (tolerance, gap closing for line art, fill by
  reference layer), gradient.
- Layers: add, delete, order, opacity, lock, alpha lock, hide, group, merge, the Photoshop/Krita blend modes.
- Colour: HSV wheel and triangle, wide-gamut picker, swatches, recent colours, foreground/background, value-only
  view.
- Files: OpenRaster `.ora` (layered, open, Krita/GIMP/MyPaint read it), PNG/TIFF/JPEG/WebP export, Studio
  colour profiles.
- Canvas-only mode (Tab), pop-up palette on right click (brushes + colours, as Krita), shortcuts, pen key mapping.
- Acceptance: she paints a sketch-to-finish piece without hitting a missing basic. Tests for every brush input.

## P2. Brushes that feel real

- Smudge / blend engine (Krita's Color Smudge: smearing, dulling, colour rate, overlay mode).
- **Pigment mixing:** our Kubelka-Munk (spectral.js ported, MIT), per brush and in the colour mixer.
- Texture/grain (paper texture under the stroke), dual brush, scatter, count, colour jitter.
- Spray, Chalk, Sketch (web lines), Hatching, Curve, Grid, Particle, Shape (filled shapes), Clone, Filter
  (paint a Studio filter), Deform (liquify by brush), Tangent Normal (paint normal maps: for the RPG Forge too).
- **MyPaint engine:** port libmypaint (ISC), read `.myb` packs.
- Brush editor with a **live preview stroke** (Moko's feature), brush tags and search, bundles in and out.
- Imports: `.abr` sampled tips, `.sut`/`.sutg` tips, Krita `.kpp` presets where they map, GIMP `.gbr`/`.gih`.
- Acceptance: a brush pack of 100+ good presets; each says what it is best for.

## P3. Natural media (where we beat Krita)

- **Bristle engine with paint load:** each bristle carries colour, picks up, deposits, runs dry (Moko's Natural
  Paint). Oils, thin oils, acrylic, gouache.
- **Impasto:** a height channel per paint layer; palette knife pushes it; a light you can move shows the surface,
  live (Moko). Exports with or without the relief.
- **Watercolour:** a wet layer that flows and dries (edge darkening, back-runs, granulation, lifting with a damp
  brush). Krita has no true watercolour; this is a clear win.
- Pencil and charcoal on paper texture with tooth that fills as you press.
- Acceptance: side-by-side pieces against Krita and Moko pictures; Bill and his friend judge.

## P4. Editing, selecting and transforming

- Selections: rectangle, ellipse, lasso, polygon, magic wand, colour range, from layer, feather, grow, shrink,
  invert, a paintable selection mask. Optional (0.6): **subject select** from the Studio's own models.
- Transform: free, perspective, warp, cage, mesh and liquify (Krita has all six), on layers and selections.
- Layer masks, clipping masks, filter and fill layers, file layers (a linked image), and **adjustment layers
  driven by the Studio's photo engine** (curves, colour grading, Natural curve, relight).
- Filters from the Studio (blur, sharpen, noise, Clean) applied to layers.

## P5. Files and colour

- PSD open and save with layers, masks, groups and blend modes (Bill's call, 0.3).
- Krita `.kra` open (it is a zip of OpenRaster-like layers), so she can bring her old work.
- Colour-managed painting in any ICC working space, CMYK soft proof for print (the Studio already does this),
  16-bit and float canvases, HDR / EXR.

## P6. Drawing aids

- Assistants: 1/2/3-point perspective, vanishing point, parallel rulers, ellipse and concentric ellipse, fisheye,
  spline; snapping with a strength slider.
- Symmetry: mirror X/Y, radial/mandala with N spokes; wrap-around (seamless tiles) for textures.
- Reference images panel (pin photos from the Library, colour pick from them, greyscale toggle), grid, guides.
- Colour tools: harmonies, gamut masks, palette from a photo, value check (greyscale preview), colour blindness
  preview.

## P7. Vector, text and comics

- Vector layers (SVG), shapes, pen tool, editable anchors; text tool with fonts and text on path.
- Comic panels (gutters), word bubbles, a page template, export for print with bleed.

## P8. Animation

- Timeline, onion skin, tweened opacity and position, FPS, playback, audio scrubbing, export to video (ffmpeg
  where present) and image sequences / sprite sheets (useful for the RPG Forge).

## P9. Working faster

- Workspaces and movable panels, timelapse recording of the painting, snapshots, history panel, scripting from the
  Studio's CLI and MCP (Claude can drive Paint), resource manager.
- GPU canvas if P0 did not already need it; very large canvases (20k px) stay smooth.

## P10. Photo meets paint (what only the Studio can do)

- Open any photo from the Library or Develop as a paint layer, and send a painting back to Develop.
- Photo to underpainting (value block-in, posterised colour masses) for painters who start from reference. A
  measuring tool, not an AI painter.
- Depth and light from the Studio for a reference (where light comes from, planes of the face).
- Print path: soft proof against her printer's profile, as Kent's prints showed matters.

---

## A. Audit after the first painter's test (2026-11-29): narrow it down

Bill, 2026-11-29: "Our first attempt was a shotgun blast, now we narrow it down into something more focused,
disciplined, and user friendly." And: "optimize brushes, one or two of each type, not 5 or 6 that feel the same."
**Section A is the next build and comes before the rest of P7-P10.** Nothing new is added to Paint until her
pen feels right and the window fits her screen.

Her report (0.1.20, Linux, KDE, 1920 x 1080, pen): the left panel does not retract; the window keeps dropping out
of full screen and the bar's buttons are unreadable; the right panel is cut off, cannot be resized and does not
scroll with the wheel; none of the brushes has opacity sensitivity, all are hard, laggy, and thirty of them feel
the same; imported brushes keep only their shape; no canvas size by hand; the colour wheel shrinks when clicked;
too much text; the sliders are too small a target for a pen. She paints in Krita with the canvas in the middle,
colour and brush presets on the left, layers on the right and the brush's size / opacity along the top.

The code was read through on 2026-11-29 (no window run, no pen: PySide6 is not in the checking shell). What is
**measured** and what is **read from the code** is said for each point; nothing here is confirmed on her PC.

### A.1 Why it lags (read from the code; the engine measured)

Measured 2026-11-29, 2 cores, `bench.run`, pen at 233 reports/s: 8 px wash median 2.5 ms, p95 3.8 ms per pen
event; 30 px 1.4 / 2.6; 60 px 1.2 / 2.1; 60 px build-up 0.9 / 1.5. So **the brush maths is not the main cause**.
The causes are around it:

1. **The speed gate asked the wrong question.** It passes at 16 ms per pen event (one screen frame), but her pen
   sends an event every 4.3 ms. Anything over 4.3 ms per event falls further behind the pen for as long as the
   stroke lasts. And `bench.py` times the dabs and `Document.composite` only: not the screen conversion, not Qt
   drawing the canvas, not the panel updates below. The gate has never measured what she feels.
2. **Every pen event repaints the whole canvas widget.** `PaintCanvas.refresh()` ends in `self.update()` with no
   rectangle, and `paintEvent` draws the whole painting scaled with smooth filtering (`SmoothPixmapTransform`
   whenever zoom is under 200 %). Zoomed out on a 3000 x 2000 painting that is six million pixels resampled on the
   CPU per repaint. Fix: `update(rect)` with the changed rectangle mapped to the screen; keep ready-made half,
   quarter and eighth size copies of the display picture and draw from the nearest one (only the changed
   rectangle of each is refreshed).
3. **Work is done per pen event instead of per frame.** `tabletEvent` paints the dabs, composites and converts
   for the screen inside the event. Fix: the event only queues the sample; one timer tick per screen frame takes
   every queued sample, paints them, composites the union rectangle once and repaints once. No event is dropped
   (rule 0.4.1 stays), the screen work is done 60 times a second instead of 233.
4. **Hovering repaints everything too.** `TabletMove` and `mouseMoveEvent` without a stroke call `self.update()`
   to move the brush outline: a full smooth repaint 233 times a second while the pen only hovers. Fix: repaint the
   old and new outline rectangles only.
5. **The Tablet check runs during every stroke, even when its tab is hidden.** `sample_seen` goes to
   `TabletCheck.seen`, which sets two labels (one rich text, laid out again each time) and a graph, plus
   `curve_box.update()`, per pen event. Fix: gather the numbers always, draw them at most 20 times a second and
   only while the tab is showing.
6. **Small brushes are the slowest per event.** The spacing floor is 0.5 px, so a fast 8 px pencil lays about 15
   dabs per event, each a separate trip through Python (`_curve` -> `dab_size` -> `_inputs` -> `_dab` -> `_stamp`,
   0.18 ms a dab). Fix for hard round tips under about 12 px (pencils, pens, liners): draw each piece of the curve
   as one shape (distance to the curve, width and opacity varying along it) instead of a row of dabs: one NumPy
   pass per event. Bigger and textured brushes keep dabs, with the per-dab inputs worked out for the whole event
   at once.
7. **Pen-up does panel work**: `_changed` rebuilds the History list, the recent-colour buttons and writes the
   settings after every stroke. Put it on a short timer so quick hatching is not held up between strokes.
8. Smaller: `dry_tick` runs 25 times a second with no watercolour on the painting (start the timer with the first
   wet stroke); the managed-screen path in `_to_screen` divides and multiplies by alpha for the whole rectangle
   (fine once it runs per frame).

**First thing to build: a latency meter**, so this stops being read from code. In the Tablet check: how old each
pen event is when its paint reaches the screen (event timestamp to end of `paintEvent`), the worst in the last
stroke, and how many events were waiting. Shown in ms, cyan (measured). The new gate: **95 % of pen events on
screen within 20 ms of leaving the pen and never more than 2 frames of queue, at 8, 30 and 100 px, on a
3000 x 2000 painting zoomed to fit, on her PC.** `bench.py` gains the screen conversion and the frame batching so
the gate can also be checked without a window.

If the meter still fails on her PC after 2 to 7: the GPU canvas (QOpenGLWidget showing the tiles as textures) is
next, moved up from P9. Numba / a C kernel stays Bill's call as before.

### A.2 Why the brushes feel hard and all alike (measured on the pack)

Counted from `pack.pack()` on 2026-11-29, 135 brushes: **only 39 change opacity with pressure and 20 change
flow** (59 either); 89 change size; 18 do nothing with pressure; **90 have hardness 0.7 or more**, 19 are soft
(0.3 or less); **none uses a picture tip** (45 use a paper grain, all five grains procedural); 84 of 135 are the
same "wash" mode. Nine pencils differ only in size and opacity, four technical pens only in width. Her words
fit the pack exactly: it was written by eye in one night and never tuned with a pen (its own header says so).

Whether her pen's pressure reaches Paint at all is **not known**: ask her to open the Tablet check tab and
press lightly, then hard, and say what it reports (or send a picture of it). If it says no pressure, that is a
separate fault and comes first.

Decision (Bill, 2026-11-29): **a starter set of one or two brushes per kind**, each plainly different from the
next, tuned with her. The full pack is not thrown away: it sits behind "Show the full pack" (off), so the Brush
Atlas (0.8) keeps growing without crowding the list. Proposed starter set, about 24:

- Pencil: one HB-like (size and opacity by pressure, fine grain), one soft 6B side-shading.
- Ink: one pressure pen (G nib), one even liner.
- Marker: one chisel (build-up).
- Paint: one round opaque (size + flow by pressure), one flat bristle, one soft round (hardness 0.2, opacity
  by pressure: the "soft brush" every painter reaches for first, missing from the top of the list today).
- Airbrush: one.
- Watercolour: one wash, one detail. Gouache (pigment): one.
- Dry media: one charcoal, one soft pastel, one chalk.
- Blend: one smudge, one blender.
- Texture: one spray, one leaves, one sponge **with a real picture tip**.
- East Asian ink: one.
- Erasers: hard, soft. Tools: shape, clone.

Rules for the starter set: every brush differs from every other in at least two of (tip or edge, what pressure
does, mode, texture); every paint and dry-media brush answers pressure in opacity or flow, not size alone; a
set of real scanned tips and grains (our own scans or CC0, listed in THIRD_PARTY.md) so texture is real, not
only procedural noise. Each one is tried by her before it is called done. The opening brush is the soft round.

The brush list itself: **a grid of stroke thumbnails** (`brushfile` already paints a preview stroke; cache one
per brush beside the app), name under each, the "best for / weak at" text as the tooltip. A row of favourites
and the last few brushes used on top.

Imports (her "textures did not import"): by design today, and the tooltip says so, but it reads as broken.
`imports.py` takes tips only: Photoshop .abr `samp` tips with no dynamics and no `patt` textures; Krita .kpp
size / opacity / flow flags without the sensor curves, the texture pattern or masked brushes, and a .kpp names
its tip file rather than carrying it, so a preset alone often arrives with a round tip. To do: .abr `desc`
section (spacing, size / opacity / flow by pressure, scatter, dual brush) and `patt` patterns as grains; .kpp
sensor curves and texture, tips looked up in a Krita **bundle** (.bundle is a zip: read whole bundles, which is
how Krita brushes are shared); after an import, say per brush what came across and what did not. Test on real
files from her (none have been tried: all import tests so far are synthetic).

### A.3 The window (read from the code)

1. **Dropping out of full screen: a fault already fixed once in Develop.** `app/main.py: FlexBar` exists because
   "on Linux a maximized or full-screen window whose minimum width grows past the screen is dropped back to a
   normal window" (0.1.3). Paint's bar (`page._toolbar`) is a plain row of 16 text buttons (padded 14 px each
   side: it is not `QFrame#topbar`, so it gets the wide padding), a checkbox, a box and two labels whose text
   changes: the zoom text grows with "rotated, mirrored" and the title gains "● " when the painting changes. With
   the 240 px sidebar and the 330 px panel the row is at its minimum on her 1920 screen (her picture shows the
   buttons squeezed to "S...e"), and every zoom or first stroke can change that minimum and drop the window again
   (the sum was not measured here: no window in the checking shell). Fix: icons with tooltips for
   the tools and view buttons, file actions in one File menu button, the bar built on `FlexBar` (or a scroll-free
   overflow), the two labels given fixed-width elided boxes (`ElideLabel`). A test: the Paint page's minimum
   width stays under 1280 whatever the title and zoom text say.
2. **The left sidebar cannot be folded**: `MainWindow` gives it `setFixedWidth(240)`, and Tab
   (`toggle_canvas_only`) hides Paint's own bar and panel but not the Studio sidebar. Fix: the sidebar folds to
   an icon strip (about 48 px) with a button and a key, for every workspace; in Paint it starts folded; Tab hides
   it too. `--paint` opens folded. (This is the "selector" Bill meant: Paint opens as a painter's window.)
3. **The right panel is one fixed 330 px column of ten tabs** (`self.side.setFixedWidth(330)`), each a long
   scroll. It cannot be resized by design; text wider than 330 px is cut (the import button's label, the form
   rows). Fix, the real one: **docks**. The Paint page becomes a `QMainWindow` inside the Studio with
   `QDockWidget` panels that can be dragged to either side, resized, folded, floated, and remembered
   (`saveState`), with two ready layouts: "Painter" (hers: colour and brush grid left, layers right, tool
   options along the top) and "Compact" (one side, for small screens). Panels are short enough not to scroll:
   Brush tab's contents split into Brushes (grid), Tool options (top bar: size, opacity, flow, hardness,
   smoothing), and Brush settings (the rest, opened when wanted). History, Keys, Tablet check, Reference and
   Aids open from a Window menu instead of living as tabs.
4. **Wheel on the panel**: not explained by reading. `_WheelGuard` scrolls the panel when the wheel is over an
   unfocused slider or box, but (a) the brush list takes the wheel for itself over its 230 px; (b) the guard
   rounds small steps to nothing and still swallows them, which loses the fine steps high-resolution wheels and
   touchpads send on Linux; (c) a pen has no wheel, so with a pen the only way is the thin scroll bar. Fix: add
   up fractions in the guard; pen and touch drag-scroll on panels (`QScroller`); and 3 above so panels need no
   scrolling. Ask her where the pointer was.
5. **Sliders**: plain `QSlider` with a 14 px handle and a 4 px groove (`theme.py`). Fix: one Paint slider widget
   as Krita's and Photoshop's: a bar 26 px high with its name and number inside it, press anywhere and it jumps
   there and follows, drag sideways anywhere, Shift for fine steps, double-click to type a number, non-linear
   for Size (half the bar is 1 to 100 px). Used for size, opacity, flow, hardness, spacing and every layer
   slider. Also on the canvas: Shift + drag changes the size, as in Krita.
6. **The colour wheel shrinking**: the picker has only a minimum size (220) in a column whose labels appear and
   grow when a colour is picked (`gamut_lbl`, the recent-colours row filling on the first stroke, harmonies), so
   the layout hands it less room. Fix: a fixed square that follows the dock's width, the changing labels given
   reserved height. Also draw the picker handles larger for a pen.
7. **No canvas size by hand**: `new()` asks two list questions in a row (six fixed sizes, then the colour space
   with a "best for" sentence per line). Fix: one New painting box: width, height, unit (px, mm, in), dpi,
   presets, portrait / landscape, paper colour or see-through; colour space under "More" (sRGB unless changed).
   Layer > canvas size and image size (crop / resample) do not exist yet either: add both.
8. **Too much text**: about 30 always-on notes in the panels (`_note(`), from rule 0.4.3. **Change of rule for
   Paint: "best for / weak at" lives in tooltips and in a Hints switch (Help menu, off by default in the Painter
   layout, on in Compact)**; the status line shows one line for the tool in hand. Rule 23.1 is kept (every method
   still says it), it just stops being read aloud. Bill to confirm.
9. Smaller things seen on the way: the brush outline shows the full size, not the size at the present pressure
   (fine, as Krita); no on-canvas colour history ring on the pop-up palette; the pop-up palette is the place for
   her ten favourite brushes.

### A.4 Order (each step ends with her trying it)

- **A-1 Fits and measures** (one session): bar on FlexBar with icons and fixed labels; sidebar folds; Tab hides
  everything; the latency meter; Tablet check throttled; New painting box with free size. Sent to her with three
  questions: does it stay full screen, what does the Tablet check say about pressure, what does the meter read.
- **A-2 Keeps up with the pen**: per-frame batching, `update(rect)`, reduced-size display copies, hover
  outline, pen-up work on a timer, thin-line shapes. Gate from A.1 on her PC.
- **A-3 Starter brushes**: the set above, real tips and grains, the thumbnail grid, favourites; the full pack
  behind a switch. She tries each.
- **A-4 Painter's layout**: docks, the two layouts, the Paint slider, the picker fix, Hints switch.
- **A-5 Imports that carry texture**: .abr `desc` / `patt`, Krita bundles, the per-brush report; on her files.
- Then back to the Order below.

Honest scope: Krita is free, runs on her PC and has twenty years in it. Section A does not beat it; it makes
Paint usable. What can be ours and not Krita's stays as planned: pigment mixing, the watercolour and bristle
models (P3) and the photo side (P10).

## B. What the loved painting programs do, and what Paint takes from each (2026-11-30)

Bill, 2026-11-30: research the best digital painting software, not just Krita, and take refinements from it;
make every panel detachable and movable with support for several monitors, and add a full-screen canvas mode.
His painter (second report, 0.1.21): narrowed side panels cut their contents off; "one important thing in art
software is a workspace you can rearrange"; she names Paint Tool SAI as the simple program done well.

Read for this: Clip Studio Paint's manual (Interface: Palettes, Command Bar, Quick Access, Register workspace;
Adjusting pen pressure), Rebelle 8's manual (Menu Bar, Brushes panel, Oil & Acrylic properties, Mixing Palette,
Tablet preferences), PaintTool SAI's help (common brush parameters, Water Color tool), Krita's manual (workspaces,
pop-up palette, "coming from SAI"), reviews, and artists' threads (Krita Artists, Tapas). Not read: Bill's PDF (it
did not arrive), Procreate's handbook, Photoshop, video tutorials. Nothing below was tried in the programs
themselves.

### B.1 What each is loved for

- **SAI**: speed first (no lag, large canvases stay quick), few tools, and a brush that mixes with the paint under
  it as you paint. Its brush has three plain sliders for that: Blending (how much canvas colour enters the
  stroke), Dilution (thinned with water, more see-through), Persistence (how far the picked-up colour trails),
  plus Keep Opacity. Pressure is three tick boxes: density, size, blend. The stabilizer and a hotkey are kept
  **per brush** (Krita's own page lists both as things SAI has and Krita lacks, with a mixing panel). People
  forgive SAI no text, no perspective, no CMYK.
- **Clip Studio Paint**: made for drawing, not photos. Palettes dock left, right and below, float, stack as tabs,
  fold to a strip of icons that open as pop-ups, lock in place, and pin to the edge of a second monitor; Tab
  hides them all. A workspace (palette layout, shortcuts, command bar) is registered under a name and switched
  from the Window menu. The command bar and a Quick Access palette hold any tool, command, saved action or
  colour as buttons, in sets. The tool property palette shows only the settings the artist chose to show. A pen
  pressure wizard runs on first start: draw, it fits itself, then "Stronger" / "Lighter" and a graph. Artists'
  words: the interface fits the workflow instead of the other way round; minimal sliders; brushes that use both
  colours; a watercolour edge.
- **Rebelle**: the real-media leader (Windows and macOS only). Every panel has its own key; Tab is "tablet mode"
  (panels hidden); Lock Panels; import / export / reset layout; greyscale on G; stay on top; full screen. An oil
  brush shows three sliders (Size, Loading, Oiliness), the rest hidden until asked for. Its modes sit on the
  number keys: Paint, Paint & Mix, Paint & Blend, Blend, Erase; in the two middle ones a light touch mixes or
  blends and a firm one paints. Dirty Brush keeps what the brush last touched. Brush list: picture, stroke, or
  name; groups; Favourites are independent copies; the last 20 brushes of the painting. A Mixing Palette panel to
  mix colours before they go on the canvas. Pen: position smoothing and pressure smoothing are separate, plus
  soft-to-firm and a curve. Its undo stops at 30 steps (ours does not).
- **Krita**: dockers in any arrangement saved as workspaces; the pop-up palette (brushes of one tag, colours,
  zoom, mirror, canvas-only); canvas-only settings choose what stays and keep their own docker arrangement.
- **Procreate**: almost nothing on screen but the painting; pinned brushes and a few saved size / opacity
  settings; the price is that features are hard to find.

### B.2 Refinements for Paint, in order

1. **Docks, done properly (replaces the two fixed sides):** panels dock left, right and below, float, stack as
   tabs, fold to an icon strip with pop-ups, and can sit on a second monitor; Lock panels; a Window menu with
   every panel and its key; named workspaces (panel layout, keys, the bar) with "Painter", "Compact" and
   "Reset"; import / export. **Each panel's least width comes from its contents, and contents reflow** (rows
   wrap, labels elide, sliders shrink): nothing is ever cut off. This is her top fault and Bill's promise.
2. **Canvas-only that remembers:** Tab hides everything; a setting says what stays (for example the colour
   panel, floating); that arrangement is kept apart from the normal one; one "Focus" key does Tab and full
   screen together.
3. **Blending in the main brushes (the reason SAI and Clip Studio are loved):** every paint brush gets Blending,
   Dilution and Persistence beside Size and Opacity, and the five modes on keys 1-5 with a light touch blending
   and a firm one painting. The engine has the parts (smudge length, colour rate, pigment mixing); this is
   wiring and tuning, with her.
4. **Few sliders, chosen by the painter:** tool options show three or four; "more" lists the rest and ticks say
   which stay.
5. **Per brush:** smoothing kept with the brush, and a key of its own.
6. **A bar she can change, and a quick set:** any tool, command, brush or colour as a button; sets.
7. **Brush list:** favourites as independent copies, a recent row, picture / stroke / name as she likes.
8. **Pen setup:** offered at first start; "Stronger" / "Lighter" buttons after the measuring; pressure smoothing
   apart from line smoothing.
9. **A mixing palette panel:** a scratch area using our pigment mixing (Rebelle and SAI have one, Krita does not).
10. **Right click picks a colour** as an option beside the pop-up palette (the SAI habit).
11. Later: a second colour in brushes, a watercolour edge, stay on top, view at print size.

What stays ours: pigment mixing, the watercolour and bristle models, and the photo side, on Linux, where Rebelle
does not run.

## Order (M)

**First: section A (2026-11-29), then B.2 from its item 1 (2026-11-30).** Then:
P0 → P1 → P2 (smudge, pigment, MyPaint first) → P3 → P4 → P5 → P6 → P10 → P7 → P8 → P9. P0 and P1 are the
first one or two sessions; each later part is one to three sessions. Every session: tests, a `NEXT_UPDATE.md`
line for each part, a Status note here.

## Status

- 2026-11-23: plan written, Bill's papers judged and a paper search (0.7), Bill's answers in (0.6), the Brush Atlas
  added (0.8). Nothing built yet. Next: P0.
- 2026-11-23 night (session with Bill; he asked to keep tests small and cheap until the whole app is built): **P0 built
  and most of P1.** Engine `studio/engine/paint/` (no Qt): `tiles.py` (256 px float32 premultiplied tiles, layers,
  document, seven blend modes), `undo.py` (changed tiles, bit-exact; layer changes as snapshots; memory budget),
  `curves.py` (monotone pressure curves, presets), `smoothing.py` (none, Basic, Weighted, Stabilizer, Dynamic, Pulled
  string, Speed-adaptive 1-euro; no prediction), `brush.py` (round / elliptical / image tips with sub-pixel dabs on
  quadratic curves through the samples, spacing, size / opacity / flow by pressure, speed, tilt, random, fade; wash,
  build-up, airbrush; eraser; alpha lock; locked layers; eight presets with best for / weak at), `colour.py`, `ora.py`
  (OpenRaster save / open, atomic), `autosave.py` (`paint/recovery` beside the app, `STUDIO_PAINT_DIR`), `tablet.py`
  (pen statistics and the plain-words diagnosis), `bench.py`. Window `studio/app/paint/`: `canvas.py` (zoom around the
  pointer, pan, rotate, mirror, value view, pen + mouse, eraser end, Alt pick, brush outline), `tabletcheck.py`,
  `widgets.py` (HSV wheel, curve box), `page.py` (Brush / Colour / Layers / Tablet check, files, export as
  NAME_Studio via `free_target`, autosave and recovery offer, Tab canvas-only, shortcuts). `main.py`: the Paint row,
  `AA_CompressTabletEvents` off, `--paint`. Launchers: `Start Paint.bat` (CRLF), `start-paint.sh` (LF), and
  `start-studio.sh` now passes options through.
- **Speed gate (0.5), measured** on the Linux test VM (2 cores of an i7-12800H, NumPy), a fast circular stroke at 233
  reports/s and 2,000 px/s, pressure varying, each event timed with its screen composite: 60 px wash 4,451 dabs,
  median 5.5 ms, p95 12.6 ms, max 16.6 ms (passes); 60 px build-up median 4.1, p95 10.5, max 29.2 (passes); 200 px wash
  median 5.5, p95 16.8, max 63.3 (just over). **Decision: CPU core** (it passes at painting sizes on 2 cores); the GPU
  path (QOpenGLWidget) is kept for big brushes and the display, P9 or sooner if her PC is slower. Not yet measured: pen
  to pixel on a real screen, her PC.
- Tests (quick, synthetic): `tests/test_paint_engine.py` (11: pressure ramp widths follow the curve, wash cap vs.
  build-up, undo bit-exact, layer undo, eraser / alpha lock / locked, picker, .ora round trip, autosave + recovery,
  smoothing, tablet diagnosis, presets), `tests/test_paint_page.py` (4), `test_linux_scripts` covers start-paint.sh.
  All pass on the Linux copy. Not run on Windows; no real pen tested yet (her HS64, Bill's tablet).
- 2026-11-24, just after midnight (Bill: "Continue building"): `fill.py` (fill by tolerance from the picture, the
  layer or a reference layer; gap closing by dilating the lines, finding the region, growing back through similar
  pixels; grow under lines; linear / radial gradients to the second colour or to see-through), blend spaces in
  `colour.py` (Classic, Light, Oklab; `over()` used by the brush, `mix()` by gradients), `brush.load_tip` (any picture
  as a tip), the Fill and Gradient tools and Fill tab, blend space and "Tip from a picture" in the Brush tab, the
  right-click / barrel-button pop-up palette, and the canvas through `color/display.py` (sRGB -> linear ProPhoto ->
  the monitor's profile, soft proof included; unmanaged screens shown as sRGB). Tests: 19 quick ones pass (fill with
  and without gap closing on a broken ring, gradient ends, Oklab vs. Classic, Light vs. Classic, image tip, the tools
  in the window).
- 2026-11-24 00:16 (Bill: "build the next part"): **branching undo** (0.9). `undo.py` is now a tree: undo moves to the
  parent, redo follows the branch last used, painting after an undo adds a branch, `jump()` goes to any step (undo up
  to the shared step, redo down). Memory budget: branches away from the current path go first (oldest first), then
  the oldest steps; the last step can always be undone. The History tab lists the tree (↳ marks a branch, the current
  step in cyan, other branches dimmed); a click jumps. Test: two ideas kept on two branches, bit-exact jumps, trimming.
- 2026-11-24 night, from 00:25 (Bill: groups, then the rest of P1, then P2): **layer groups** (`tiles.py`: the list
  stays flat and bottom first; each layer names its group in `parent`, a group sits directly above its contents;
  pass-through and isolated groups with opacity and mode; hidden / locked groups act on what is inside;
  `paint_layer()` passes a stroke on a selected group to its top layer; move up / down goes into open groups and out
  at the edges, closed groups are stepped over; group, ungroup, merge a group into one layer, delete with contents;
  `check()` repairs a broken tree), groups in .ora both ways (nested `<stack>`, `isolation`, our own
  `studio-pass-through` so a faded pass-through group survives), the Layers panel as a tree. **The rest of P1:** the
  triangle picker and the wide-gamut OKLCH picker (sRGB and Display P3 edges drawn; past sRGB the chroma is lowered at
  the same lightness and hue, since the canvas is sRGB), swatch sets (`swatches.py`: .gpl both ways, Krita .kpl read,
  three built-in sets, palette from the painting by k-means in Oklab), the Keys tab and `keymap.py` (every action, two
  keys each, tablet keys arrive as ordinary keys, a key given to a new action is taken from the old one and said),
  `export.py` (PNG / TIFF / JPEG / **WebP**, ICC profile in every export, sRGB / Display P3 / Adobe RGB / ProPhoto,
  16-bit PNG and TIFF, the Studio's mark so `free_target` replaces only our own files; `.webp` added to
  `is_own_export`), **16-bit layers in .ora** (`Document.bits`, our own small PNG codec since Pillow reads 16-bit
  colour PNGs as 8-bit; recovery copies always 16-bit; MyPaint and Krita read 16-bit layers, GIMP unknown), the **LPM**
  blend style (`colour.lpm_filter` ported from the GPL-3 MATLAB code, `lpm_mix`; finding: the published code is an
  image filter whose transitions never reach the end colours, so it acts only in the middle of a mix, scaled by
  colour difference, lightness kept; the effect is small, about 1 %), and **side by side** of two branches
  (`UndoStack.picture_at`, `other_tip`; History tab button and right-click). Tests: 32 quick ones pass
  (tests/test_paint_engine.py 22, tests/test_paint_page.py 10).
- Same night, **P2 begun:** **smudge** (mode "smudge" in `brush.py`: smear carries a patch of pixels, dull one averaged
  colour; smudge length, colour rate, read this layer or every layer; presets Smudge (smear), Blender (dull), Oil
  (loaded brush); speed gate passes, p95 8-14 ms at 60 px). **Pigment mixing** (`colour.pigment_mix`, blend style
  "pigment", data `spectral_data.py` from spectral.js, MIT): blue + yellow at half = #3d933e as spectral.js; fast path
  (one brush colour cached, each distinct canvas colour once, each (colour, amount in 1/2048) pair once; a first
  version rounded the K/S weight and lost light touches of strong dark pigments, found by the test against the exact
  path and fixed); preset Gouache (pigment). **Speed: pigment fails the gate** at 30-60 px on detailed areas (p95 30-50
  ms per pen event on 2 cores, 12-17 ms on empty canvas); NumPy's per-call overhead on small dab pieces is the limit.
  Numba measured as the native path: 7x faster than the NumPy worst case but about 200 MB to install; Bill to decide
  (asked). **The MyPaint engine** (`mypaint.py`, libmypaint ISC; settings table `mypaint_settings.json`): settings and
  input curves, .myb v3 read and written, stroke and dab maths as listed in its header; not yet: spectral paint mode
  (WGM), smudge buckets, gridmap, directional offsets, colorize, posterize, snap to pixel. `brush.make_stroke` picks
  the engine; "Load MyPaint brushes" in the Brush tab, kept in `paint/brushes`. Speed gate passes (p95 13-16 ms at
  60 px). Not yet tried on real MyPaint packs (none in the workspace). Tests: 39 quick ones pass.
- 2026-11-24, 02:50 (Bill: "build 1 and 2 together"): **the brush editor with a live preview stroke**
  (`app/paint/brusheditor.py`; `engine/paint/brushfile.py`: the preview is the real engine on a small strip, an S-curve
  from a light touch to full pressure and back, smudge brushes given colour bands and erasers paint to remove; brushes
  saved as JSON with tip / grain PNGs in `paint/brushes`, a saved brush replacing the preset of the same name at
  start; Save, Save as new brush, Back to how it came; Dynamics as a grid of targets by pen inputs with a curve per
  ticked box). **Texture** (`engine/paint/texture.py`): five procedural tileable paper grains plus any picture, fixed to
  the canvas, paper tooth by pressure (light touch: ridges only, full pressure: most valleys); dual tip (second round
  tip marks scattered in each dab); count with scatter; colour jitter in HSV per dab or per stroke. New presets:
  Charcoal (rough paper), Soft pastel, Dry brush (canvas), Spray, Leaves (colour jitter). Speed gate passes (p95 3-7 ms
  at 60 px). Tests: 43 quick ones pass (grain coverage by pressure and fixed to the paper, dual tip coverage, count,
  jitter per dab vs. per stroke, brush files, preview, the editor end to end).
- 2026-11-24, 03:00 (Bill: "build 3, 4 and 5"): **seven engines** as modes of the pixel brush (`brush.py`): spray
  (particles in the disc, denser in the middle), chalk (random dropout by pressure), sketch (lines to earlier points
  sampled from the whole stroke; the first version joined only the nearest points, so no web lines showed: found by
  the test and fixed), hatching (lines fixed to the canvas, thickness by pressure, cross-hatch above a pressure),
  shape (the outline filled at pen-up, 4x supersampled), clone (Ctrl+click source, aligned offset kept until a new
  source; this layer or every layer), tangent normal (from tilt, or the stroke direction at a set tilt). Picture-tip
  sets (`tips`, random per dab). **Imports** (`imports.py`): GIMP .gbr / .gih, Photoshop .abr v1-2 and v6-10 (samp
  section, raw and RLE, GIMP's layout), Krita .kpp (preset XML: engine, size, ratio, fade, spacing, opacity, flow,
  pressure flags), Clip Studio .sut / .sutg (tip PNGs found in the SQLite blobs; thumbnails skipped); checked on
  synthetic files only, no real files from those programs yet. **The pack** (`pack.py`): 122 brushes (said as 127 at first: a miscount, corrected 03:41) from the Brush
  Atlas in 15 categories, each with best for / weak at; not yet tuned with the brushwork meter. The brush list has a
  category filter and a search box. Tests: 47 quick ones pass (every engine with known geometry, every import format,
  every pack brush paints).
- 2026-11-24, 03:41 (Bill: "Continue with P3"): **watercolour** (`watercolour.py`, Curtis 1997 grid method, no
  polygons): water and suspended pigment at half resolution, settled pigment and paper at full; water evens out only
  inside the wet area; pigment drifts outwards in the edge band (dark edges) and away from fresh water (back-runs);
  settling grows as water thins, weighted to the paper's valleys and normalised per block (granulation moves pigment,
  never makes it); evaporation fastest at edges; a stroke lays its colour once (wash cap; the first version piled up
  pigment per dab and dried nearly black, found by the test); lifting carries most loosened pigment away. Shown as
  exp(-density) through Multiply (so Krita and GIMP see the same); a layer becomes a watercolour layer with its first
  wet stroke, other paint is refused there with a reason. Drying runs on the canvas timer, one step per tick, slowed
  when a big wash makes a step expensive; undo, layer changes and saving finish it; drying is recorded in the stroke's
  undo step (tiles noted once, "after" copied only when needed). Speed: a very large wash (1386 x 490 px) costs about
  73 ms a step on 2 cores, smaller washes far less. **Impasto**: thickness tiles per layer (`Layer.height`, undone with
  the stroke, saved in .ora as a 16-bit picture with `studio-height`), a stroke raises paint once with a rounded
  ridge, knives and smudges carry thickness, the eraser removes it; `Document.composite(light=...)` lights it
  (normals from the relief); Layers > Paint relief; exports with or without it. **Bristle engine** (mode
  "bristle"): per-bristle offsets, colour and paint left; splay with pressure; bristles across the stroke; pick-up
  in one batched mix per dab; all bristles gathered into one stamp per dab (p95 12 ms at 60 px; the first version
  took 60 ms). 13 new presets (135 in all); the brush editor's Media tab. Pencil and charcoal tooth was done in P2 (grain).
  Tests: 52 quick ones pass. Not yet: the side-by-side judging against Krita and Moko pictures (the acceptance test).
- 2026-11-24, 04:05 (Bill: "build the rest of it, all remaining items"): **P4** built in its core:
  `select.py` (canvas-sized soft mask; rect, ellipse, lasso, polygon, wand, colour range in Oklab; replace / add /
  subtract / intersect; grow, shrink, feather, invert, from layer), every stamp, fill and gradient clipped by
  `doc.selection`; `transform.py` (affine, homography, grid warp, liquify field) and `edit.TransformSession` (always
  from the original pixels, resampled once; commit is one undo step); `edit.py` (cut / copy / paste as a layer /
  delete / fill selection, filters on a layer inside the selection); layer masks (`Layer.mask`, undo keys
  ("m", tx, ty), painting on the mask through a grey proxy), clipping masks (`Layer.clip`), adjustment layers (kind
  "adjust", `adjust.py`: curves, levels, hue/sat in OKLCH, brightness/contrast, colour balance, B&W, invert,
  posterize); all in .ora as `studio-*` attributes. Window: the Select tab (tools, modes, edit, numeric free
  transform with live preview, filters), liquify as a canvas tool, the shade outside the selection, mask / clip /
  adjustment controls in Layers. **Not in P4 yet:** on-canvas transform handles (transform is numeric for now),
  perspective / warp / cage / mesh in the window (in the engine only), filter and fill layers, file layers,
  adjustment layers from the Studio's photo engine (our own adjustments instead), Clean as a filter, subject select.
- Same session, **P5 begun:** `psd.py` (open and save RGB 8-bit, open 16-bit; layers, names, opacity, visibility,
  blend modes, clipping, groups as section dividers, layer masks; raw and RLE; the flattened picture; a bug where
  `r.p += r.u(...)` lost the 4-byte length was found by the round-trip test and fixed), `kra.py` (open: maindoc.xml,
  paint and group layers, Krita's tiled LZF format, offsets; other layer kinds and masks left out and said;
  mergedimage.png as the fallback; checked on a synthetic .kra only). Open reads .ora / .psd / .kra; Save as writes
  .ora or .psd. A flaky bristle test (random bristle positions) was made deterministic. Tests: 60 quick ones pass.
- 2026-11-24, 11:39 (Bill: "finish P4 and build P5"): **P4 finished**: transforms with handles on the canvas
  (free: move / scale / rotate, perspective corners, warp 4 x 4 and mesh 8 x 8 grids, cage by mean-value coordinates
  on a coarse grid: `transform.mean_value_coords`, `cage_warp`, `TransformSession.cage` / `mesh`), Enter / Esc;
  filter layers (kind "filter": the filter applied to what lies below, worked out with a 32 px margin through
  `Document._backdrop` so parts match the whole; inside pass-through groups on the shown part only), fill layers
  (colour or gradient), file layers (a linked picture, cached, Reload; their pixels written into .ora / .psd for other
  programs); the Studio's Natural curve as an adjustment (`color/tone.apply_curve_rgb`, natural=True, in linear
  ProPhoto) and the Studio's Clean as a filter (`local/scanclean`); Subject select by SAM 2.1 (`select.subject`,
  the embedding kept per undo position). Not done from P4: relight as an adjustment (it needs the depth model; later
  with P10). **P5 built**: working colour spaces (`space.py`: sRGB, Display P3, Adobe RGB, ProPhoto, linear HDR;
  convert a painting as one undo step that also restores the space; pickers stay sRGB and the brush gets the working
  value, the OKLCH picker gives full wide-gamut values in wide spaces), the canvas shows every space through the
  display path, soft proof works on unprofiled screens too (any printer ICC, CMYK included, gamut mark), HDR view
  exposure; `exr.py` (write float uncompressed with the Studio's mark, read none / ZIP / ZIPS, half or float);
  exports convert from the working space, EXR as an export format; .psd keeps the ICC profile both ways
  (`space_from_icc`), reads ZIP and ZIP-with-prediction channels, opens .psb (8-byte lengths); linear paintings are
  written to .psd as sRGB. Known limits: .ora stores 8/16-bit so values above 1 are clipped there (export EXR to keep
  them); the Classic / Light / Pigment / LPM blend maths treat stored values as sRGB-encoded in every space (close in
  P3 / Adobe RGB, less so in ProPhoto and linear); EXR PIZ / DWA / tiled files are not read. Tests: 64 quick ones pass.
- **2026-11-24 (12:20), P6 built** (`engine/paint/aids.py`, the Aids and Reference tabs, colour tools in the Colour
  tab, the vision box on the bar): assistants as in Krita (ruler, parallel ruler, vanishing point, 1/2/3-point
  perspective with uprights and level lines, ellipse, concentric ellipses, fisheye through two horizon points, a
  four-point curve), placed by clicking points; the first 8 screen pixels of a stroke choose the assistant (and the
  vanishing point or upright) it already follows, then every pen sample is pulled onto it by the snapping strength;
  nothing is drawn ahead of the pen. Symmetry: mirror X, Y, both, radial and mandala with N spokes and a movable
  centre, seamless tile (wrap-around: a copy is drawn only while it is on the canvas); all copies are one undo step
  and turn the pen's tilt and rotation with them (`GuidedStroke`). Grid (size, show, snap) and guide lines (selection
  corners and assistant points snap to them). Reference pictures: a list, click to pick a colour, greyscale, pin a
  floating window on top (not saved in the painting). Colour: harmonies (complementary, analogous, triadic, split,
  tetradic, in OKLCH at the same lightness and chroma), gamut masks with rotation and a ring showing the open
  sectors (a picked colour outside is moved to the nearest open hue), palette from a photo
  (`swatches.from_image`), colour-blindness preview (Machado 2009 protan / deutan / tritan, and values only).
  Layer groups and alpha lock work as before under all of it (each copy paints the same target layer). Known limits:
  the pickers do not dim the masked hues themselves; the vision view works on sRGB values (in other working spaces it
  is approximate); assistants and guides are not saved in the .ora yet. Tests: the new quick ones pass (68 in all;
  the whole Paint set was not run again, as Bill asked).
- **Still to build:** **P7** (vector layers, text,
  comic panels and bubbles, print with bleed); **P8** (animation); **P9** (workspaces, timelapse, snapshots, Paint in
  the CLI / MCP, resource manager, GPU canvas and 20k canvases); **P10** (photo as a paint layer and back to Develop,
  photo to underpainting, depth and light from the Studio, relight); history on disk (P1); filter / deform brush
  engines, bundles and the brushwork meter (P2); the C pigment kernel (later, Bill's call). Order: P6 → P10 → P7 →
  P8 → P9.
- **Older list (kept for the record):** P5 colour-managed
  painting in any ICC working space, CMYK soft proof, float / HDR / EXR canvases, ZIP-compressed PSD layers and .psb;
  the P4 gaps listed above; **P6** (perspective and other assistants with snapping, symmetry and wrap-around,
  reference images, grid and guides, colour harmonies, gamut masks, colour-blindness preview); **P7** (vector layers,
  text, comic panels and bubbles, print with bleed); **P8** (animation: timeline, onion skin, tweening, video and
  sprite-sheet export); **P9** (workspaces, timelapse, snapshots, Paint in the CLI / MCP, resource manager, GPU canvas
  and 20k canvases); **P10** (photo as a paint layer and back to Develop, photo to underpainting, depth and light from
  the Studio, print soft proof); history on disk (P1); filter / deform brush engines, bundles and the brushwork meter
  (P2); the C pigment kernel (later, Bill's call). Order stays P5 rest → P6 → P10 → P7 → P8 → P9.
- **Not built yet (older list):** history kept on disk (P1); from P2: filter and deform engines, brush bundles, the brushwork meter
  to tune the pack; a native C pigment kernel (**Bill, 2026-11-24 01:38: leave pigment mixing as it is for now, write
  the C code later down the line**; Numba not used). Next: P4 (editing, selecting and transforming).
- **2026-11-29, first painter's test and audit** (Bill's friend, 0.1.20 on Linux): her report and what the code and a
  pack count show are in **section A**; Bill: narrow it down, one or two brushes of each kind. Nothing built in this
  session: A-1 (fits the screen, latency meter) is next. Measured here: the engine alone takes 1-4 ms per pen event
  on 2 cores, so the lag is in how the window is repainted (A.1), read from the code and not yet measured on a screen.
- **2026-11-29, 22:50 (Bill: a pressure indicator so anyone can tell pressure makes the trip):** the pressure bar
  on the canvas (`tablet.PressureWatch`, no Qt; `tabletcheck.PressureMeter`, bottom-left of the canvas, lets pen and
  mouse through, at most 30 redraws a second; cyan with a percentage and the stroke's hardest press, amber when the
  pen is seen but every press has the same value, grey for a mouse or nothing yet; a switch in the Tablet check tab,
  setting `paint_pressure_bar`). Tests written (engine 1, page 1); the engine one run and passes; **the page test and
  the window were not run** (no PySide6 in the checking shell): Bill to run and to try with a pen.
- **2026-11-29, 22:52 (Bill: hide the other brushes instead of deleting them; use the pressure reading to calibrate
  the pen in a setup menu, with the difference shown):** **the starter set** (`pack.STARTER`, 24 names, `is_extra`;
  the Brush tab's "Show the full pack" switch, setting `paint_full_pack`, off; Find a brush searches the whole pack;
  the painter's own, imported and MyPaint brushes always show; a new Soft round, opacity by pressure, added at the
  end of the pack so list places do not move). The 24 are picked from the existing pack and **not yet tuned** (A-3
  still stands, as does a real picture-tip sponge). **Pen setup** (`curves.pressure_range`, `curves.calibrated`;
  `tabletcheck.PenSetup`, opened from the Brush tab and the Tablet check tab): Measure my hand (5th and 98th
  percentile of a few light and hard strokes), Sensitivity firmer to softer, the test strokes redrawn with every
  change, bars for what the pen sends and what Paint uses, the curve still editable by hand; kept as
  `paint_pen_cal` and the existing `paint_pen_curve`. Tests written (engine 2, page 2); the engine ones run and
  pass; **the page tests and the window were not run** (no PySide6 in the checking shell).
- **2026-11-29, 22:56 (Bill: "fix all of what bothered her, especially the redrawing"):** built and **run in a
  window offscreen** this time (PySide6 6.12 put in /tmp of the checking shell): tests/test_paint_page.py 29 pass,
  tests/test_paint_engine.py 51 pass (the TIFF export test left out: no tifffile in that shell).
  **Redrawing (A.1 2-5, 7):** `PaintCanvas.refresh(rect)` updates only that rectangle on the screen and
  `paintEvent` draws only the part of the picture under the redrawn area; pen samples between two frames are
  queued and painted together (`_enqueue`, `_flush`, 8 ms timer; none dropped; press and release flush first); the
  brush outline redraws only its old and new place (`_move_cursor`); the Tablet check gathers always but draws at
  most 20 times a second and only when in view; pen-up panel work waits 250 ms (`_changed_panels`). **Measured**
  (offscreen, 2 cores, 3000 x 2000 at zoom 0.44): a full repaint 19.7 ms, which used to happen for every pen
  report; an 80 x 80 px partial repaint 0.25 ms; partial and full redraws differ by at most 1/255. The latency
  meter is in the Tablet check (`canvas.latency`: sample arriving to drawn; not the tablet, system or monitor).
  **Found on the way and fixed:** drags of selections, gradients, transform handles and liquify were only fed while
  a brush stroke was open, so with a real mouse or pen they did not follow (the tests fed `_feed` directly);
  now any press-to-release drag is fed (`_down`). A test used `gmask_cb` for the mask checkbox (`mask_cb`); the
  workspace count in test_app was 13 (14 with Paint).
  **Window (A.3 1, 2, 5, 6, 7, 8 and part of 3 and 4):** the bar is `widgets.ToolRow` (placed by hand, least width
  200 whatever the buttons and labels say, overflow into "⋯", fixed-width zoom and title labels, compact buttons);
  the Studio sidebar folds to icons (`MainWindow.set_sidebar_folded`, F9, button at its foot, remembered; folded on
  entering Paint and restored on leaving; Tab hides it: `hide_sidebar`); the panel is in a splitter (270 px least,
  width remembered) instead of a fixed 330; `widgets.PenSlider` for every Paint slider, numbers in the labels;
  the picker stack has a fixed height; `new()` takes any size up to 12000 px through one box (`_new_box`);
  Hints (`set_hints`, off by default, the notes that say what is stay shown, mode notes also as tooltips);
  the wheel guard carries fractions of a step.
  **Not done yet from section A:** thin-line shapes for small brushes (A.1 6); reduced-size copies for full
  repaints (pan and zoom still redraw everything, about 20 ms); docks and the two layouts (the panel is still ten
  tabs); pen drag-scroll and the brush list taking the wheel; a non-linear Size slider and Shift-drag size; brush
  thumbnails and the tuned starter set; imports with texture; canvas size / image size of an open painting.
  Nothing has been tried with a real pen or on her PC.
- **2026-11-29, 23:21 (Bill: "fix the still not done list"):** built and run offscreen (page tests 32, engine tests
  53 pass; TIFF export test left out as before). **Thin lines (A.1 6):** `Stroke._thin_ok` / `_thin_curve` /
  `_stamp_max` in `brush.py`: plain round wash brushes up to 16 px (no picture tip, grain, second tip, scatter,
  jitter, random input, thick paint; spacing up to 0.2, flow 0.5 or more and not changing) draw each piece of the
  curve as one shape, the strongest of (edge coverage x opacity) along it, in passes of 24 points. Measured, 2 cores:
  8 px wash 2.5 -> 0.25 ms per pen event; whole strokes 3 to 7 times faster. **The look changes a little:** the
  line is now the true anti-aliased width (a 6 px liner measures 6.0 px); the dab path saturated its soft edge, so
  the same brushes were 4 to 16 % heavier before. To be judged by a painter. **Pan and zoom:** drawn unfiltered while
  the view moves, filtered once 140 ms after it stops (`_view_moved`). **Two-sided layout:** `set_layout("painter" |
  "one")`, a second tab panel `left` in the splitter (Colour, Brush), `show_tab(name)`, "Two sides" on the bar,
  widths remembered; not free docks (no floating, no dragging a tab to the other side). **Brush pictures:**
  `brush_thumb`, painted by `brushfile.preview` one per timer tick for the brushes in view, kept as PNG in
  `paint/brush_thumbs` beside the app, painted again when a brush is edited. **Size of an open painting:**
  `engine/paint/resize.py` (`canvas_size` with an anchor, `image_size`; paint, thickness, masks, gradients, file
  layers), the undo step now keeps width and height, `PaintCanvas.resized`, the Size box. **Shift + drag** sets the
  brush size. **Still not done, and why:** imports that carry texture and settings (no real .abr / .kpp / bundle
  file has ever been tried: it needs her files, not another blind reader); the starter set tuned (needs her pen);
  a non-linear Size slider; pen drag-scroll in the panels; free docks.
- **2026-11-30 (her second report, 0.1.21; Bill: research the best painting programs):** narrowed panels cut
  their contents (the splitter's least width was set by hand at 270 px, not from the contents, and the contents do
  not reflow): not fixed yet. The research and the ordered refinements are in **section B**; B.2 item 1 (docks,
  workspaces, contents that reflow) is the next build. Nothing built in this session.
- 2026-11-30: section B.2 is written out as a phased build plan for Opus in `BUILD_PLAN_PAINT_WORKSPACE.md` (W1 to W7).
