# Photographic Studio By Bill: what changed, update by update

Newest first. Written by tools/whats_new.py from docs/NEXT_UPDATE.md each time Release.bat makes an update.

## 0.1.22 (2026-11-30)

- Fixed: the Studio could close by itself without warning on computers where it runs on Python 3.10 or 3.11, since the PySide6 6.12.0 update. At its next start the Studio puts in a version of PySide6 that does not have the fault.
- New: Paint's side panels can be made as narrow as about 190 pixels and nothing in them gets cut off: rows of buttons wrap onto a second line, long names end in "…" (hold the pointer over one to read it all), and the colour wheel grows and shrinks with the panel.
- Fixed: the colour wheel no longer gets squashed when recent colours fill in. A panel that grows taller scrolls instead.

## 0.1.21 (2026-11-29)

- New: Paint shows a small pressure bar in the corner of the canvas. It fills as you press the pen, so you can see at a glance that your tablet's pressure reaches Paint (amber: the pen is seen but its pressure is not arriving; grey: a mouse). Switch it off in the Tablet check tab.
- New: Paint > Pen setup (in the Brush tab and the Tablet check tab). Press "Measure my hand", draw a few light strokes and a few hard ones, and Paint fits itself to your lightest touch and hardest press. A Sensitivity slider (firmer to softer) redraws your own test strokes as you move it, and two bars show what the pen sends and what Paint uses.
- New: Paint's brush list now starts with a short set, one or two brushes of each kind, and a new Soft round brush. Nothing was removed: tick "Show the full pack" for every brush, and Find a brush searches all of them.
- Faster: Paint keeps up with the pen. Only the part of the canvas a stroke changes is redrawn, once per screen frame, instead of the whole canvas for every pen report; moving the pen above the tablet no longer redraws anything but the brush outline.
- Fixed: Paint no longer drops the window out of full screen or maximized on Linux. The bar's buttons fold into a "more" menu when there is no room, and are readable again.
- New: the sidebar folds to a strip of icons (the button at its foot, or F9). Paint opens with it folded, and Tab in Paint now hides it too, for a canvas-only view.
- New: Paint's side panel can be made wider or narrower by dragging its edge, and remembers its width.
- New: Paint's sliders are made for a pen: press anywhere on one and it jumps there and follows. Each shows its number.
- New: New painting asks for any width and height (or a ready size), the paper, and the colour space, in one box.
- Fixed: the colour wheel in Paint no longer shrinks when a colour is picked.
- New: Paint's "best for / weak at" notes are hidden until you press Hints on the bar; they are still in the tooltips.
- New: the Tablet check tab shows Paint's own delay from pen to screen in milliseconds.
- Fixed: in Paint, dragging a selection, a gradient, a transform handle or liquify with the mouse or pen now follows the drag.
- Fixed: scrolling the panels with a touchpad or a high-resolution wheel no longer stalls over sliders and boxes.
- Faster: pencils, pens and other small brushes in Paint are about ten times faster, and their edges are smoother.
- Faster: panning, zooming and turning the canvas in Paint.
- New: Paint's panels can sit on two sides, as painters are used to: colour and brushes on the left, layers and the rest on the right. "Two sides" on the bar switches between that and everything on the right.
- New: each brush in Paint's list shows a stroke painted with it.
- New: Paint > Size changes an open painting: more or less paper around the paint (canvas size) or the whole painting stretched (image size). Ctrl+Z brings it back.
- New: in Paint, Shift + drag sideways on the canvas changes the brush size.

## 0.1.20 (2026-11-24)

- New: Paint has drawing assistants: rulers, vanishing points, 1, 2 and 3-point perspective, ellipses, fisheye and a curve. Strokes snap to them, with a strength slider.
- New: Paint has symmetry: mirror left-right, top-bottom or both, radial and mandala with any number of spokes, and seamless tiles that wrap round the edges.
- New: Paint has a grid and guide lines, with snapping for selections and assistant points.
- New: Paint has a Reference tab: pin photos beside the canvas, click them to pick colours, see them in greys.
- New: Paint's Colour tab has colour harmonies, gamut masks you can turn, and a palette from any photo.
- New: Paint can show the painting as people with colour blindness see it.

## 0.1.19 (2026-11-24)

- New: Paint > Brush > Edit brush: every setting of a brush with a live preview stroke that repaints as you move a slider (tip, opacity and flow, which pen inputs drive size, opacity and flow with a curve for each, texture and colour). Save keeps it for next time; Save as new brush makes your own copy; Back to how it came undoes everything since the window opened.
- New: Paint brushes can have paper grain (cold-press, rough charcoal, fine, canvas weave, laid paper, or any picture): a light touch catches only the paper's ridges and pressing harder fills the valleys, and the grain stays put on the paper as you paint.
- New: Paint brushes can have a second tip that breaks up the dab (as Photoshop's Dual Brush), a count of dabs at each spot for sprays, and colour jitter in hue, saturation and value per dab or per stroke. New brushes use them: Charcoal (rough paper), Soft pastel, Dry brush (canvas), Spray and Leaves (colour jitter).
- New: Paint has seven new brush engines: Spray (particles), Chalk (crumbly dabs that fill with pressure), Sketch (web lines back to earlier parts of the stroke), Hatching (parallel ink lines, cross-hatched when you press hard), Shape (draw an outline and it fills), Clone (Ctrl+click where to copy from) and Tangent normal (paints normal maps for games from the pen's tilt).
- New: Paint imports other programs' brushes: Photoshop .abr, Clip Studio .sut and .sutg, Krita .kpp, and GIMP .gbr and .gih (Brush tab > Import brushes). The tips come across; most of the other programs' settings do not, so set the dynamics in Edit brush. Imported brushes are kept for next time.
- New: Paint comes with 135 brushes, each based on a real tool and medium and saying what it is best for and weak at: graphite grades 6H to 8B, silverpoint, dip pens and technical pens, hog and sable brushes, knives, fan, rigger and mop, watercolour and gouache, charcoal, pastel, conté and sanguine, airbrushes, blenders, texture brushes, East Asian ink brushes and texture strokes. The brush list has categories and a search box.
- New: Paint has real watercolour: on its own layer, washes flow and dry by themselves, with darker edges, blooms where water meets damp paint, pigment settling into the paper's grain, and lifting with a clean wet brush. New brushes: Wet wash, Wet round, Wet-in-wet bloom, Granulating wash, Lifting brush and Wet dry brush.
- New: Paint has thick paint (impasto): brushes can lay paint with thickness, knives and smudges push it into ridges, and Layers > Paint relief shows it under a light you can move. Exports can include the relief, and .ora files keep it.
- New: Paint has a bristle engine: every bristle carries its own paint, picks up colour from the canvas and runs dry, so strokes streak and break up like real oil, acrylic and gouache. New brushes: Oil bristle, Thin oil, Acrylic flat, Gouache bristle, Impasto bristle, Impasto round and Impasto palette knife.
- New: Paint > Select: rectangle, ellipse, lasso, polygon, magic wand and colour range, added, subtracted or intersected; grow, shrink, feather, invert and select from a layer. Brushes, fill, gradients, filters and transforms stay inside the selection. Cut, copy, paste (as a new layer), delete and fill.
- New: Paint transforms (move, scale, rotate, skew, flip) always work from the pixels kept at the start, so a layer moved ten times is as sharp as one moved once; and Liquify pushes paint around with a brush.
- New: Paint layers can have masks (paint on the mask: black hides, white shows), clipping to the layer below, and adjustment layers (curves, levels, hue/saturation, brightness/contrast, colour balance, black and white, invert, posterize) that change what is below without touching the paint. Filters: blur, sharpen, noise, motion blur and smooth. All kept in .ora files.
- New: Paint opens and saves Photoshop .psd files with their layers, groups, masks, clipping, opacity and blend modes, and opens Krita .kra paintings (layers and groups; anything it cannot bring across is said).
- New: Paint transforms have handles on the canvas: Free (drag inside to move, a corner to scale, outside to rotate), Perspective (drag the corners), Warp and Mesh (drag the grid), and Cage (place points around a shape, then drag them). Enter keeps it, Esc undoes it.
- New: Paint has filter layers (a blur or other filter on everything below, changeable later), fill layers (a colour you can change any time), file layers (a picture file linked as a layer, with Reload), the Studio's Natural curve as an adjustment layer, the Studio's Clean as a filter, and Subject select (click a figure or object and the Studio's SAM model outlines it).
- New: Paint paints in any working colour space: sRGB, Display P3, Adobe RGB, ProPhoto, or a linear floating-point HDR canvas with a view exposure control; convert a painting between them; and soft proof against any printer profile (CMYK included), with a mark on colours the paper cannot hold.
- New: Paint opens and exports OpenEXR (floating point, values above white kept, for 3D and games), opens Photoshop .psb and ZIP-compressed .psd files, and keeps the colour profile in .psd files both ways.

## 0.1.18 (2026-11-24)

- New: the README now describes Paint and how to start it.

## 0.1.17 (2026-11-24)

- New: Paint > History, with branching undo. Go back a few steps and paint something new, and the old steps are kept as a branch instead of being lost; click any step on any branch to go back to it, so two ideas can be kept and compared.
- New: Paint > Layers has groups. Select a layer and press Group; groups nest, open and close, have their own opacity and blend mode (Pass-through keeps every layer blending as before, the others treat the group as one picture), move in and out with the arrows, merge into one layer, and are kept in .ora files both ways (Krita, GIMP and MyPaint groups open as groups). Painting with a group selected goes to the top layer inside it; a locked group stops painting on everything in it.
- New: Paint > Colour has three pickers: the wheel and square, a triangle (as Krita and MyPaint), and a wide-gamut picker in OKLCH that draws where sRGB and Display P3 end, so you can see which colours the canvas can hold.
- New: Paint > Colour has swatch sets: add the painting colour, take a palette of the painting's main colours (dark to light), save sets (as .gpl, which Krita, GIMP, Inkscape and MyPaint read) and load .gpl or Krita .kpl sets. Comes with the Zorn palette, an earth palette and ten value steps.
- New: Paint > Keys: give any action a key, or a tablet key (set the tablet's driver to send a key, then press it here). Each action can have a keyboard key and a tablet key; giving a key to a new action takes it from the old one and says so. Saved beside the app.
- New: Paint exports WebP (smaller than JPEG and keeps see-through areas), and every export now carries a colour profile: sRGB, Display P3, Adobe RGB or ProPhoto, with 16-bit PNG and TIFF. Exports are marked as the Studio's, so exporting again replaces only the Studio's own earlier file.
- New: Paint can save layers in 16-bit (Layers > Save layers in 16-bit), so very soft glazes and slow fades keep every shade instead of falling into steps. MyPaint and Krita read these files. Crash-recovery copies are now always 16-bit.
- New: Paint has a fourth blend style, LPM (Lorentz Pigment Mixing, adapted from Ivkovic et al. 2025): blends between two different colours get a touch more saturation than Classic. The effect is small; it says so in the Brush tab.
- New: Paint > History > Side by side: where you are next to another branch (or any step: right-click it), without changing the painting; then stay, or go to the other.
- New: Paint has smudge brushes: Smudge (smear) pulls paint and shapes along like a finger in wet paint, Blender (dull) blends two colours into a soft mix, and Oil (loaded brush) paints while mixing with the wet paint under it. Smudge length, colour rate and "read every layer" are in the Brush tab.
- New: Paint mixes colours like real paint: the Pigment blend style (Kubelka-Munk over 38 wavelengths, ported from spectral.js) makes blue and yellow go green, and a new Gouache (pigment) brush uses it. For now it is slower than the other blend styles on big brushes over detailed areas.
- New: Paint reads MyPaint brushes (.myb) and paints them with a port of MyPaint's own brush engine, curves and all (Brush tab > Load MyPaint brushes). Loaded brushes are kept beside the app and come back next time. A few MyPaint features are not ported yet, so some brushes look a little different from MyPaint.

## 0.1.16 (2026-11-24)

- Fixed: scrolling down the Controls panel no longer moves the sliders and lists the pointer passes over. The mouse wheel now moves a slider only after you have clicked it.
- Fixed: photos opened in an earlier version, but never edited, kept that version's older look (for example brighter at ISO 50). Untouched photos now always use the newest rendering; photos you edited still keep theirs.
- Fixed: "Before (as shot)" now uses the same rendering version as the photo, so the before/after wipe shows only your edits.
- Fixed: Make it good now says plainly what it changed. It never changes brightness or colour, so on a clean, sharp, low-ISO photo it only adds gentle sharpening and the lens check.
- New: the preview is now colour-managed. The Studio sends the photo from its ProPhoto working space straight to your monitor's own colour profile, as Lightroom and Photoshop do, so a wide-gamut screen shows its full range and what you see matches what you print. A monitor without a profile is shown as Windows shows it, and the Studio tells you it needs calibrating.
- New: Tone > Curve colour. "Natural" (the default for new photos) keeps every colour's mix while contrast is added, so skin stays true and matches Lightroom and your prints; "Rich" is the old per-colour curve with more punch. Photos you already edited keep their look.
- New: soft proofing in Develop. Choose your printer and paper profile and the preview shows the print, with an option to mark in magenta the colours the paper cannot print.
- New: Save for web, a button next to Export and an option in the Export window: a 2048-pixel sRGB JPEG, sharpened for screens, at the smallest file size that still looks the same as the best-quality JPEG (checked on detail and colour). Saved as NAME_web_Studio.jpg.
- Changed: exports default to sRGB. Adobe RGB, ProPhoto RGB and Display P3 are still in the list for prints and archives.
- Fixed: scanned prints and film keep the Rich curve by default, and stacks the Studio made render exactly like the raws they came from.
- New: FITS files (astronomy cameras, Siril, PixInsight, DeepSkyStacker) open in the Studio, mono, colour or one-shot colour raws. Linear astro data opens dark: raise Exposure or press Auto. The Library shows them with an astronomy stretch so you can see the stars.
- New: Export > 32-bit FITS (astronomy): the finished picture as linear 32-bit float, ready for Siril or PixInsight.
- New: Night-sky stacks measure every frame's stars. The frame with the tightest stars is the reference, and frames with blurred or trailed stars are left out, with the reason given.
- New: the astronomy tools (astropy and photutils) are added once by themselves when the Studio starts with the internet on. The Studio works without them.
- New: Paint, a digital painting section in the sidebar, with "Start Paint.bat" (and start-paint.sh on Linux) to open straight into it.
- New: Paint > Tablet check shows live what your pen sends (pressure, tilt, speed, eraser end, keys) and says in plain words what to do when pressure is not arriving. Written first for the Huion HS64 on Linux.
- New: Paint's canvas zooms, pans, rotates and mirrors the view, and takes every pen event as it arrives, with nothing guessed ahead of the pen.
- New: Paint keeps your painting safe: unlimited undo (by memory), an autosave every minute beside the Studio, and an offer to recover a painting after a crash or power cut.
- New: Paint's brushes: Pencil, Ink pen, Round brush, Soft airbrush, Marker, Flat wash and two erasers, each saying what it is best for and weak at. Size, opacity and flow follow pressure; wash, build-up and airbrush painting.
- New: your own pressure curve for every brush in Paint (Linear, Soft, Firm, S-curve or drag your own), and seven smoothing modes, including Speed-adaptive: steady slow lines without lag on fast ones.
- New: Paint's layers (add, delete, move, merge, rename, opacity, seven blend modes, hide, lock, alpha lock), a colour wheel with recent colours, Alt + click to pick a colour, and a Values view to check light and dark.
- New: Paint saves and opens OpenRaster (.ora) paintings with their layers, which Krita, GIMP and MyPaint also read, and exports a flat PNG, TIFF or JPEG named NAME_Studio.
- New: Paint > Fill: fills an area by colour, reading the whole picture, the layer, or a reference layer (fill flats on their own layer under the line art), with gap closing so the fill stays inside line art that has small breaks.
- New: Paint > Gradient: drag to lay a linear or radial gradient, to the second colour or to see-through.
- New: Paint mixes colours three ways, chosen per brush and per gradient: Classic (as Photoshop and Krita do), Light (glows mix like real light) and Oklab (blends between hues without a muddy grey middle).
- New: any picture can be a brush tip in Paint: a scan of an ink mark, a leaf, a sponge.
- New: right-click (or the pen's side button) on the painting opens a pop-up palette with your brushes and recent colours.
- New: Paint's canvas is shown through your monitor's colour profile, the same way Develop shows photos, and soft proofing applies to paintings too.

## 0.1.15 (2026-11-23)

- Fixed: on some Windows PCs the Studio closed without a message while developing any raw (a crash inside the maths library numpy uses); it now runs that library on one thread, which stops it.
- New: a job queue for long work. Stacks, leaves, models and Blender scenes can be added to a queue and run one after another on their own until all are done, so a connected AI is never cut off half-way through a long stack.
- New: Make Claude Extension.bat makes an extension file to install in the Claude desktop app, for PCs where Connect Studio to Claude.bat does not get the Studio's tools to show up.
- Fixed: tileable surfaces no longer show a cross of seams. Before the seams are healed, the lens's vignetting and uneven light are evened out in the colour, and the overall tilt of the surface is taken out of the height.
- New: body sculpting finds the body for you. Press Find bodies, then Pick a part: point at an arm, forearm, thigh, calf, neck, shoulders, waist or hips and it lights up with its name; click it and set Slim. The outline is drawn toward the part's own centre line and fades out at the joints, so a limb gets narrower without moving, and the background beside it barely shifts. Cyan means the outline was measured from the person; amber means an edge had to be estimated (an arm against the side, loose clothing).
- New: Both sides does the other arm or leg at the same time; Longer legs stretches from the hips down (at most 6%); side-on photos also offer Tummy (only the front edge moves), and Chest and Seat, which place the Breast and Butt lift shapes for you. Where nothing was found, drag along the limb to define it. Faces and hands are never moved by a body tool.
- Fixed: the installed Studio (from the MSI) showed "Application has crashed" every time it was closed. Nothing was lost (everything is saved before that point), and the message no longer appears.
- New: if Lightroom or Photoshop is installed on your PC, the Camera profile list now also offers Lightroom's own profiles for your camera (amber): Adobe Standard, and the "Camera ..." ones that match your camera's picture styles. They are read where Adobe installed them and never copied. Adobe Standard gives Lightroom's colour, which differs most from the Studio's in warm indoor and candle light.
- New: Tone > "Lightroom-like brightness (estimated)": Adobe's published default curve (or the Lightroom profile's own curve) and Lightroom's hidden brightness lift for your camera, read from Lightroom's profiles on your PC. Marked estimated until it has been checked against Lightroom exports.
- New: Panorama > Kind > **Flat mosaic**. Walk over a road, path, floor or wall with the camera pointing down, hand-held, and the Studio stitches the views into one picture of the surface, even when your height, tilt and turn changed from shot to shot (it works out where each camera was). Auto tells a panorama from a mosaic by itself and says which it chose.
- New: a flat mosaic of focus stacks or Dual Pixel RAWs gets its height too. The views' depth is matched to each other, and the size of the bumps and cracks is measured from how they shift between overlapping views, so the height can come out in millimetres (cyan). With the height known, every view is straightened by it (orthorectified), so kerbs and potholes do not double at the seams.
- New: a flat mosaic writes game surfaces (colour, height, normal, confidence, agreement) plus a misfit map, a coverage map from above, and decal pieces you mark with boxes. Size from a ruler you mark in one frame (exact, cyan) or from the lens's focus distance (estimated, amber). Resolution: 1 mm per pixel for games, 0.5 mm, the views' own detail, or your own.
- New: the mosaic leaves out things that moved and passing shadows where three or more views saw the place, prefers the nearer, sharper view where views overlap, takes out vignetting and evens out brightness along the strip. A Shooting card button tells you how to shoot one.
- Faster: matching details between frames (Panorama and the new Flat mosaic) is several times faster, with the same matches.
- New: better colour in warm light for 1,013 cameras. The Studio now blends each camera's daylight and tungsten colour matrices by the photo's white balance, so candle, tungsten and sunset light no longer drift warm and oversaturated. Daylight photos look the same as before, and photos you already edited keep their colour. Data: Solomatov & Akkaynak, "Spectral Sensitivity Estimation Without a Camera" (2023, CC BY 4.0).
- New: Camera profile > "Spectral (Solomatov & Akkaynak 2023)": a profile calculated for the exact light of each photo from the camera's colour sensitivities, for very warm or unusual light. A little more saturated than Lightroom.
- New: "Lightroom-like brightness" now darkens photos taken at extended low ISO (Sony ISO 50/64/80, Canon L, Nikon Lo) the way the camera and Lightroom do.
- New: photos taken below the camera's lowest native ISO (Sony ISO 50, 64 and 80, Canon L, Nikon Lo) now open darkened the way the camera darkens them, instead of about a stop too bright. Photos you already edited stay as they were.

## 0.1.14 (2026-11-21)

- New: the Studio now knows which way is near for the Canon EOS R5's Dual Pixel halves (read from three of Bill's own scenes of ground running away from the camera), so depth from an R5 stack no longer has to guess which end is closest.
- New: Dual Pixel Lab can learn which way is near for any camera: pick photos of a path, lawn or table running away from you and press "Teach the Studio which way is near".
- Faster: Dual Pixel focus stacks are about 2.4 times faster per frame, and several frames are worked on at once on a PC with the cores and memory for it.
- Faster: a focus stack is analysed once and kept (the analysis cache), so making surfaces, leaves or another merge of the same stack later starts at once. Help has a setting for its size and a button to clear it.
- New: Dual Pixel stacks where only some frames are Dual Pixel now use the ones that are.
- New: "Measured depth" merge for Dual Pixel stacks (now their default): each place is taken from the frames the measured depth puts it on, so a blurred bright edge can no longer win as "sharp" and leave a halo.
- New: "Moving parts from one frame": where something moved between frames (a leaf in the wind), that place comes from one frame instead of a ghostly blend.
- New: the Depth view shows places no frame had in focus (amber stripes) and says where the focus jumped, so you know where to rock slower next time.
- New: a focus stack's result keeps its measured depth beside it, and Develop's depth mask uses that measured depth instead of guessing.
- New: more game maps from a surface: ambient occlusion, cavity, curvature, de-lit colour (albedo), fine relief, an ORM map for Godot, and a map of focus gaps; each says whether it was measured or estimated.
- New: tileable textures can now use a seam cut that keeps bricks and planks crisp (the old blend is still there for even textures).
- New: game-size textures (a square 2048 or 4096 from the best part of the picture) and real sizes from a coin in the frame.
- New: cut out a subject by its measured depth, so a leaf separates from leaf litter of the same colour.
- New: leaf cards for games: each leaf cut out with clean edges, a normal map, its stem as the pivot and a gently bent mesh, packed into an atlas and saved as glb files for Blender and Godot.
- New: the Studio writes glTF (.glb), OBJ and PLY files itself, and can build a Blender scene from a surface (a displaced, textured plane) with "Open in Blender".
- New: a 3D Scan section in the sidebar: point it at a folder of stacks and "Make them all" makes surfaces and leaves for every stack, carrying on where it stopped if you stop it.
- New: Card to Stacks can make surfaces for every stack it found.
- New: DP Benchmark.bat times Dual Pixel frames the old and the new way on your own stack.
- Fixed: a Dual Pixel stack whose frames share too little sharp texture to measure the focus step (leaves against a soft background) now takes its depth from focus alone and says so, instead of a scrambled height.
- New: a texture shot as one ordinary photo (or a burst) now gives game maps too, every one marked amber as estimated, not measured; the RPG Forge's texture folders get the same files as a measured stack.
- New: 3D models from hand-held stacks, in any order. The Studio places the views itself with its own camera solver, using each stack's Dual Pixel depth, so a few wide views round an object are enough (5 stacks 72 degrees apart place where ordinary photogrammetry fails). 3D Scan > tick the stacks of one object > Make a 3D model.
- New: each 3D model gives a textured glb for Blender and Godot (with game LODs), the camera positions, a point cloud, and a map of which parts were measured (cyan) and which were filled in from the outline (violet).
- New: a Blender dataset folder (pictures, measured depth, masks, cameras in Blender's and OpenCV's terms, points, model) for your own add-on, written only when the scan is good enough; otherwise it says why in plain words.
- New: the coach under each model says which side was never measured and how many more stacks to shoot there, and whether the underside or top was missed.
- New: focus breathing is allowed for between stacks: a macro lens is longer than marked when focused close (about 1.5x at 1:2), so each stack's own focal length is found from the photos.
- New: 3D Scan has an Untick all button, so picking the stacks of one object out of a full card takes a few clicks.
- New: one call per folder of photos (intake): the Studio works out which stacks are views of one object and makes them a 3D model, makes every other stack or photo a game texture, and lists everything in one file, so the RPG Forge (or any program) can hand over a folder and get finished assets back.
- New: a 3D model can be given its real length (the object's longest side) when you know it; otherwise it stays in relative units, the same shape at an unknown size.
- New: front-only reliefs. Each Dual Pixel stack (or photo) can become a textured relief mesh for Blender and Godot: the front of the subject as that stack saw it, cut out at its edges. 3D Scan > tick Front reliefs > Make them all. When stacks round an object are too few or too far apart for a full model, the intake makes these instead.

## 0.1.13 (2026-11-21)

- New: Focus Stack measures depth. Shoot a focus stack in Dual Pixel RAW and every place is measured two ways (which frame is sharpest, and each frame's own two halves), then fused into one height map. Hand-held is fine: the stack measures its own focus steps, even uneven ones.
- New: the Depth view in Focus Stack shows that height, coloured by how each place was measured (cyan two ways, amber one way, violet filled in where nothing could be measured), with the places where the two measures disagree in red (something moved, a reflection).
- New: "Save surface for games" in Focus Stack writes colour, height, normal, confidence and agreement maps and a file saying how they were measured, for game textures and 3D. Ordinary raws give the same files from focus alone. Tick "Make it tileable" for a texture that repeats without a join.
- New: for other programs, `stack focus FRAMES --make surface` (or `--make depth`, the quick part) and `dualpixel FILE --make surface`, with `--ratio 1:2` for the size in millimetres and `--step-mm` for a focusing rail.
- Faster: reading a Dual Pixel photo's two halves is much quicker (the shading step on a 45 MP R5 file went from about 39 seconds to under a second).

## 0.1.12 (2026-11-18)

- New: Clean chooses its own strength for every photo (Develop > Clean > Auto). It works out, from the photo alone, how much noise each strength would leave and how much fine detail it would keep, and takes the gentlest one that does the job. It needs your camera calibrated on the Cameras page (lens-cap frames and flat pairs); until then your sliders decide, and it says so.
- New: Clean uses your camera's calibration before it removes noise: hot and warm pixels are healed from the camera's own map, the banding that is the same in every photo is subtracted exactly, and the black level is corrected per colour. Develop shows what was taken out.
- New: "Show what Clean removed" (Develop > Clean). Three pictures of a piece of your photo: before, after, and what was taken out. If the third looks like television static, only noise was removed; anything that was not noise is marked in magenta.
- New: Dual Pixel photos are judged by their own two halves: Clean cleans one half and checks it against the other, a measurement rather than an estimate, and reports whether the photo's noise matches the camera's profile.
- New: Clean cleans lifted shadows harder. When you brighten a photo or open its shadows, the parts that end up lifted are cleaned in proportion, so recovered shadows are not left grainy.
- New: two more Clean methods: Fusion (each method where it is best) and Collaborative (the slow BM3D-class yardstick the others are measured against).
- New: the Cameras page lists what Clean takes from your calibration, and what it looked at and left alone, with the reason (for example: a master dark frame would add noise unless made from many more frames).
- New: Train a general network (Cameras page): one network over every camera you have calibrated. A camera with no network of its own uses it, and a camera's own training starts from it and needs far fewer steps.
- New: the noise benchmark checks itself against your real flat frames, scores Clean with Auto on, and can score a folder of your own photos (drag it onto Run Noise Benchmark.bat).
- New: docs\CLEAN.md, a plain-words guide to Clean and to teaching it your camera; the Help page has the short version.
- Fixed: hot pixels are counted in electrons, so the same photosites are "hot" at every ISO (before, a faint one counted as hot at ISO 3200 and warm at ISO 400). Drop your calibration folder on the Cameras page again to recount.
- Fixed: at ISO settings where the camera's own noise is shared between neighbouring photosites (the R5 at ISO 400), Clean now measures that and allows for it.
- Fixed: Run Tests no longer fails over the optional training tools (PyTorch, ONNX Runtime), which are only installed when you train a camera's network.

## 0.1.10 (2026-11-18)

- Fixed: flat frames shot with a fast lens wide open are no longer left out. A flat has to be smooth, not perfectly even: the lens may darken toward the corners.
- Fixed: two dark frames a degree apart are compared as a pair even when they fall either side of a temperature step.
- Fixed: the Studio no longer reports "stopped unexpectedly last time" after a run that only opened a file dialog.
- Fixed: hot pixels are counted honestly. A hot pixel is a bright dot in any photo; a warm pixel only stands out of the noise at some ISO settings. The Cameras page shows the two apart (it used to call thousands of warm pixels hot at ISO 400).
- New: the Cameras page says what to shoot at the top: dark frames (needed), long dark frames (better) and flat pairs (for a Full profile), with what a flat pair is and why it takes two.
- New: the three What to shoot cards tick themselves: for each camera, green when that part is covered, amber when it is partly there, with what is missing.
- New: Detail guard in Clean (on by default). What Clean removed is tested against your camera's measured noise: structure that stands above the noise is given back, and where more was removed than noise can account for, the surplus is given back too, so an area keeps a little grain and all of its texture. Nothing may be added that noise could not have hidden. The panel shows how much was returned. Photos you already edited render as before until you tick it.
- New: Deep calibration (a button on each camera's card in Cameras). It reads the camera's dark frames once more and keeps patches of their real noise (the noise bank) and the part of the banding that is the same in every photo. Stays on this PC.
- New: Run Noise Benchmark.bat scores every Clean method on your own camera's real noise, on pictures whose right answer is known: noise left, texture kept, edges kept, colour blotches, and whether what was removed was only noise.
- New: teach Clean your camera. Each camera's card in Cameras has "Clean, taught by this camera": it shows what is ready (Full profile, noise bank, clean photos, trained network) and starts the training (Train Camera Model.bat) on your graphics card. Then choose the method "learned" in Develop > Clean. It is always followed by the detail guard and never invents detail.
- New: the Studio says how many clean photos the training needs (about 200, varied) and why, counts the ones in the folder you choose (raws at ISO 400 or lower), and will not train on too few.

## 0.1.9 (2026-11-18)

- New: Cameras page: drop everything in one pile. Shoot with the lens cap on (every ISO, at least twice, cool and warm if you can, a few long ones), then drop the whole card or folder on the Cameras page. Nothing needs sorting or renaming: every frame is measured one at a time (hundreds of frames are fine), ordinary photos in the pile are left out with the reason, and each camera in the pile gets its own profile.
- New: calibration frames add up. Drop more on another day and they join the ones already measured; a frame is never read twice, even from a copy in another folder. Stop keeps what was measured. Start this camera over forgets it.
- New: the camera's temperature counts. The Cameras page shows your dark frames by ISO and camera temperature (cyan: two or more, amber: one), read noise per temperature in a chart, and what would make the profile better. Clean now uses the read noise measured nearest the temperature the photo was taken at, and the extra noise your camera adds in long exposures.

## 0.1.8 (2026-11-17)

- New: Card to Stacks (its own place in the sidebar). Point it at a card or a folder, or right-click photos in the Library: Find focus stacks. It sorts everything into focus stacks, bursts and single shots, leaves out the frames that would hurt each stack with the reason (soft everywhere, adds nothing, shaken, camera moved too far, exposure jump, subject moved), and Stack all merges every stack in the background. Nothing is deleted; tick a frame to put it back. Results are saved beside the frames as FIRST_to_LAST_Focus_Studio.tif.
- New: the import summary has a Find focus stacks button that opens Card to Stacks on what was just copied.
- New: bursts shot with AI Servo AF (a dog running at you, birds in flight) are recognised as bursts, not focus stacks, from what the camera recorded.
- New: Show what's in focus (Card to Stacks). Click a stack: cyan wherever some frame got it sharp, amber where there is detail but no frame got it sharp, so a missed band of focus shows before you stack. Click a frame: cyan where that frame is in focus.
- New: Sort focus stacks when importing from a card. The frames that would hurt a stack are still copied, into a "Left out" folder inside that day's folder, so they are out of sight but never lost.
- New: In focus (F) in Review: cyan over the sharpest detail of the photo, so a missed focus shows at a glance while you rate. It works zoomed in and in Compare too.

## 0.1.7 (2026-11-17)

- New: the Studio can be driven by other programs (studio-cli.bat): every editing tool, colour match to a look, depth maps and layers, cut-outs and stacks, with results as data. Nothing changes in the Studio itself. See docs/CLI.md.
- New: an AI model can use the Studio directly (MCP). Double-click "Connect Studio to Claude.bat" to let the Claude desktop app develop, clean, match and cut out the pictures you point it to; the README says how to connect any other AI app, and what does and does not leave your PC.

## 0.1.6 (2026-11-17)

- Fixed: the Studio no longer keeps every photo you opened in memory. It used to grow by a few hundred MB per photo until it slowed down or stopped.
- New: every export is named after its photo with _Studio added (IMG_0001.CR2 becomes IMG_0001_Studio.tif), so an export can never take the place of your original or of the camera's own JPEG.
- New: when something goes wrong, the Studio saves an error report by itself: a dated file in the error_reports folder (Help has a button that opens it). Send that file to Bill.
- New: the Windows installer opens a window for you to pick where the Studio goes, and checks there is room before it downloads anything.
- Fixed: one photo that cannot be read no longer stops a whole export. The rest are exported and the problem photo is named.
- Fixed: a raw the Studio cannot open (Fujifilm X-Trans, Canon sRAW, Sigma Foveon, a damaged file) now says why, where the photo would be, instead of staying on Opening.
- Fixed: a photo you only looked at no longer gets a sidecar file, and no 'could not save' message on a read-only card.
- Faster: opening a photo no longer measures the lens's colour fringing twice.
- New: an empty Library folder says what to do next. Panasonic RW2 files show their camera and exposure.
- Fixed: the Develop panel no longer runs off its right edge before a photo is open, or with a composite subject selected.
- New: Focus Stack tab. Merges photos focused at different distances into one sharp photo, with a depth map, a confidence view and a halo guard. Four ways to merge (Auto, Depth, Pyramid, Average), each saying what it is good and weak at. Hand-held stacks line up locally.
- New: Super-Res Stack tab. Merges a burst into one cleaner photo, or a 1.5x or 2x larger one when the frames moved a little (drizzle from the raw data). Modes for hand-held, tripod, the moon and the night sky; a coverage chart says whether the extra resolution was really there; a view shows what was thrown out.
- New: Dual Pixel Lab tab. Opens Canon Dual Pixel RAW files (checked on the R5): the two half-views, a depth map with how sure it is, a focus report, a 3D wigglegram, anaglyph and side-by-side, a 16-bit depth map for other programs, and up to a stop of highlights the normal image clipped. A normal raw says plainly that it is not Dual Pixel.
- New: the R5's Dual Pixel CR3 is read directly. No need to split it with another program first.
- New: stacks are saved beside their photos as FIRST_to_LAST_..._Studio.tif, a linear file that opens in Develop with every tool working on it. The Library marks them with a stack chip.
- New: right-click photos in the Library: Send to Focus Stack, Send to Super-Res Stack, Open in Dual Pixel Lab (also in the Tools menu).
- Fixed: colouring a part of a black and white photo (Colour a part) now works without the DDColor model installed. It used to do nothing.
- Fixed: lining up frames of a plain grey card, fog or a lens cap no longer moves them by a random amount.
- Fixed: Composite, click-to-select, Depth haze and JPEG repair failed on installed copies (they needed a package the installer does not include). They now use the Studio's own code and give the same results.
- New: Infrared tab, for infrared and full-spectrum raws. It guesses the filter from the raw (and says how sure it is), sets white balance far beyond the camera's range (Auto foliage, click foliage, click a neutral, or a filter you measure once on a grey card), and offers looks: swap red and blue, blue sky (590), Goldie, a colour-infrared film look, and black and white from the best channel. Everything stays in the photo's own edit, so Open in Develop carries on with every tool, and Apply to the shoot does the rest of the strip.
- New: an 850 nm raw records no colour (the Studio measures this with a colour meter and says so), so it opens in black and white and can be developed without demosaicing: every photosite used, full resolution, no colour noise.
- New: black and white from the channels in the Infrared tab: exposure, contrast and separation per channel, then one mix (-300% to +300%), with a live noise meter that says what the mix costs. Save it as a B&W recipe; your last recipe for that camera and filter comes back on the next photo.
- New: Detail by scale (the shades of shadow) is in the Infrared tab too, judged in black and white. It is the same setting as in Develop.
- New: infrared hot spot correction. Measure the bright centre a lens shows in infrared from one photo, or learn it from several (Library > Tools > Learn IR hot spot). Off until you turn it on, like vignetting.
- New: colour by brightness for black and white infrared photos (ironbow, inferno, platinum, cyanotype, selenium). Labelled as added colour: the raw has none.
- New: visible + infrared fusion (infrared detail with visible colour, colour infrared, or an NDVI vegetation map) for a matched pair shot on a tripod.
- New: Channel masks in Develop: select by one raw channel or the ratio of two. Red / blue picks out infrared-bright foliage from sky and skin.
- New: right-click photos in the Library: Edit in Infrared tab (also in the Tools menu). Develop shows "IR white balance: set in Infrared" for those photos.
- New: Panorama tab. Give it overlapping frames (Library: right-click, Send to Panorama) and it works out where each one points, estimates the focal length when the lens records none (it found 138 mm for a 135 mm manual lens), measures the lens's distortion and vignetting from the overlaps, evens out exposure and colour, cuts the seams where the frames agree, and blends them so it looks like one photo. Rectilinear, cylindrical, spherical (360), Panini and Mercator, each saying what it is good for.
- New: Panorama flare guard. Lens flare and the infrared hot spot move with the camera, so a normal stitch repeats them; where two frames overlap, the Studio keeps the frame without the flare. Overexposed frames give way to frames that are not blown out.
- New: the Panorama tab shows the layout (each frame coloured by how well it is tied in), the seams, and where frames disagreed (something moved), and names any pair that does not line up (parallax or a moving subject). The result is saved as FIRST_to_LAST_Pano_Studio.tif and opens in Develop.
- New: lens flare removal. Develop > Lens > Find flare ghosts finds the round reflections a bright light leaves along a line through the centre of the photo (infrared shows them most: lens coatings are made for visible light). Subtract the glow takes the added light away and keeps the detail under it; untick any ghost that is a real round thing.
- New: Fill in Retouch (content-aware fill). Click or brush over a flare, a wire, a sign or a person and the Studio rebuilds it from what is around it, with real texture from your own photo. Rebuild ghosts with Fill (Develop > Lens) does this for strong or blown-out flare ghosts.
- New: LaMa, a generative fill model that runs on your PC, rebuilds what you Fill: it carries branches, horizons and edges through the area, even where nothing like them is elsewhere in the photo. Download lama_fp32.onnx from huggingface.co/Carve/LaMa-ONNX into the models folder and double-click Convert Models.bat. Without it Fill still works from your photo alone.
- Fixed: a panorama seam no longer runs along the very edge of a frame, where a thin bright line could show.
- New: panoramas now even out the broad light in every overlap (a flare veil in one frame, an infrared hot spot, light that changed between frames), so no step shows where one frame takes over from the next.
