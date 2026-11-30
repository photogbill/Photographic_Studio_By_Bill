# What is in the next update

<!--
  The waiting list. One plain line per change, written for photographers, added as each part is built:
      - New: Focus Stack merges a focus bracket into one sharp photo.
      - Fixed: exports no longer replace the camera's own JPEG.
  Start each line with "- ". push.bat sends these lines as the comment; Release.bat then moves them into
  CHANGELOG.md under the new version number and empties this list. Leave this header where it is.
-->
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
