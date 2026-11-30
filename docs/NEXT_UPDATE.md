# What is in the next update

<!--
  The waiting list. One plain line per change, written for photographers, added as each part is built:
      - New: Focus Stack merges a focus bracket into one sharp photo.
      - Fixed: exports no longer replace the camera's own JPEG.
  Start each line with "- ". push.bat sends these lines as the comment; Release.bat then moves them into
  CHANGELOG.md under the new version number and empties this list. Leave this header where it is.
-->
- Fixed: the Studio could close by itself without warning on computers where it runs on Python 3.10 or 3.11, since the PySide6 6.12.0 update. At its next start the Studio puts in a version of PySide6 that does not have the fault.
- New: Paint's side panels can be made as narrow as about 190 pixels and nothing in them gets cut off: rows of buttons wrap onto a second line, long names end in "…" (hold the pointer over one to read it all), and the colour wheel grows and shrinks with the panel.
- Fixed: the colour wheel no longer gets squashed when recent colours fill in. A panel that grows taller scrolls instead.
