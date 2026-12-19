"""Figure: touching up rigged 3-D figures (GLB) without changing what makes them work (BUILD_PLAN_FIGURE.md).

    glb.py       read a figure; write it back with only the edited bytes changed
    regions.py   named places (head, neck, shoulders ...) from the figure's own bone weights, and the maker's marks
    measure.py   head height, neck length, shoulder width, heights in heads, against the figure-drawing guide
    tools.py     the shape tools (grab, smooth, inflate, lengthen, narrow) as fields over the whole figure
    skin.py      skin touch-up on the colour picture, worked out on the surface (heal, clone, soften, blend a line)
    editlist.py  the list of edits beside the figure: one line per stroke or command; undo, redo, replay
    stills.py    pictures of the figure from fixed views, drawn without a window

The one rule: points only move. No point, face, bone, weight, shape or UV is added or removed. No Qt here.
"""
