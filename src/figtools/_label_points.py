"""Names of points, of a series without a line, and in a corner:
`label_points`, `label_last` and `key`.
"""

from functools import partial

import matplotlib as mpl
import numpy as np
from matplotlib.transforms import Bbox
from numpy.typing import ArrayLike

from ._engine import _defer, _make_room, _styled, _whole_figure
from ._measure import (
    _FRAME_HOP,
    _away,
    _has_place,
    _hits,
    _holds,
    _pad_box,
    _Panel,
    _past_frame,
    _plotted,
    _settled_texts,
    _to_axes,
    _touched,
)
from ._names import _series_entries
from ._style import _Drawn, _grey, _ink, _merged, _text_size

# Where a point label may sit, in order of preference: beside the point
# first, because a label level with its point is the easiest to pair up.
_SPOTS = [('left', 'center', 1.0, 0.0), ('right', 'center', -1.0, 0.0),
          ('left', 'bottom', 0.7, 0.7), ('left', 'top', 0.7, -0.7),
          ('right', 'bottom', -0.7, 0.7), ('right', 'top', -0.7, -0.7),
          ('center', 'bottom', 0.0, 1.0), ('center', 'top', 0.0, -1.0)]


def _refuse_nowhere(ax, pts, labels):
    """Raise ValueError when a point to label has no place on the axes. Asked
    at every draw too, as the scale may be set last."""
    lost = [repr(str(text)) for (x, y), text in zip(pts, labels)
            if not (_has_place(ax.xaxis, x) and _has_place(ax.yaxis, y))]
    if lost:
        raise ValueError(f'label_points: no place on the axes for the point of {", ".join(lost)}: its x or y is '
                         'missing, or is a value the scale does not show, as 0 on a log one; leave it out')


def _place_points(renderer, ax, anns, labels, pts, cloud, fixed, offset):
    """Find each point label a spot clear of the other labels, the points
    and the plotted lines."""
    _refuse_nowhere(ax, pts, labels)
    panel = _Panel(ax, renderer)
    ap = ax.get_window_extent()
    # Offsets are given in points so they do not change with the data; the
    # geometry is done in axes fractions, so convert once.
    unit = ax.figure.dpi / 72
    ux, uy = unit / ap.width, unit / ap.height
    sizes = [panel.box(a).size for a in anns]
    at = _to_axes(ax, pts)

    # A label must not cover a point either, its own or an unlabelled one,
    # nor a scatter's marker at its drawn size.
    spots, reach = _to_axes(ax, list(pts) + list(cloud)), (2.5 * ux, 2.5 * uy)
    marks = np.vstack([np.column_stack([spots - reach, spots + reach]), panel.marker_boxes(2.5, line=False)[0]])
    plotted, centres = panel.marker_boxes(2.5, line=True)
    blocked = panel.taken(fixed)
    # Lines and strokes (dumbbell connectors, stems, intervals) are data ink
    # that `collisions` measures, so a label must not rest on one either.
    # The stretch next to the point is left out, as `collisions` leaves it
    # out, since a line through a point necessarily reaches it.
    curves = panel.curves

    # Greedy placement gives whoever goes first the closest spot, so let the
    # points in a cluster choose before the isolated ones, which still have
    # somewhere to go afterwards.
    near = [sum(abs(p[0] - q[0]) < 0.12 and abs(p[1] - q[1]) < 0.12
                for q in at) for p in at]
    moved = False
    for i in sorted(range(len(anns)), key=lambda i: -near[i]):
        ann = anns[i]
        w, h = sizes[i]
        best = None
        # a shape holding the point (the bar or band it belongs to) is its own
        own = [s for s in panel.shapes if not _holds(s, at[i])]
        near = [c[_away(c, at[i])] for c in curves]
        # A marker drawn along with a line at the very point named: its label
        # stands beside it, as near as `offset` says, but not on it.
        mine = np.abs(centres - at[i]).max(axis=1, initial=0) < 1e-6
        dots = np.vstack([marks, plotted[~mine]])
        for k in (1.0, 2.0, 3.4, 5.0, 7.0, 9.5, 12.0, 15.0):
            for ha, va, sx, sy in _SPOTS:
                dx, dy = sx * k * offset * ux, sy * k * offset * uy
                x0 = at[i][0] + dx - (w if ha == 'right' else
                                      w / 2 if ha == 'center' else 0)
                y0 = at[i][1] + dy - (h if va == 'top' else
                                      h / 2 if va == 'center' else 0)
                box = Bbox.from_bounds(x0, y0, w, h)
                if box.x0 < 0.002 or box.x1 > 0.998 or \
                        box.y0 < 0.002 or box.y1 > 0.998:
                    continue
                if not (_hits(box, blocked, dots, near, pad=0.005, shapes=own)
                        or _touched(_pad_box(box, -0.002), plotted[mine]).any()):
                    best = (ha, va, sx * k * offset, sy * k * offset, k)
                    break
            if best:
                break
        if best is None:
            best = (*_SPOTS[0][:2], offset, 0.0, 1.0)
        ha, va, dx, dy, k = best
        if (ann.get_ha(), ann.get_va()) != (ha, va) or \
                tuple(np.round(ann.xyann, 3)) != (round(dx, 3), round(dy, 3)):
            moved = True
        ann.set_ha(ha)
        ann.set_va(va)
        ann.xyann = (dx, dy)
        # Once a label has been pushed away from its point, the pairing needs
        # saying; next to the point it is already obvious.
        ann.arrow_patch.set_visible(k > 1.0)
        blocked.append(Bbox.from_bounds(
            at[i][0] + dx * ux - (w if ha == 'right' else
                                  w / 2 if ha == 'center' else 0),
            at[i][1] + dy * uy - (h if va == 'top' else
                                  h / 2 if va == 'center' else 0), w, h))
    return moved


def label_points(ax, x: ArrayLike, y: ArrayLike, labels: ArrayLike,
                 fontsize=None, color=None, offset=5, avoid=()):
    """Label scattered points, each moved clear of the others.

    These labels default two points below the running text size, the one
    deliberate exception to the two-size scheme: many names have to fit
    inside the panel, and they annotate marks rather than carry them.

    A fixed offset per label works only until two points come close, and in a
    cluster the names overprint one another. This tries spots around each
    point at growing distance and takes the first clear of the other labels,
    of the points themselves and of the plotted lines and strokes (dumbbell
    connectors, dot-plot stems, intervals), adding a hairline leader once a
    label has been pushed far enough that which point it names stops being
    obvious.

    `color` is one colour for every label (anything matplotlib reads as a
    colour, an RGB tuple included) or a sequence of one per label; left out,
    they are black, or white where the style in force has dark panels. `avoid`
    takes the remaining (x, y) of a scatter when only some of its points are
    named, so a label does not land on an unlabelled one. A point to name
    that is missing, or at 0 on a log axis, is an error; among `avoid` it is
    in no label's way.

    Returns the labels.
    """
    fontsize = _text_size() - 2 if fontsize is None else fontsize
    x, y, labels = list(x), list(y), list(labels)
    if not (len(x) == len(y) == len(labels)):
        raise ValueError(f'label_points: {len(x)} x, {len(y)} y, '
                         f'{len(labels)} labels')
    color = _ink(ax) if color is None else color
    colors = ([color] * len(labels) if mpl.colors.is_color_like(color)
              else list(color))
    if len(colors) != len(labels):
        raise ValueError(f'label_points: {len(colors)} colours for '
                         f'{len(labels)} labels')

    pts = [_plotted(ax, p) for p in zip(x, y)]
    _refuse_nowhere(ax, pts, labels)
    fixed = _settled_texts(ax)
    anns = []
    for xi, yi, text, c in zip(x, y, labels, colors):
        ann = ax.annotate(
            text, xy=(xi, yi), xytext=(offset, 0), textcoords='offset points',
            fontsize=fontsize, color=c, ha='left', va='center',
            annotation_clip=False,
            arrowprops={'arrowstyle': '-', 'color': _grey(ax, 'rule'), 'lw': 0.5,
                        'alpha': 0.6, 'shrinkA': 0, 'shrinkB': 2},
        )
        ann.arrow_patch.set_visible(False)
        anns.append(ann)
    _defer(ax, partial(_place_points, ax=ax, anns=anns, labels=labels, pts=pts,
                       cloud=[_plotted(ax, p) for p in avoid], fixed=fixed, offset=offset))
    return _Drawn(anns)


_CORNERS = ['upper left', 'upper right', 'lower right', 'lower left']


def _corner(loc, lineheight, n):
    """Anchor and step for a key of `n` entries in the named corner."""
    ha, x0 = ('left', 0.03) if loc.endswith('left') else ('right', 0.97)
    if loc.startswith('upper'):
        va, y0 = 'top', 0.95
    else:
        va, y0 = 'bottom', 0.05 + lineheight * (n - 1)
    return ha, va, x0, y0, -lineheight


def _place_key(renderer, ax, anns, lineheight, order, fixed):
    """Put a key block in the first corner the data leaves free."""
    panel = _Panel(ax, renderer)
    boxes = [panel.box(a) for a in anns]
    if lineheight is None:
        # The step that clears is the entries' own measured height. A fixed
        # fraction of the panel overlaps as soon as the panel is small or
        # the type is big; measuring tracks both. The floor is what
        # `collisions` demands (its pad, with clearance): in a tall panel
        # the entries are small in axes fraction, and 15% of their height
        # alone leaves less than the pad between them.
        tall = max(b.height for b in boxes)
        lineheight = max(1.15 * tall, tall + 0.007)
    w = max(b.width for b in boxes)
    h = lineheight * (len(anns) - 1) + max(b.height for b in boxes)
    others = panel.taken(fixed)

    def entries(loc):
        ha, va, x0, y0, step = _corner(loc, lineheight, len(anns))
        return [Bbox.from_bounds(x0 if ha == 'left' else x0 - b.width,
                                 y0 + i * step - (b.height if va == 'top' else 0), b.width, b.height)
                for i, b in enumerate(boxes)]

    def block(loc):
        ha, va, x0, y0, _ = _corner(loc, lineheight, len(anns))
        top = y0 if va == 'top' else y0 + max(b.height for b in boxes)
        return [Bbox.from_bounds(x0 if ha == 'left' else x0 - w, top - h, w, h)]

    # The first corner that leaves the whole block white around it, with no
    # rule and no edge of a shaded period across it: a key parked across one
    # reads as clutter, where a short label may cross it. Where there is none, as between error bars, one where no
    # entry touches what `collisions` measures, the rules last of all.
    (apart, _), (drawn, _) = panel.marker_boxes(), panel.marker_boxes(size=0)
    lines = panel.curves + panel.rules
    for parts, marks, curves, pad, shapes in ((block, apart, lines, 0.006, panel.bounded),
                                              (block, apart, lines, 0.006, panel.shapes),
                                              (entries, drawn, lines, 0.0045, panel.shapes),
                                              (entries, drawn, panel.curves, 0.0045, panel.shapes)):
        clear = [loc for loc in order if not any(_hits(b, others, marks, curves, pad, shapes)
                                                 for b in parts(loc))]
        if clear:
            break
    ha, va, x0, y0, step = _corner(clear[0] if clear else order[0], lineheight, len(anns))

    moved = False
    for i, ann in enumerate(anns):
        want = (x0, y0 + i * step)
        if ann.xy != want or ann.get_ha() != ha or ann.get_va() != va:
            moved = True
        ann.xy = want
        ann.set_ha(ha)
        ann.set_va(va)
    return moved


def key(ax, entries=None, loc='auto', fontsize=None, lineheight=None):
    """Stack coloured labels in a corner, with no box and no swatches.

    The fallback where labels cannot sit at the line ends: in a grid of small
    multiples (name the series once, in the first panel) or where series
    finish on top of one another. Still better than a legend, because the
    colour of the word is the key, so there is nothing to look up.

    `entries` is a sequence of (text, colour) pairs. Left out, they are the
    names of the lines on `ax`, or else the entries of its legend or of the
    figure's, as where seaborn or plotnine drew it; the legend stays, and is
    yours to remove. Two names of one colour are then an error, as the word
    would not say which series it names. `loc` names a corner, or
    'auto' (the default) to use the first corner clear of the data: plotted
    lines, collection strokes (dot-plot stems, dumbbell connectors,
    pointrange intervals), markers, the edges of filled shapes (bars,
    arrows, bands), and reference rules, which a short direct label may sit
    across but a key block may not. Where no corner has white to spare, it is
    the first in which the key touches none of them. The line step is
    measured from the drawn entries, so it tracks the font and panel size;
    `lineheight` (axes fraction per entry) overrides it.

    The colour of each word ties it to its series. Entries may share a
    colour when their words tell them apart, as in a key that names line
    styles ('WCDE, solid'; 'census rounds, dashed').

    Returns the labels it placed, one per entry.
    """
    fontsize = _text_size() if fontsize is None else fontsize
    if loc != 'auto' and loc not in _CORNERS:
        raise ValueError(f"key: loc must be 'auto' or one of {_CORNERS}, "
                         f'not {loc!r}')
    entries = _series_entries(ax) if entries is None else list(entries)
    auto = loc == 'auto'
    order = _CORNERS if auto else [loc]
    fixed = _settled_texts(ax)
    # Provisional step for the pre-draw positions; the deferred placement
    # re-derives it from the measured text on every draw.
    ha, va, x0, y0, step = _corner(order[0], lineheight or 0.075,
                                   len(entries))
    anns = [ax.annotate(text, xy=(x0, y0 + i * step), xycoords='axes fraction',
                        xytext=(0, 0), textcoords='offset points',
                        color=color, fontsize=fontsize, ha=ha, va=va)
            for i, (text, color) in enumerate(entries)]
    # The digest reads these as names for the series drawn in their colours.
    for ann in anns:
        ann._figtools_key = True
    _defer(ax, partial(_place_key, ax=ax, anns=anns,
                       lineheight=lineheight, order=order, fixed=fixed))
    return _Drawn(anns)


# How far `label_last` writes from the point, in points, unless told.
_LAST_GAP = 4


def _place_last(renderer, ax, ann, leader):
    """Put the label of `label_last` `_LAST_GAP` from its point, or past the
    panel's frame where it would be printed across it there; return whether
    it moved. `leader` says that its arrow is the package's, shown as that of
    `label_lines` is: when the frame sends the label well off its point."""
    panel, unit = _Panel(ax, renderer), renderer.points_to_pixels(1) / ax.get_window_extent().width
    box, (dx, dy) = panel.box(ann), ann.xyann
    start = box.x0 - (dx - _LAST_GAP) * unit
    (past,) = _past_frame(panel, [start], [box.width], 'right')
    hop = (past - start) / unit
    tall = box.height * ax.get_window_extent().height / renderer.points_to_pixels(1)
    show = leader and bool(hop > _FRAME_HOP * tall)
    moved = abs(_LAST_GAP + hop - dx) > 0.01 or (leader and show != ann.arrow_patch.get_visible())
    ann.xyann = (_LAST_GAP + hop, dy)
    if leader:
        ann.arrow_patch.set_visible(show)
    return moved


def label_last(ax, x, y, text, color, dx=None, dy=0, fontsize=None, **kw):
    """Place one direct label at (x, y), for series drawn without a Line2D.

    Past the panel's right edge it hangs in the margin like a `label_lines`
    label, and the layout engine makes room for it, turned on and left alone
    as `label_lines` says; end the panel at the data with `ax.set_xlim` so
    the grid stops where the labels start.

    `dx` and `dy` offset the label from (x, y) in points: 4 to the right
    unless told. Under a style that draws a frame or tick marks on the right,
    a label that would meet them there starts past them instead, with a
    hairline leader when that takes it well off its point, as those of
    `label_lines` do. A `dx` you give is kept, and `collisions` reports a
    label the frame then runs through. Keywords pass to `ax.annotate` and
    override the defaults, the offset included: `xytext` and `textcoords`
    replace `dx`, `dy` and the offset points.

    Returns the label, in a one-element list.
    """
    fontsize = _text_size() if fontsize is None else fontsize
    _make_room(_whole_figure(ax))
    framed = dx is None and not _styled() and not {'xytext', 'textcoords'} & kw.keys()
    leader = framed and 'arrowprops' not in kw
    # As that of `label_lines`, and standing off the point by what a dot takes.
    drawn = {'arrowprops': {'arrowstyle': '-', 'color': color, 'lw': 0.6, 'alpha': 0.55, 'shrinkA': 0, 'shrinkB': 5,
                            'relpos': (0, 0.5)}} if leader else {}
    ann = ax.annotate(text, xy=(x, y),
                      **drawn,
                      **_merged({'xytext': (_LAST_GAP if dx is None else dx, dy),
                                 'textcoords': 'offset points',
                                 'color': color, 'fontsize': fontsize,
                                 'va': 'center', 'clip_on': False},
                                kw, mpl.text.Text))
    if leader:
        ann.arrow_patch.set_visible(False)
    if framed:
        _defer(ax, partial(_place_last, ax=ax, ann=ann, leader=leader))
    return _Drawn([ann])
