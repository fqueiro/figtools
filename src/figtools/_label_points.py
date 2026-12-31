"""Names of points, of a series without a line, and in a corner:
`label_points`, `label_last` and `key`.
"""

from functools import partial

import matplotlib as mpl
import numpy as np
from matplotlib.transforms import Bbox
from numpy.typing import ArrayLike

from ._engine import _defer
from ._measure import (
    _box,
    _collection_curves,
    _curve,
    _data_lines,
    _hits,
    _holds,
    _marker_boxes,
    _plotted,
    _rule_curves,
    _settled_texts,
    _shapes,
    _to_axes,
)
from ._style import GREY, _Drawn, _merged, _text_size

# Where a point label may sit, in order of preference: beside the point
# first, because a label level with its point is the easiest to pair up.
_SPOTS = [('left', 'center', 1.0, 0.0), ('right', 'center', -1.0, 0.0),
          ('left', 'bottom', 0.7, 0.7), ('left', 'top', 0.7, -0.7),
          ('right', 'bottom', -0.7, 0.7), ('right', 'top', -0.7, -0.7),
          ('center', 'bottom', 0.0, 1.0), ('center', 'top', 0.0, -1.0)]


def _place_points(renderer, ax, anns, pts, cloud, fixed, offset):
    """Find each point label a spot clear of the other labels, the points
    and the plotted lines."""
    inv = ax.transAxes.inverted()
    ap = ax.get_window_extent()
    # Offsets are given in points so they do not change with the data; the
    # geometry is done in axes fractions, so convert once.
    unit = ax.figure.dpi / 72
    ux, uy = unit / ap.width, unit / ap.height
    sizes = [_box(a, renderer, inv).size for a in anns]
    at = _to_axes(ax, pts)

    # A label must not cover a point either, its own or an unlabelled one,
    # nor a scatter's marker at its drawn size.
    marks = [Bbox.from_bounds(p[0] - 2.5 * ux, p[1] - 2.5 * uy,
                              5 * ux, 5 * uy)
             for p in _to_axes(ax, list(pts) + list(cloud))]
    marks += _marker_boxes(ax, 2.5)
    blocked = [_box(t, renderer, inv) for t in fixed if t.get_visible()]
    shapes = _shapes(ax)
    # Lines and strokes (dumbbell connectors, stems, intervals) are data ink
    # that `collisions` measures, so a label must not rest on one either.
    # The stretch next to the point is left out, as `collisions` leaves it
    # out, since a line through a point necessarily reaches it.
    curves = [_curve(ax, ln) for ln in _data_lines(ax)] + _collection_curves(ax)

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
        own = [s for s in shapes if not _holds(s, at[i])]
        near = [c[np.hypot(c[:, 0] - at[i][0], c[:, 1] - at[i][1]) > 0.025]
                for c in curves]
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
                if not _hits(box, blocked + marks, near, pad=0.005, shapes=own):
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
                 fontsize=None, color='black', offset=5, avoid=()):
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
    colour, an RGB tuple included) or a sequence of one per label. `avoid`
    takes the remaining (x, y) of a scatter when only some of its points are
    named, so a label does not land on an unlabelled one.

    Returns the labels.
    """
    fontsize = _text_size() - 2 if fontsize is None else fontsize
    x, y, labels = list(x), list(y), list(labels)
    if not (len(x) == len(y) == len(labels)):
        raise ValueError(f'label_points: {len(x)} x, {len(y)} y, '
                         f'{len(labels)} labels')
    colors = ([color] * len(labels) if mpl.colors.is_color_like(color)
              else list(color))
    if len(colors) != len(labels):
        raise ValueError(f'label_points: {len(colors)} colours for '
                         f'{len(labels)} labels')

    fixed = _settled_texts(ax)
    anns = []
    for xi, yi, text, c in zip(x, y, labels, colors):
        ann = ax.annotate(
            text, xy=(xi, yi), xytext=(offset, 0), textcoords='offset points',
            fontsize=fontsize, color=c, ha='left', va='center',
            annotation_clip=False,
            arrowprops={'arrowstyle': '-', 'color': GREY['rule'], 'lw': 0.5,
                        'alpha': 0.6, 'shrinkA': 0, 'shrinkB': 2},
        )
        ann.arrow_patch.set_visible(False)
        anns.append(ann)
    _defer(ax, partial(_place_points, ax=ax, anns=anns,
                       pts=[_plotted(ax, p) for p in zip(x, y)],
                       cloud=[_plotted(ax, p) for p in avoid], fixed=fixed, offset=offset))
    return _Drawn(anns)


_CORNERS = ['upper left', 'upper right', 'lower right', 'lower left']


def _corner(loc, w, h, lineheight, n):
    """Anchor and step for a key block of size (w, h) in the named corner."""
    ha, x0 = ('left', 0.03) if loc.endswith('left') else ('right', 0.97)
    if loc.startswith('upper'):
        va, y0 = 'top', 0.95
    else:
        va, y0 = 'bottom', 0.05 + lineheight * (n - 1)
    return ha, va, x0, y0, -lineheight


def _place_key(renderer, ax, anns, entries, lineheight, order, fixed):
    """Put a key block in the first corner the data leaves free."""
    inv = ax.transAxes.inverted()
    boxes = [_box(a, renderer, inv) for a in anns]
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
    curves = ([_curve(ax, ln) for ln in _data_lines(ax)]
              + _collection_curves(ax) + _rule_curves(ax))
    others = ([_box(t, renderer, inv) for t in fixed if t.get_visible()]
              + _marker_boxes(ax))
    shapes = _shapes(ax)

    for loc in order:
        ha, va, x0, y0, step = _corner(loc, w, h, lineheight, len(anns))
        left = x0 if ha == 'left' else x0 - w
        top = y0 if va == 'top' else y0 + max(b.height for b in boxes)
        if not _hits(Bbox.from_bounds(left, top - h, w, h), others, curves,
                     shapes=shapes):
            break
    else:
        loc = order[0]
        ha, va, x0, y0, step = _corner(loc, w, h, lineheight, len(anns))

    moved = False
    for i, ann in enumerate(anns):
        want = (x0, y0 + i * step)
        if ann.xy != want or ann.get_ha() != ha or ann.get_va() != va:
            moved = True
        ann.xy = want
        ann.set_ha(ha)
        ann.set_va(va)
    return moved


def key(ax, entries, loc='auto', fontsize=None, lineheight=None):
    """Stack coloured labels in a corner, with no box and no swatches.

    The fallback where labels cannot sit at the line ends: in a grid of small
    multiples (name the series once, in the first panel) or where series
    finish on top of one another. Still better than a legend, because the
    colour of the word is the key, so there is nothing to look up.

    `entries` is a sequence of (text, colour) pairs. `loc` names a corner, or
    'auto' (the default) to use the first corner clear of the data: plotted
    lines, collection strokes (dot-plot stems, dumbbell connectors,
    pointrange intervals), markers, the edges of filled shapes (bars,
    arrows, bands), and reference rules, which a short direct label may sit
    across but a key block may not. The line step is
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
    entries = list(entries)
    auto = loc == 'auto'
    order = _CORNERS if auto else [loc]
    fixed = _settled_texts(ax)
    # Provisional step for the pre-draw positions; the deferred placement
    # re-derives it from the measured text on every draw.
    ha, va, x0, y0, step = _corner(order[0], 0, 0, lineheight or 0.075,
                                   len(entries))
    anns = [ax.annotate(text, xy=(x0, y0 + i * step), xycoords='axes fraction',
                        xytext=(0, 0), textcoords='offset points',
                        color=color, fontsize=fontsize, ha=ha, va=va)
            for i, (text, color) in enumerate(entries)]
    # The digest reads these as names for the series drawn in their colours.
    for ann in anns:
        ann._figtools_key = True
    _defer(ax, partial(_place_key, ax=ax, anns=anns, entries=entries,
                       lineheight=lineheight, order=order, fixed=fixed))
    return _Drawn(anns)


def label_last(ax, x, y, text, color, dx=4, dy=0, fontsize=None, **kw):
    """Place one direct label at (x, y), for series drawn without a Line2D.

    Past the panel's right edge it hangs in the margin like a `label_lines`
    label, and the layout engine makes room for it; end the panel at the
    data with `ax.set_xlim` so the grid stops where the labels start.
    `dx` and `dy` offset the label from (x, y) in points. Keywords pass to
    `ax.annotate` and override the defaults, the offset included: `xytext`
    and `textcoords` replace `dx`, `dy` and the offset points.

    Returns the label, in a one-element list.
    """
    fontsize = _text_size() if fontsize is None else fontsize
    ann = ax.annotate(text, xy=(x, y),
                      **_merged({'xytext': (dx, dy),
                                 'textcoords': 'offset points',
                                 'color': color, 'fontsize': fontsize,
                                 'va': 'center', 'clip_on': False},
                                kw, mpl.text.Text))
    return _Drawn([ann])
