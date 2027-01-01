"""Reference rules, shaded periods and background curves: `refline`, `shade`
and `refcurve`.
"""

from functools import partial

import matplotlib as mpl
import numpy as np
from matplotlib.transforms import Bbox
from numpy.typing import ArrayLike

from ._engine import _defer, _may_move, _set_lim, _whole_figure
from ._measure import (
    _box,
    _densify,
    _has_place,
    _hits,
    _in_units,
    _meets,
    _Panel,
    _settled_texts,
    _to_axes,
    _to_data,
    _touched,
    _x_at,
    _x_frac,
)
from ._style import _Drawn, _grey, _merged, _rule_layer, _text_size


def refcurve(ax, x: ArrayLike, y: ArrayLike, lw=1.0, **kw):
    """Draw a background reference curve: a fit, a 45-degree line, a bound.

    Grey and behind the series, because it summarises or frames the data
    rather than being one of the series, and marked as furniture so the
    labelling machinery does not treat it as a line to dodge. A label may sit
    across it; that is what makes it a reference curve and not a series.
    Keywords pass to `ax.plot` and override the defaults.

    Returns the curve, in a one-element list.
    """
    ln, = ax.plot(_in_units(ax.xaxis, x), y, **_merged(
        {'color': _grey(ax, 'rule'), 'linewidth': lw, 'zorder': 1}, kw, mpl.lines.Line2D))
    ln._figtools_refcurve = True
    return _Drawn([ln])


def _headroom(panel, box, want):
    """Raise the top of the panel until `want` of it is free above the data.

    Only used where a label that must sit at a fixed x has no clear height
    left to occupy: the alternative is printing it over a line. The data are
    the curves in the label's column, and then any bar, area or marker the
    label would still stand on above them: those of these axes alone, since
    the limit moves none of a second axis's. A top set by hand stays, and the
    label stays on the data for `collisions` to report. Returns whether the
    limit moved.
    """
    ax = panel.ax
    if not _may_move(ax, 'y'):
        return False
    if len(panel.axes) > 1:
        panel = _Panel(ax, panel.renderer, alone=True)

    def height(points):
        inside = (points[:, 0] >= box.x0 - 0.01) & (points[:, 0] <= box.x1 + 0.01)
        return float(points[inside, 1].max(initial=0.0))

    column = (box.x0 - 0.01, 0), (box.x1 + 0.01, np.inf)
    # A marker stays as large as the top rises, so its middle has to go down
    # farther than to where its own top is now.
    markers, centres = panel.marker_boxes()
    reach = markers[:, 3] - centres[:, 1]
    tops = centres[:, 1] * (1 - want) / np.maximum(1 - want - reach, 0.1)
    # An arrow may come from another panel, and end above this one's data.
    shapes = [s for s in panel.shapes if not s.arrow]
    top = max([1 - want, *map(height, panel.curves)])
    while True:
        # Where the label will be, in the panel as it is now, as wide as the
        # search for its place pads it (`_hits`).
        place = Bbox.from_extents(box.x0 - 0.006, top, box.x1 + 0.006, top / (1 - want))
        on = [*tops[_touched(place, markers)]]
        on += [height(_densify(p, within=column)) for s in shapes if _meets(place, s)
               for p in s.outline.to_polygons(closed_only=False)]
        if max(on, default=0.0) <= top + 1e-9:
            break
        top = max(on)
    if top <= 1 - want:
        return False
    # Measured on the panel, so that a log axis gets the same room.
    _set_lim(ax, 'y', ax.get_ylim()[0], float(_to_data(ax, [(0.0, top / (1 - want))])[0][1]))
    return True


def _rides_y(text, ax):
    """Whether a text moves up and down the panel with the y-limits of `ax`:
    one placed at a value, on these axes or on others sharing their y-axis.
    The name of a period or of a vertical rule is placed by the panel, and a
    text on a second axis by that one's limits."""
    if text.axes not in ax.get_shared_y_axes().get_siblings(ax):
        return False
    if isinstance(text, mpl.text.Annotation):
        coords = text.xycoords
        return (coords[1] if isinstance(coords, tuple) else coords) == 'data'
    return text.get_transform().contains_branch_seperately(text.axes.transData)[1]


# A rule's label sits this far from the rule, in points, on its usual side:
# above a horizontal rule, right of a vertical one.
_RULE_GAP = 3


def _rule_side(renderer, ax, ann, axis, raise_top):
    """Put a rule's label on the side of the rule where it fits inside the
    panel; return whether it changed side.

    The usual side is above a horizontal rule and right of a vertical one.
    When the label does not fit there, it goes to the other side if it fits
    there, unless `raise_top` says the panel's top will grow to make room
    above. When it fits on neither side it stays on the usual one, outside
    the panel, and `collisions` reports it: a limit set by hand is not moved
    to make room.
    """
    inv = ax.transAxes.inverted()
    box = _box(ann, renderer, inv)
    j = 1 if axis == 'y' else 0
    ext = box.height if axis == 'y' else box.width
    size = ax.get_window_extent().height if axis == 'y' else ax.get_window_extent().width
    gap = _RULE_GAP * ax.figure.dpi / 72 / size
    value = np.ravel(ax.convert_yunits(ann.xy[1]) if axis == 'y'
                     else ax.convert_xunits(ann.xy[0]))[0]
    point = (0.0, value) if axis == 'y' else (value, 0.0)
    at = inv.transform(ax.transData.transform(np.asarray(point, float)))[j]
    fits_usual = at + gap + ext <= 0.985
    fits_other = at - gap - ext >= 0.015
    usual = fits_usual or raise_top or not fits_other
    now = ann.xyann[j] >= 0
    if usual == now:
        return False
    off = _RULE_GAP if usual else -_RULE_GAP
    if axis == 'y':
        ann.xyann = (0, off)
        ann.set_va('bottom' if usual else 'top')
    else:
        ann.xyann = (off, 0)
        ann.set_ha('left' if usual else 'right')
    return True


def _over_band(renderer, ax, ann, x0, x1):
    """Centre the name of a period shaded from `x0` to `x1` on what shows of
    it, as near as it can stand without hanging over the panel's side; return
    whether it moved.

    The middle of the whole period is no place for its name once a limit cuts
    the period short: it may lie in the margin, or in the next panel. Nor is
    it the middle as drawn on a log axis.
    """
    # A value with no place on the axis, as 0 on a log one, lies below all
    # that have.
    left, right = sorted(_x_frac(ax, x if _has_place(ax.xaxis, x) else min(ax.get_xlim())) for x in (x0, x1))
    # Nothing shows of a period out of view: its name waits inside the panel,
    # marked for `collisions` to report.
    ann._figtools_unplaced = left >= 1 or right <= 0
    half = _box(ann, renderer, ax.transAxes.inverted()).width / 2 + 0.002
    middle = (min(max(left, 0), 1) + min(max(right, 0), 1)) / 2
    middle = min(max(middle, half), 1 - half) if half < 0.5 else 0.5
    if abs(_x_frac(ax, ann.xy[0]) - middle) < 1e-4:
        return False
    ann.xy = (_x_at(ax, middle), ann.xy[1])
    return True


def _slide(renderer, ax, ann, axis, order, fixed, grow=False, rule=False):
    """Slide a label along its own rule, or down its band, to a clear stretch.

    A reference-line or shaded-band label has to stay on the thing it names,
    so the only freedom is where along it, and for a rule's label (`rule`)
    which side of it. `order` lists candidate positions in order of
    preference and the first clear of the data and of `fixed` wins. Direct
    line labels are not in `fixed`: they are placed after this and dodge
    this label themselves, so having each avoid the other would leave the
    two of them chasing each other between draws.
    """
    # Moving the label means moving `xy`, which only carries the text with it
    # when the text is positioned as an offset from it. Anchoring it any other
    # way would leave this silently optimising a box that never moves.
    if ann.anncoords != 'offset points':
        raise ValueError('_slide: label must be placed at an offset from its '
                         f'anchor, not {ann.anncoords!r}')
    grows = axis == 'y' and _may_move(ax, 'y')
    flipped = rule and _rule_side(renderer, ax, ann, axis, raise_top=grows)
    panel = _Panel(ax, renderer)
    box = panel.box(ann)
    dots, _ = panel.marker_boxes()
    # What stays where it is as the top rises: the name of another rule or
    # period, a key, a legend, an inset.
    still = panel.taken(t for t in fixed if not _rides_y(t, ax))
    others = still + panel.boxes(t for t in fixed if _rides_y(t, ax))
    here = ann.xy[0 if axis == 'y' else 1]

    def place(w):
        dx, dy = (w - here, 0.0) if axis == 'y' else (0.0, w - here)
        return Bbox.from_bounds(box.x0 + dx, box.y0 + dy, box.width, box.height)

    def free(w):
        return not _hits(place(w), still, dots[:0], [])

    if grow and not any(map(free, order)):
        # In a short panel the name of the period or the rule beside this one
        # takes up every place near the top, and the next is right below it.
        # Below a key or a legend the name would head nothing.
        names = panel.boxes(t for t in fixed if getattr(t, 'xycoords', None) == ('data', 'axes fraction'))
        below = [w for b in names if free(w := here + b.y0 - 0.007 - box.y1) and place(w).y0 > 0.6]
        order = [*order, *sorted(below)[-1:]]

    def first(marks, pad, shapes=panel.shapes):
        """The first place where the label is clear, `pad` around it."""
        for w in order:
            cand = place(w)
            # a rule's label stays inside the panel along its rule
            lo, hi = (cand.x0, cand.x1) if axis == 'y' else (cand.y0, cand.y1)
            if not (rule and (lo < 0 or hi > 1)) and not _hits(cand, others, marks, panel.curves, pad, shapes):
                return w
        return None

    # The name of a level rule stands within a shaded period or outside it
    # where it can, rather than across its edge.
    w = first(dots, 0.006, panel.bounded) if rule and axis == 'y' else None
    if w is None:
        w = first(dots, 0.006)
    if w is None:
        # The data fills the panel wherever this label could go. Make room at
        # the top rather than printing the label over a line: at most twice
        # at each figure size, the second time for what the layout, which
        # had not run at the first, took back of it.
        if grow:
            grown = ann.__dict__.setdefault('_figtools_grew', {})
            size = tuple(_whole_figure(ax).get_size_inches())
            times, top = grown.get(size, (0, None))
            if top is not None and _to_axes(ax, [(ax.get_xlim()[0], top)])[0][1] > 1 + 1e-6:
                times = 0   # a series drawn since rescaled the axis, and the room is gone
            # At least down to the foot of the label in the first place where
            # it fits below the panel's top, which a short panel has lower,
            # and is clear of what does not go down with the data.
            fits = [w for w in order if place(w).y1 <= 1] or [order[0]]
            best = next(filter(free, fits), None)
            want = max(box.height + 0.04, 1 - place(fits[0] if best is None else best).y0 + 0.01)
            if times < 2 and _headroom(panel, box, want):
                grown[size] = (times + 1, ax.get_ylim()[1])
                return True
        # Where no room can be made, one where it touches nothing `collisions`
        # measures, as between error bars; or else rather over the data than
        # over a name.
        w = first(panel.marker_boxes(size=0)[0], 0.0045)
        if w is None:
            w = best if grow and best is not None else order[0]
    if grows and box.y1 > 0.985:
        # A rule at the top of the data (parity above a deficit) leaves its
        # label no room above the line: it would hover over the panel's edge,
        # on nothing it names. While the axis autoscales, raise the top by the
        # measured overshoot; the next draw re-measures, so a scale that is
        # not linear settles in a step or two rather than needing the
        # arithmetic to be exact. A top set by hand stays: `_rule_side` has
        # put the label below the rule instead, or left it for `collisions`.
        y0, _ = ax.get_ylim()
        _set_lim(ax, 'y', y0, float(_to_data(ax, [(0.0, box.y1 + 0.02)])[0][1]))
        return True
    if abs(w - here) < 1e-4:
        return flipped
    ann.xy = (w, ann.xy[1]) if axis == 'y' else (ann.xy[0], w)
    return True


def refline(ax, value, label=None, axis='y', where='auto', fontsize=None,
            ls=':', lw=0.9, **kw):
    """Draw a reference line and name it in place.

    An unlabelled rule at 1.0 or 0 asks the reader to work out what it means;
    `label` writes it on the line. `where` is the position along the line as an
    axes fraction, or 'auto' to slide the label to the first stretch of the
    rule that no data line and no other label is already using: a horizontal
    rule reads from the left, a vertical one from the top.

    The label sits above a horizontal rule and right of a vertical one. With
    'auto', a label above a rule at the top of the data raises the top of
    the panel to fit while the y-axis autoscales, and so does that of a
    vertical rule along which the data leave no room. A limit set by hand is
    never moved: a label that does not fit on its usual side goes to the
    other side of the rule if it fits there, and is otherwise left outside
    the panel for `collisions` to report.

    `axis` is 'y' for a horizontal rule at a y value, 'x' for a vertical one
    at an x value. Keywords pass to the rule (`ax.axhline` or `ax.axvline`)
    and override the defaults.

    Returns the rule, followed by its label when there is one.
    """
    if axis not in ('x', 'y'):
        raise ValueError(f"refline: axis must be 'x' or 'y', not {axis!r}")
    fontsize = _text_size() if fontsize is None else fontsize
    draw = ax.axhline if axis == 'y' else ax.axvline
    rule = draw(value, **_merged({'color': _grey(ax, 'rule'), 'linewidth': lw,
                                  'linestyle': ls,
                                  'zorder': _rule_layer(ax.yaxis if axis == 'y' else ax.xaxis)},
                                 kw, mpl.lines.Line2D))
    if label is None:
        return _Drawn([rule])
    auto = where == 'auto'
    start = (0.02 if axis == 'y' else 0.9) if auto else where
    fixed = _settled_texts(ax)
    if axis == 'y':
        ann = ax.annotate(label, xy=(start, value),
                          xycoords=('axes fraction', 'data'),
                          xytext=(0, _RULE_GAP), textcoords='offset points',
                          color=_grey(ax, 'text'), fontsize=fontsize,
                          ha='left', va='bottom')
    else:
        ann = ax.annotate(label, xy=(value, start),
                          xycoords=('data', 'axes fraction'),
                          xytext=(_RULE_GAP, 0), textcoords='offset points',
                          color=_grey(ax, 'text'), fontsize=fontsize,
                          ha='left', va='bottom')
    ann._figtools_inside = True   # names the rule in place, so belongs in the panel
    rule._figtools_named = ann    # and is its name in the digest
    if auto:
        order = (np.arange(0.02, 0.80, 0.025) if axis == 'y'
                 else np.arange(0.92, 0.05, -0.04))
        _defer(ax, partial(_slide, ax=ax, ann=ann, axis=axis, order=order,
                           fixed=fixed, grow=axis == 'x', rule=True))
    else:
        _defer(ax, partial(_rule_side, ax=ax, ann=ann, axis=axis,
                           raise_top=False))
    return _Drawn([rule, ann])


def shade(ax, x0, x1, label=None, where='auto', fontsize=None, **kw):
    """Shade an x-range and name it, so the band explains itself.

    The name sits at the top of the band, or at the highest point down the
    band that the data leaves free when `where` is 'auto'; where the data
    leaves none, the top of the panel rises to make room while the y-axis
    autoscales, and a top set by hand stays. Where it would meet the name of
    a rule or a period beside this one, it goes below that. Across, it sits in the middle of
    what shows of the band, or beside the panel's edge when the middle is too
    near it for the whole name; the name of a band that is out of view is
    reported by `collisions`. Keywords pass to `ax.axvspan` and override the
    defaults.

    Returns the span, followed by its label when there is one.
    """
    fontsize = _text_size() if fontsize is None else fontsize
    defaults = {'linewidth': 0, 'zorder': 0}
    # `color` sets both face and edge, and matplotlib warns when it comes
    # with either; a face or edge colour the caller gives replaces it.
    if not {'facecolor', 'edgecolor', 'fc', 'ec'} & kw.keys():
        defaults['color'] = _grey(ax, 'shade')
    span = ax.axvspan(x0, x1, **_merged(defaults, kw, mpl.patches.Patch))
    if label is None:
        return _Drawn([span])
    auto = where == 'auto'
    fixed = _settled_texts(ax)
    # The middle of the band as plotted: two category names have none, and
    # that of two dates may be no period of an axis pandas drew.
    left, right = (float(np.ravel(ax.convert_xunits(x))[0]) for x in (x0, x1))
    ann = ax.annotate(label, xy=(left + 0.5 * (right - left), 0.97 if auto else where),
                      xycoords=('data', 'axes fraction'),
                      xytext=(0, 0), textcoords='offset points',
                      color=_grey(ax, 'text'), fontsize=fontsize,
                      ha='center', va='top')
    span._figtools_named = ann   # its name in the digest
    _defer(ax, partial(_over_band, ax=ax, ann=ann, x0=left, x1=right))
    if auto:
        # A band label reads as a heading for the band, so it stays near the
        # top of it: a small slide to clear the data, and headroom rather than
        # a long slide that would leave it floating among the series.
        _defer(ax, partial(_slide, ax=ax, ann=ann, axis='x', fixed=fixed,
                           order=np.arange(0.97, 0.83, -0.035), grow=True))
    return _Drawn([span, ann])
