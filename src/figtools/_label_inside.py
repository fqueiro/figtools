"""Names of the lines in the plot, each beside its own: `label_lines_inside`."""

from functools import partial
from typing import NamedTuple

import matplotlib as mpl
import numpy as np

from ._engine import _defer, _may_move, _set_lim, _whole_figure
from ._measure import (
    _axis_texts,
    _clear,
    _counts,
    _curve,
    _densify,
    _filled,
    _is_span,
    _joined,
    _lead,
    _letters,
    _letters_box,
    _mark_boxes,
    _mark_points,
    _marked,
    _marks,
    _Panel,
    _plotted_lines,
    _refuse_alike,
    _same_place,
    _settled_texts,
    _stroke,
    _to_axes,
    _to_data,
    _wordings,
    _x_frac,
)
from ._style import _Drawn, _text_size

# How far a line's name inside the panel sits from its line, as a share of the
# text size, by the measure of `_name_gap`: 6.3 points at the default size,
# a little over the height of a small letter, near enough to belong to the
# line and far enough to be read apart from it at print size. Where a line
# leaves no level stretch a name cannot come that near, and the panel's other
# names stand back with it, up to the second share, so that all look equally
# far; farther than its own size a name over a level line would seem to float.
_NAME_GAP = 0.6
_NAME_GAP_MOST = 1.0


# The least white between any letter of a name and its own line, as a share of
# the text size: 4.2 points at the default size. The gap above is an average,
# which a corner of the name on a slope, or a kink in the line under one
# letter, can undercut by half and seem to touch. Chosen by eye on figures
# enlarged five times: at 3 points, less than twice the width of a line, the
# nearest letter still reads as joined to it, and at 4 it stands free. It is
# larger than what `collisions` asks of a label, which only rules out an
# overlap. Together with the gap, a name on a slope, held off by this, and one
# over a level line, held off by that, come to about the same average.
_NAME_LEAST = 0.4


# The least points a name keeps from the panel's edge.
_NAME_EDGE = 2.0


def label_lines_inside(ax, at=None, texts=None, fontsize=None):
    """Name each data line inside the panel, beside the line and in its
    colour, every name at the same distance from its line.

    The alternative to `label_lines`, for a figure whose right margin is
    wanted for something else, such as the lines' end values
    (`label_lines(ax, texts=values)` writes those), or whose line ends
    crowd. Call it once per axes, after plotting every series. It names the
    lines that carry a label, as `label_lines` does, and refuses two drawn
    alike for the same reason.

    The distance between a name and its line is the white between the
    letters and the line's edge, averaged over the half of the name nearest
    the line. Over a level line that is the plain gap. Against a sloping
    line, where a name can touch at one corner and leave the rest far away,
    it counts more than the corner, so equal distances look equal. It is 0.6
    of the text size. No letter comes nearer its line than 0.4 of the text
    size, whatever the average, so that neither a corner of the name nor a
    kink in the line seems to touch. Letters are measured as drawn, so a
    name with nothing below its baseline sits no farther above its line than
    one with a p or a g. Each name goes where its line lets it come to the
    common distance, which favours level stretches; when some line has none,
    the other names stand back to match, up to the text size.

    A name is accepted only where it is unmistakably its own line's, at
    least half as far again from every other line as from its own, so never
    at a crossing, and where it keeps clear of everything drawn: lines,
    markers, the edges of shapes and shaded spans, reference rules and
    curves, tick labels and every other text, which it dodges and which
    never dodges it; nor may a rule run between it and its line. Beside a
    line with a band in its colour, the band's edge stands for the line.
    Among accepted places it prefers those away from other lines, off shaded
    ground, and with room on the name's far side: at least two thirds as
    much white to the panel's top or bottom, where the axis and its tick
    labels run, or to a text or a rule, as between the name and its line. So
    a name moves along its line rather than stand squeezed between the line
    and the axis. The names are placed when the figure is drawn, and again
    at each size `save` writes. Where a line runs along the top or the
    bottom of the panel, the limit there moves to make room, as much past
    the name as between it and its line, while the y-axis autoscales; a
    limit set by hand stays. A name with no room on one line is broken into two or three.

    A name with no acceptable place is drawn where it comes closest and
    reported: drawing the figure warns, `collisions` lists it as
    'label/place' and `save` refuses the figure. Name the lines at their
    ends or in a `key` instead, make the figure larger, or place that name
    by hand.

    `at` places names by hand, as {line's label: place}, and leaves the
    others automatic. A place is the x to centre the name on, in the units
    plotted (a number, a date, a category), 'above' or 'below' the line, or
    both, as (2004, 'below'). The distance to the line stays automatic. A
    name given an x may stand on a rule, as near to another line as to its
    own or, where the place is tight, nearer its line than the least above,
    since the author has looked, but not over anything `collisions` measures.

    Curves that overlap, such as the densities of two groups, have their
    level stretches in the tails, so a name may go out there, beside its own
    line but under the other's hump. Put each over its own peak, by the x of
    the two:

        ft.label_lines_inside(ax, at={'Treated': (-0.8, 'above'),
                                      'Control': (0.8, 'above')})

    `texts` overrides the names, one per line in the order plotted.

    Returns the names.
    """
    fontsize = _text_size() if fontsize is None else fontsize
    if any(getattr(t, '_figtools_beside', False) for t in ax.texts):
        raise ValueError('label_lines_inside: this axes is already labelled; '
                         'call label_lines_inside once per axes, after '
                         'plotting every series')
    lines = _plotted_lines(ax)
    if not lines:
        raise ValueError('label_lines_inside: no labelled lines on this axes')
    if texts is not None and len(texts) != len(lines):
        raise ValueError(f'label_lines_inside: {len(texts)} texts for '
                         f'{len(lines)} lines')
    words = [str(t) for t in (texts if texts is not None else [ln.get_label() for ln in lines])]
    if not all(w.strip() for w in words):
        raise ValueError(f'label_lines_inside: a blank name among {words}; to '
                         'leave a line unnamed, plot it without a label')
    if {getattr(t, '_figtools_text', None) for t in ax.texts} & {ln.get_label() for ln in lines}:
        raise ValueError('label_lines_inside: label_lines already names these '
                         'lines at their ends, and each would be named twice; '
                         'give label_lines texts= to write something else '
                         'there, such as their last values')
    _refuse_alike(lines, 'label_lines_inside')
    for ln in lines:
        if not np.isfinite(np.asarray(ln.get_xydata(), float)).all(axis=1).any():
            raise ValueError(f'label_lines_inside: series {ln.get_label()!r} is empty')
    places = _places(ax, lines, at)
    # The names written before on the axes in the same place, if any, which
    # stay where they are: were each to dodge the other's, they would never settle.
    earlier = [t for a in _same_place(ax) for t in a.texts if getattr(t, '_figtools_beside', False)]
    names = []
    for ln, text in zip(lines, words):
        # In fractions of the panel, where the placement works. Kept out of
        # the layout engine's sums: a name never needs room outside the panel.
        name = ax.text(0.5, 0.5, text, color=ln.get_color(), fontsize=fontsize,
                       ha='center', va='baseline', transform=ax.transAxes)
        name.set_in_layout(False)
        name._figtools_text = text      # as given: broken anew at every draw
        name._figtools_beside = True    # gives way to other texts (`_settled_texts`)
        name._figtools_inside = True    # belongs in the panel (`collisions`)
        name._figtools_astray = None    # why it has no acceptable place, if so
        names.append(name)
    _defer(ax, partial(_place_beside, ax=ax, names=names, lines=lines, places=places, earlier=earlier))
    return _Drawn(names)


def _places(ax, lines, at):
    """The places `label_lines_inside` was given by hand, one (x as plotted
    or None, side or None) per line."""
    if at is None:
        at = {}
    if not isinstance(at, dict):
        raise TypeError(f"label_lines_inside: at is a dict from a line's label "
                        f"to its place, such as {{'North': 2004}}, not "
                        f'{type(at).__name__}')
    labels = [ln.get_label() for ln in lines]
    for label in at:
        if labels.count(label) != 1:
            raise ValueError(f'label_lines_inside: at places {label!r}, the label of '
                             f'{labels.count(label)} lines; the lines are {labels}')
    out = []
    for label in labels:
        place = at.get(label)
        if isinstance(place, str) and place in ('above', 'below'):
            place = None, place
        pair = place if isinstance(place, (tuple, list)) else (place, None)
        if len(pair) != 2 or not (pair[1] is None or isinstance(pair[1], str) and pair[1] in ('above', 'below')):
            raise ValueError(f"label_lines_inside: the place of {label!r} is an x, "
                             f"'above' or 'below', or both as (x, 'below'), not "
                             f'{place!r}')
        x, side = pair
        if x is not None:
            try:
                (at_x,) = np.ravel(ax.convert_xunits(x))
                at_x = float(at_x)
                if not np.isfinite(at_x):
                    raise ValueError('not a finite number')
            except (TypeError, ValueError) as e:
                raise ValueError(f'label_lines_inside: {x!r}, the place of {label!r}, '
                                 f'is no position on the x-axis') from e
            x = at_x
        out.append((x, side))
    return out


def _line_ink(ax, line, w, h):
    """What a line draws inside a panel `w` by `h` points: a list of (points,
    radius), its stroke and then its markers, each point standing for a disc
    of that radius. In points from the panel's lower left corner.
    """
    to_points = (line.get_transform() + ax.transAxes.inverted()
                 + mpl.transforms.Affine2D().scale(w, h)).transform
    out = []
    if _joined(line):
        out.append((_densify(to_points(_stroke(line)), 0.5, ((0, 0), (w, h))), line.get_linewidth() / 2))
    if _marked(line):
        out.append((to_points(_marks(line)),
                    (line.get_markersize() + line.get_markeredgewidth()) / 2))
    shown = [(p[(p >= 0).all(axis=1) & (p <= (w, h)).all(axis=1)], r) for p, r in out]
    # A line through thousands of observations passes the same point many
    # times over; to an eighth of a point, once is enough.
    return [(np.unique(np.round(p * 8), axis=0) / 8, r) for p, r in shown if len(p)]


def _distances(pts, shape, reach):
    """The distance from each cell of a grid to the nearest of `pts`, given
    in cells, up to `reach`.

    In two passes: along each column first, then across the columns, whose
    results combine by Pythagoras. The points keep their heights to the
    fraction and only their columns are rounded, so a level line is measured
    exactly.
    """
    rows, cols = shape
    row = np.arange(rows, dtype=np.float32)[:, None]
    at = np.round(pts).astype(int)
    inside = (at >= 0).all(axis=1) & (at < (cols, rows)).all(axis=1)
    at, height = (at[inside, 1], at[inside, 0]), pts[inside, 1].astype(np.float32)
    under, over = np.full(shape, -1e6, np.float32), np.full(shape, 1e6, np.float32)
    np.maximum.at(under, at, height)
    np.minimum.at(over, at, height)
    under = np.maximum.accumulate(under, axis=0)
    over = np.minimum.accumulate(over[::-1], axis=0)[::-1]
    column = np.minimum(np.minimum(np.abs(row - under), np.abs(over - row)), reach) ** 2
    out = column.copy()
    for k in range(1, min(reach, cols - 1) + 1):
        out[:, k:] = np.minimum(out[:, k:], column[:, :-k] + k * k)
        out[:, :-k] = np.minimum(out[:, :-k], column[:, k:] + k * k)
    return np.sqrt(np.minimum(out, reach ** 2))


def _name_gap(columns):
    """How far a name looks from a line, one value per row of `columns`,
    which holds the distance from each column of its letters to the line:
    the mean over the nearer half of them.

    The least distance would call a name touching a steep line at one corner
    as near as one lying along a level line, which looks much nearer. The
    mean over the whole name errs the other way, since the far end of a
    long name on a slope hardly weighs on where it seems to be.
    """
    half = (columns.shape[1] + 1) // 2
    return np.partition(columns, half - 1, axis=1)[:, :half].mean(axis=1)


class _Ground(NamedTuple):
    """What a panel holds, as `label_lines_inside` sees it: grids of points
    whose first cell stands for (x0, y0), measured from the panel's lower left
    corner."""

    w: float             # the panel's size
    h: float
    x0: int
    y0: int
    pad: tuple           # what a name's box keeps clear around it: x, y
    least: float         # the least the check allows a letter to any line
    touch: float         # the least a name keeps to its own (`_NAME_LEAST`)
    spare: int           # how far past its top and bottom names may ask for
    marks: tuple         # what else than the lines `collisions` measures, as
    ruled: tuple         # a table for `_clear`; rules, spans' edges and tick
    other: tuple         # labels; and the two together
    ink: dict            # each line's ink (`_line_ink`), by id
    near: dict           # the distance to each line's edge, or its band's, and
                         # to the nearest of the lines without a name
    band: dict           # for a line with a band: (ink of both, inside it)
    tint: np.ndarray     # what standing on shaded or filled ground costs


class _Spots(NamedTuple):
    """The places one wording of a name may take: arrays, one entry each."""

    text: str
    box: tuple           # its drawn box around its anchor: x0, y0, x1, y1
    letters: tuple       # `_letters`
    x: np.ndarray        # the anchor: the middle of its last baseline
    y: np.ndarray
    gap: np.ndarray      # `_name_gap` to its line
    cost: np.ndarray     # what speaks against the place, in points of gap
    astray: str | None   # why none is acceptable, when none is


def _ground(renderer, ax, lines, earlier, size, spare):
    """The `_Ground` of a panel, its own names left out."""
    scale = 1 / renderer.points_to_pixels(1.0)
    extent = ax.get_window_extent(renderer)
    w, h = extent.width * scale, extent.height * scale
    panel, inv = _Panel(ax, renderer), ax.transAxes.inverted()
    # Past the panel's edge by enough to see the tick labels.
    x0, y0 = -4, -max(spare, 16)
    shape = (int(np.ceil(h)) - 2 * y0 + 1, int(np.ceil(w)) - 2 * x0 + 1)
    within = np.array([(x0, y0), (x0 + shape[1], y0 + shape[0])]) / (w, h)

    def outline(path):
        return [_densify(ring, within=within) for ring in path.to_polygons(closed_only=False)]

    def grid(curves=(), boxes=()):
        out = np.zeros(shape, bool)
        for c in curves:
            if len(c):
                _mark_points(out, c * (w, h), x0, y0)
        _mark_boxes(out, np.asarray(boxes, float).reshape(-1, 4) * (w, h, w, h), x0, y0)
        return out

    def filled(path):
        return _filled([ring * (w, h) - (x0, y0) for ring in path.to_polygons()], shape)

    every = {id(ln): ln for ln in [*(ln for ln, _ in panel.lines), *lines]}
    ink = {k: _line_ink(ax, ln, w, h) for k, ln in every.items()}
    reach = int(np.ceil(3 * size))

    def distance(parts):
        out = np.full(shape, reach, np.float32)
        for p, r in parts:
            out = np.minimum(out, _distances(p - (x0, y0), shape, reach) - r)
        return np.maximum(out, 0)

    # A band in a line's colour is that line's (`band` draws it so): from
    # outside it, the band's edge is where the line seems to begin. Of two
    # lines in one colour, told apart by their dashes, it is the one's it
    # holds more of.
    def held(k, inside):
        if not ink[k]:
            return 0.0
        at = np.round(np.vstack([p for p, _ in ink[k]])).astype(int) - (x0, y0)
        return inside[at[:, 1], at[:, 0]].mean()

    band = {}
    for c in panel.shown('collections'):
        if not isinstance(c, mpl.collections.PolyCollection) or not len(c.get_facecolor()):
            continue
        alike = [k for k, ln in every.items()
                 if np.allclose(mpl.colors.to_rgb(ln.get_color()), c.get_facecolor()[0][:3])]
        for p in c.get_paths() if alike else ():
            path = inv.transform_path(c.get_transform().transform_path(p))
            inside, edge = filled(path), outline(path)
            if edge:
                k = max(alike, key=lambda k: held(k, inside))
                parts, before = band.get(k, (ink[k], np.zeros(shape, bool)))
                band[k] = [*parts, (np.vstack(edge) * (w, h), 0.0)], before | inside
    # The lines without a name are rivals to all alike, so they are measured
    # together, by the radius of their ink, but for those with a band: each
    # line measured apart takes a pass over the whole panel, and there may be
    # a hundred behind the named.
    apart = {*(id(ln) for ln in lines), *band}
    near = {k: distance(ink[k]) for k in apart}
    if len(every) > len(apart):
        rest = {}
        for p, r in (part for k, parts in ink.items() if k not in apart for part in parts):
            rest.setdefault(r, []).append(p)
        near['the rest'] = distance([(np.vstack(ps), r) for r, ps in rest.items()])
    for k, (parts, inside) in band.items():
        near[k] = np.where(inside, near[k], distance(parts))
    # Shaded ground is a cost to stand on, a filled shape more so: a name
    # in its line's colour reads best on white.
    tint = np.zeros(shape, np.float32)
    for solid in panel.shapes:
        tint = np.maximum(tint, 8.0 * filled(solid.outline))
    for _, inside in band.values():
        tint = np.where(inside, 3.0, tint)
    spans = [inv.transform_path(pa.get_transform().transform_path(pa.get_path()))
             for pa in panel.shown('patches') if _is_span(pa, pa.axes)]
    for path in spans:
        tint = np.maximum(tint, 3.0 * filled(path))

    texts = [b.extents for b in panel.taken(t for t in [*_settled_texts(ax), *earlier]
                                            if t.get_text().strip())]
    shapes = grid([c for solid in panel.shapes for c in outline(solid.outline)])
    # The lines, with their markers, are kept clear of by their distance to
    # the letters.
    marks = shapes | grid(panel.strokes, [*texts, *panel.marker_boxes(line=False)[0]])
    ruled = grid(panel.rules + [c for path in spans for c in outline(path)]
                 + [_curve(ax, ln) for ln in panel.shown('lines')
                    if getattr(ln, '_figtools_refcurve', False)],
                 [b.extents for b in panel.boxes(t for a in panel.axes for t in _axis_texts(a)
                                                 if t.get_text().strip())])
    # The check's own padding and a little over, for text that another
    # renderer draws a hair wider.
    pad = 0.004 * w + 0.5, 0.004 * h + 0.5
    least = max(2.0, float(np.hypot(*pad)))
    touch = max(least, _NAME_LEAST * size)
    # A line's band is the line's, near as it is.
    bands = grid([edge / (w, h) for k, (parts, _) in band.items() for edge, _ in parts[len(ink[k]):]])
    other = marks | ruled
    other[shapes & bands] = False
    return _Ground(w, h, x0, y0, pad, least, touch, spare, (_counts(marks), x0, y0), (_counts(ruled), x0, y0),
                   (_counts(other), x0, y0), ink, near, band, tint)


def _spots(ground, line, wording, place, size, spare=False, by_hand=False):
    """The acceptable places for one wording of a line's name, as `_Spots`.

    `spare` looks past the panel's top and bottom instead of inside it.
    `by_hand` takes any place clear of what `collisions` measures. When there
    is none, what comes back is the places that fail only by standing too
    near another line, if any, with the reason in `astray`.
    """
    text, box, letters = wording
    left, low, right, high = box
    g, key = ground, id(line)
    hw, hh, mx, my = (right - left) / 2, (high - low) / 2, (left + right) / 2, (low + high) / 2
    at, side = place
    extra = g.spare if spare else 0
    # Half a point in, so that the letters' columns fall on the grid's.
    gx = (np.arange(_NAME_EDGE - left + 0.5, g.w - _NAME_EDGE - right + 1e-9, 2.0) if at is None
          else np.array([at - mx]))
    gy = np.arange(_NAME_EDGE - low - extra, g.h - _NAME_EDGE - high + extra + 1e-9)
    x, y = (v.ravel() for v in np.meshgrid(gx, gy))
    if at is not None:
        x, y = x[(x + left >= 0) & (x + right <= g.w)], y[(x + left >= 0) & (x + right <= g.w)]
    if spare:
        out = (y + low < _NAME_EDGE) | (y + high > g.h - _NAME_EDGE)
        x, y = x[out], y[out]

    # The line's height at the middle of the name tells above from below.
    ink = np.vstack([p for p, _ in g.ink[key]])
    order = np.argsort(ink[:, 0], kind='stable')
    level = np.interp(x + mx, ink[order, 0], ink[order, 1])
    if side is not None:
        keep = (y + my > level) == (side == 'above')
        x, y, level = x[keep], y[keep], level[keep]

    reached = np.zeros(g.tint.shape, bool)
    for p, _ in (g.band[key][0] if key in g.band else g.ink[key]):
        _mark_points(reached, p, g.x0, g.y0)
    keep = ~_clear((_counts(reached), g.x0, g.y0), x + mx, y + my, hw + size, hh + size)
    x, y, level = x[keep], y[keep], level[keep]
    around = x + mx, y + my, hw + g.pad[0], hh + g.pad[1]
    clear = _clear(g.marks, *around)
    if not by_hand and not spare:
        clear &= _clear(g.ruled, *around)
        # Nor may a rule run between the name and its line, parting the two.
        edge = np.where(y + my > level, y + low, y + high)
        clear &= _clear(g.ruled, x + mx, (edge + level) / 2, hw / 2, np.abs(edge - level) / 2)
    x, y, level = x[clear], y[clear], level[clear]
    own, rival, centre = _seen(g, line, letters, x, y, mx, my)
    clear = np.minimum(own, rival).min(axis=1) >= g.least
    if not clear.any():
        none = np.empty(0)
        return _Spots(text, box, letters, none, none, none, none,
                      'touches something everywhere beside its line')
    x, y, level, own, rival = x[clear], y[clear], level[clear], own[clear], rival[clear]
    centre = centre[0][clear], centre[1][clear]
    nearest, gap = own.min(axis=1), _name_gap(own)
    others, away = rival.min(axis=1), _name_gap(rival)
    ok = np.ones(len(x), bool)
    if not by_hand:
        ok = ((nearest >= g.touch) & (nearest <= size) & (others >= 1.5 * nearest)
              & (others >= nearest + 2) & (away >= 1.2 * gap))
    cost = 0.15 * np.maximum(0, 3 * size - away) + g.tint[centre]
    cost += 3 * np.maximum(0, g.touch - nearest)   # for a tight place given by hand
    # The white on the name's other sides: to whatever is not a line, and to
    # the panel's top and bottom, along which the axis and its tick labels
    # run. With much less of it than there is between the name and its line,
    # the name looks squeezed in. A little less hardly shows and should not
    # cost a name a good place, so nothing is charged down to two thirds of
    # it, and from there up to the text size for a name with none.
    most = int(np.ceil(size))
    white = sum(_clear(g.other, x + mx, y + my, hw + m, hh + m).astype(int) for m in range(1, most + 1))
    if not spare:
        white = np.minimum(white, np.minimum(y + low, g.h - y - high))
    cost += size * np.maximum(0, 1 - 1.5 * white / np.minimum(gap, most))
    # Between places as good, near the line's middle, and over it.
    cost += np.abs(x + mx - (ink[:, 0].min() + ink[:, 0].max()) / 2) / 100
    cost += 0.5 * (y + my < level)
    astray = None
    if not ok.any():
        astray = 'would stand too near a line, or too far from its own, wherever it is clear'
        ok = (nearest <= size) & (others >= nearest)
        cost += 3 * np.maximum(0, 1.5 * nearest - others)
    return _Spots(text, box, letters, x[ok], y[ok], gap[ok], cost[ok], astray)


def _seen(ground, line, letters, x, y, mx, my):
    """For a name at each (x, y): the distance from each column of its
    letters to its own line and to the nearest other line, one row per place,
    and the cell under the name's middle."""
    g, key = ground, id(line)
    dx, low, high = letters
    if len(dx) > 40:   # enough columns to tell the shape of a long name
        pick = np.linspace(0, len(dx) - 1, 40).astype(int)
        dx, low, high = dx[pick], low[pick], high[pick]
    rows, cols = g.tint.shape
    column = np.clip(np.round(x[:, None] + dx).astype(int) - g.x0, 0, cols - 1)

    # A letter is near a line where any of its height is, not only its foot or
    # its head: the tip of a line may point at its middle. So a column reads
    # the least distance along itself, from two windows of 2^k cells, one up
    # from its foot and one down from its head, that between them cover it.
    size = np.floor(np.log2(np.maximum(high - low, 0) + 1)).astype(int)

    def between(height):
        # The cells above and below a height, and how near it is to the upper:
        # read between the two, a place's distances change smoothly with it.
        height = np.clip(height - g.y0, 0, rows - 1.001)
        under = np.floor(height).astype(int)
        return (size * rows + under) * cols + column, (height - under).astype(np.float32)

    ends = [between(y[:, None] + low), between(y[:, None] + high + 1 - 2 ** size)]

    def read(field):
        windows = [field]   # the least of the field over 1, 2, 4, ... cells up
        for k in range(size.max()):
            up = np.roll(windows[-1], -2 ** k, axis=0)
            up[-2 ** k:] = np.inf
            windows.append(np.minimum(windows[-1], up))
        flat = np.concatenate(windows).ravel()
        return np.minimum(*(flat[i] * (1 - part) + flat[i + cols] * part for i, part in ends))

    centre = (np.clip(np.round(y + my).astype(int) - g.y0, 0, rows - 1),
              np.clip(np.round(x + mx).astype(int) - g.x0, 0, cols - 1))
    own = read(g.near[key])
    rivals = [f for k, f in g.near.items() if k != key]
    rival = (read(np.minimum.reduce(rivals)) if rivals
             else np.full(own.shape, g.near[key].max(), np.float32))
    return own, rival, centre


def _prices(spots, i, taken, goal):
    """What each place of name `i` costs: its own cost and how far its gap is
    from `goal`; infinity where another name stands, by `taken`, the place
    each name placed so far holds. The gap weighs most, since equal distances
    are what the names are placed for; half a point either way is free, as
    places are a point apart in height and `_settle` makes that up."""
    s = spots[i]
    price = 1.5 * np.maximum(np.abs(s.gap - goal) - 0.5, 0) + s.cost
    for j, k in taken.items():
        if j != i:
            o = spots[j]
            # Names side by side would read as one phrase, so they keep
            # farther apart along the line than across it.
            price[(s.x + s.box[0] - 6 < o.x[k] + o.box[2]) & (s.x + s.box[2] + 6 > o.x[k] + o.box[0])
                  & (s.y + s.box[1] - 3 < o.y[k] + o.box[3])
                  & (s.y + s.box[3] + 3 > o.y[k] + o.box[1])] = np.inf
    return price


def _assign(spots, goal):
    """Which of its places each name takes, as {name: place}: the cheapest
    where no other name stands (`_prices`). The name with the fewest places
    chooses first, and each then chooses again with the others in place; a
    name left with none goes first in another round. `spots` maps each name
    to its places."""
    order = sorted(spots, key=lambda i: len(spots[i].x))
    best = {}
    for _ in range(len(spots)):
        taken = {}
        for _ in range(3):
            last = dict(taken)
            for i in order:
                price = _prices(spots, i, taken, goal)
                k = int(np.argmin(price))
                if np.isfinite(price[k]):
                    taken[i] = k
                else:
                    taken.pop(i, None)
            if taken == last:
                break
        if len(taken) > len(best):
            best = taken
        left = [i for i in order if i not in taken]
        if not left:
            break
        order = left + [i for i in order if i in taken]
    return best


def _place_beside(renderer, ax, names, lines, places, earlier):
    """Put each line's name beside its line (`label_lines_inside`), clear of
    the `earlier` names of the axes in the same place; return whether a name
    moved or the panel's limits did.

    Everything is measured in points from the panel's lower left corner, so
    the check's render and the files' find the same places.
    """
    before = [(t.get_text(), t.get_position(), t._figtools_astray) for t in names]
    size = max(t.get_fontsize() for t in names)
    # Room past the top and the bottom may be asked for while the limits
    # autoscale, twice at each figure size: the second time for what the
    # rescaling took back of the first. What is plotted afterwards rescales
    # the axis and takes the room away, which is then asked for again.
    inches = tuple(_whole_figure(ax).get_size_inches())
    size_then, times, limits = getattr(ax, '_figtools_asked', (inches, 0, ()))
    lost = limits and not all(-1e-6 <= v <= 1 + 1e-6 for v in _to_axes(
        ax, [(ax.get_xlim()[0], y) for y in limits])[:, 1])
    if size_then != inches or lost:
        times = 0
    spare = int(np.ceil((2.5 + _NAME_GAP_MOST) * size)) if _may_move(ax, 'y') and times < 2 else 0
    ground = _ground(renderer, ax, lines, earlier, size, spare)
    w, h = ground.w, ground.h

    spots = {}   # by name; a line that shows nowhere has none
    for i, (name, line, (x, side)) in enumerate(zip(names, lines, places)):
        if ground.ink[id(line)]:
            place = (None if x is None else _x_frac(ax, x) * w, side)
            spots[i] = _name_spots(ground, line, _name_wordings(renderer, name), place, size)

    held = {i: s for i, s in spots.items() if s.astray is None}
    goal = _NAME_GAP * size
    # The gap each name would have if it chose alone, less the half point that
    # is free. One placed by hand does not set the distance of the others.
    alone = [s.gap[np.argmin(_prices(held, i, {}, goal))] - 0.5 for i, s in held.items()
             if places[i][0] is None]
    if alone:
        goal = float(np.clip(max(alone), goal, _NAME_GAP_MOST * size))
    taken = _assign(held, goal)

    more = np.zeros(2)   # room asked for below and above the panel
    for i, (name, line) in enumerate(zip(names, lines)):
        if i not in spots:
            text, x, y, astray = name._figtools_text, w / 2, h / 2, 'names a line that shows nowhere in the panel'
        elif i in taken:
            s = spots[i]
            x, y = float(s.x[taken[i]]), _settle(ground, line, s, taken[i], goal)
            text, astray = s.text, None
            for end, over, reach in ((0, -y - s.box[1], y + s.box[3]),
                                     (1, y + s.box[3] - h, h - y - s.box[1])):
                if over > -_NAME_EDGE:
                    # As much white past the name as between it and its line.
                    # Moving the limit by `more` shrinks everything drawn, the
                    # room already there between the line and the edge with it.
                    over += goal
                    need = over + max(reach, 0) + goal
                    more[end] = max(more[end], over * h / max(h - need, h / 4) + 1)
        else:
            s = spots[i]
            price = _prices(spots, i, taken, goal)
            k = int(np.argmin(price if np.isfinite(price).any() else _prices(spots, i, {}, goal)))
            text, x, y = s.text, float(s.x[k]), float(s.y[k])
            astray = s.astray or 'has room beside its line only where another name stands'
            taken[i] = k
        name.set_text(text)
        name.set_position((x / w, y / h))
        name._figtools_astray = astray
    if more.any():
        lo, hi = _to_data(ax, [(0.0, -more[0] / h), (0.0, 1 + more[1] / h)])[:, 1]
        _set_lim(ax, 'y', lo, hi)
        ax._figtools_asked = (inches, times + 1, (lo, hi))
        return True
    return any(text != t.get_text() or astray != t._figtools_astray
               or abs(x - t.get_position()[0]) * w > 0.4 or abs(y - t.get_position()[1]) * h > 0.4
               for t, (text, (x, y), astray) in zip(names, before))


def _name_wordings(renderer, name):
    """The ways to set a line's name, whole and then on two and three lines,
    each as (text, box around its anchor, letters), in points."""
    lead = _lead(renderer, name)
    out = []
    for text, _, _ in _wordings(renderer, name, name._figtools_text):
        letters = _letters(name, text, lead)
        out.append((text, _letters_box(letters), letters))
    return out


def _name_spots(ground, line, wordings, place, size):
    """The places of a line's name, in the first of its wordings and the
    first way of looking that give an acceptable one: whole before broken,
    and inside the panel before past its edge. When none does, the places
    that come closest, whole if it can be."""
    ways = [{}]
    if place[0] is not None:
        ways.append({'by_hand': True})
    if ground.spare:
        ways.append({'spare': True})
    tries = [(wording, how) for wording in wordings for how in ways]
    found = []
    for wording, how in tries:
        s = _spots(ground, line, wording, place, size, **how)
        if s.astray is None:
            return s
        if not how.get('spare'):
            found.append(s)
    for s in found:
        if len(s.x):
            return s
    # It touches something wherever it stands: over the middle of its line,
    # or at the x given for it, kept in the panel.
    left, low, right, high = wordings[0][1]
    ink = np.vstack([p for p, _ in ground.ink[id(line)]])
    x = (ink[:, 0].min() + ink[:, 0].max()) / 2 if place[0] is None else place[0]
    x = np.clip(x, -left, max(ground.w - right, -left))
    y = ink[np.argmin(np.abs(ink[:, 0] - x)), 1] + _NAME_EDGE - low
    y = np.clip(y, -low, max(ground.h - high, -low))
    return found[0]._replace(
        x=np.array([x]), y=np.array([y]), gap=np.zeros(1), cost=np.zeros(1),
        astray=found[0].astray if place[0] is None else 'has no room at the place given for it')


def _settle(ground, line, spots, k, goal):
    """The height at which a name's gap comes nearest `goal`, within two
    points of its place `k`, whose distances were read off a grid of whole
    points: here they are measured, so that the names of a panel agree to a
    fraction of a point."""
    g, key = ground, id(line)
    left, low, right, high = spots.box
    dx, foot, head = spots.letters
    x, y = float(spots.x[k]), spots.y[k] + np.arange(-2, 2.01, 0.25)
    mx, my = (left + right) / 2, (low + high) / 2
    _, rival, centre = _seen(g, line, spots.letters, np.full(len(y), x), y, mx, my)
    ink = g.ink[key]
    if key in g.band and not g.band[key][1][centre][0]:
        ink = g.band[key][0]
    own = np.full((len(y), len(dx)), np.inf)
    for p, r in ink:
        p = p[np.abs(p[:, 0] - x) < (right - left) / 2 + 3 * goal]
        if len(p):
            # To the nearest edge of each column of letters, a point wide.
            across = np.maximum(np.abs((x + dx)[None, :, None] - p[:, 0]) - 0.5, 0)
            along = np.maximum(np.maximum((y[:, None] + foot)[:, :, None] - p[:, 1],
                                          p[:, 1] - (y[:, None] + head)[:, :, None]), 0)
            own = np.minimum(own, np.hypot(across, along).min(axis=2) - r)
    nearest = own.min(axis=1)
    around = (np.full(len(y), x + mx), y + my, (right - left) / 2 + g.pad[0], (high - low) / 2 + g.pad[1])
    ok = (_clear(g.marks, *around) & _clear(g.ruled, *around) & (nearest >= g.least)
          & (rival.min(axis=1) >= 1.5 * nearest)
          & (y + low >= _NAME_EDGE - 0.01) & (y + high <= g.h - _NAME_EDGE + 0.01))
    if not ok.any():   # a place given by hand, or one past the panel's edge
        return float(spots.y[k])
    # The common distance, once every letter is clear of the line; where a
    # place given by hand is too tight for that, as clear as it can be.
    short = np.maximum(g.touch - nearest, 0)
    ok &= short <= short[ok].min()
    return float(y[int(np.argmin(np.where(ok, np.abs(_name_gap(own) - goal), np.inf)))])
