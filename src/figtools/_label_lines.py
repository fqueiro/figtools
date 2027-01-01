"""Names at the ends of the lines, in the margin: `label_lines`."""

from functools import partial
from itertools import pairwise

import matplotlib as mpl
import numpy as np
from matplotlib.transforms import AffineDeltaTransform, Bbox

from . import _engine
from ._engine import (
    _defer,
    _make_room,
    _may_move,
    _set_lim,
    _stretched,
    _styled,
    _whole_figure,
)
from ._measure import (
    _away,
    _dot_reach,
    _frame_reach,
    _from_data,
    _has_place,
    _hits,
    _holds,
    _in_data,
    _margin_texts,
    _marked,
    _marker_reach,
    _marks,
    _name,
    _offsets,
    _Panel,
    _plotted_lines,
    _refuse_alike,
    _right_columns,
    _same_place,
    _settled_texts,
    _to_axes,
    _to_data,
    _wrapped,
    _x_at,
    _x_frac,
)
from ._save import TARGET_WIDTHS
from ._style import _Drawn, _text_size


def _spread(ys, gap, lo=0.0, hi=1.0):
    """Separate labels stacked too close, moving each as little as possible.

    Returns positions in the input order that keep the vertical order of the
    series, sit at least `gap` apart, one for all or one for each two
    neighbours from the lowest up, and stay inside [lo, hi]. A label with
    clear space around it does not move at all: the crowded runs are found
    by pooling adjacent violators (isotonic regression on the slack, what is
    left of each height less the gaps below it), and each run spreads
    centred on its own members. The alternative, pushing collisions apart
    and re-centring the whole block, would drag every label in the margin
    off its line whenever a cluster anywhere in the panel needed spreading,
    sprouting leaders on labels whose own space is not contested.
    """
    ys = list(ys)
    if len(ys) == 1:
        return [min(hi, max(lo, ys[0]))]
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    gaps = np.broadcast_to(np.asarray(gap, float), len(ys) - 1)
    # When the labels cannot all fit, every gap shrinks alike.
    if gaps.sum() > (room := max(hi - lo, 0.0)):
        gaps = gaps * (room / gaps.sum())
    below = np.append(0.0, np.cumsum(gaps))   # the gaps under each
    z = [ys[i] - below[k] for k, i in enumerate(order)]
    blocks = []   # [sum, count] per run, fitted means kept increasing
    for v in z:
        blocks.append([v, 1])
        while (len(blocks) > 1 and blocks[-2][0] / blocks[-2][1]
               >= blocks[-1][0] / blocks[-1][1]):
            s, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += n
    fit = [s / n for s, n in blocks for _ in range(n)]
    out = [f + b for f, b in zip(fit, below)]
    # Slide back inside the panel from each end; the gaps now fit it, so
    # neither pass can undo the other.
    out[0] = max(out[0], lo)
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + gaps[k - 1])
    out[-1] = min(out[-1], hi)
    for k in range(len(out) - 2, -1, -1):
        out[k] = min(out[k], out[k + 1] - gaps[k])
    res = list(ys)
    for k, i in enumerate(order):
        res[i] = float(out[k])
    return res


def _one_to_the_eye(a, b, tall, high):
    """The room two neighbouring labels, `tall` and `high`, need besides their
    own: half a line where they share a colour and one of them is on several
    lines, since 'Leaders' right above 'Ireland, / corrected' reads as one
    label of three lines."""
    lines = [len(t.get_text().split('\n')) for t in (a, b)]
    same = mpl.colors.same_color(a.get_color(), b.get_color())
    return 0.5 * max(tall / lines[0], high / lines[1]) if same and max(lines) > 1 else 0.0


def _starts(at, near, side, extra, white):
    """Where the labels start, in fractions of the panel width: `_LABEL_GAP`
    past where they belong, `at`, and farther for the sake of markers.

    The panel may go `extra` farther than usual to hold a marker
    (`_end_panel`), and a label that hangs past its edge goes with it. Nor
    does a label dodge what stands at its own line's end (`_away`), so it
    starts `white` past the markers there, whose boxes are `near`, one array
    for each label: they are as large in a narrow panel as in a wide one.
    Labels that belong at one x start together, whether their lines are
    marked or not.
    """
    if side == 'left':   # the mirror image
        turned = [np.column_stack([1 - b[:, 2], b[:, 1], 1 - b[:, 0], b[:, 3]]) for b in near]
        return [1 - s for s in _starts([1 - u for u in at], turned, 'right', extra, white)]
    # No less than the placement keeps between a label and the markers at the
    # other lines' ends (`_hits`).
    white = max(white, 0.007)
    starts = []
    for here, boxes in zip(at, near):
        start = here + _LABEL_GAP
        if extra and start >= 1 - extra:
            start = max(start, min(start + extra, 1 + _LABEL_GAP - _END_PAD))
        starts.append(max([start, *(boxes[boxes[:, 0] <= start, 2] + white)]))
    return [max(s for s, other in zip(starts, at) if abs(other - here) < 1e-6) for here in at]


def _past_frame(panel, starts, widths, side):
    """Where the labels start when the panel has a frame, or tick marks, on
    the side labelled, which the package's own style draws none of: at their
    `starts` when they have room before it, and `_FRAME_GAP` past it when they
    would be printed across it or against it. Labels that start together do
    so still."""
    reach = _frame_reach(panel.ax, side, panel.renderer)
    if reach is None:
        return starts
    across = panel.ax.get_window_extent().width
    gap = panel.renderer.points_to_pixels(_FRAME_GAP) / across
    past = 1 + reach / across + gap
    if side == 'left':   # the mirror image
        past = 1 - past
        met = {s for s, w in zip(starts, widths) if s > past and s - w < gap}
    else:
        met = {s for s, w in zip(starts, widths) if s < past and s + w > 1 - gap}
    return [past if s in met else s for s in starts]


def _past_bars(panel, ends, sizes, side, others=()):
    """Where the labels of lines that end at `ends` belong, in fractions of
    the panel width: there, or at the outer edge of the last bar for lines
    that end on that bar or in the group it is of.

    The panel holds the whole of the last bar (`_end_panel`), while the line
    ends in the middle of it: a label beside that point would be printed
    across the bar's edge, or start in the panel and hang over its edge. In a
    wide bar it may have room beside its line, above the bar and within the
    panel. Where all of them do, given their `sizes`, level with their lines
    and clear of each other, of `others` and of all that is drawn, they stay.
    """
    def turned(u):   # so that the side labelled is the one the fractions grow to
        return u if side == 'right' else 1 - u

    at, last, bars_drawn = [u for u, _ in ends], [], []   # last: the edges of the last bar of each set
    for ax in panel.axes:
        for bars in ax.containers:
            if not isinstance(bars, mpl.container.BarContainer) or bars.orientation != 'vertical':
                continue
            corners = [b.get_bbox().get_points() for b in bars if b.axes is ax and b.get_visible()]
            x, y = panel.inv.transform(ax.transData.transform(np.reshape(corners, (-1, 2)))).reshape(-1, 2, 2).transpose(2, 0, 1)
            bars_drawn += [Bbox(np.sort(np.column_stack(xy), axis=0)) for xy in zip(x, y)]
            x = np.sort(turned(x), axis=1)
            x = x[np.isfinite(x).all(axis=1) & (x[:, 0] < 1)]
            if len(x):
                x = x[np.argsort(x.sum(axis=1))]
                last.append((min(x[-1, 1], 1.0), x[-1, 0],
                             max([np.ptp(x[-1]), *np.diff(x.mean(axis=1)[-2:])]) / 2))
    if not last:
        return at
    edge, inner, reach = max(last)
    inner = min(x0 for x1, x0, _ in last if (x0 + x1) / 2 > (edge + inner) / 2 - reach)
    on = [i for i, u in enumerate(at) if inner - 1e-6 <= turned(u) < edge]

    def beside(i):
        """The label's box beside its line's end, or None when it does not
        fit in the panel there."""
        (_, y), (w, h), x0 = ends[i], sizes[i], turned(at[i]) + _LABEL_GAP
        return Bbox(np.sort([(turned(x0), y - h / 2), (turned(x0 + w), y + h / 2)], axis=0)) if x0 + w <= 1 else None

    def roomy():
        places = [beside(i) for i in on]
        if None in places:
            return False
        drawn, middles = panel.marker_boxes()
        return not any(any(box.overlaps(b) for b in bars_drawn)
                       or _hits(box, [*others, *(p for p in places if p is not box)], drawn[_away(middles, ends[i])],
                                panel.curves + panel.rules, shapes=panel.shapes) for i, box in zip(on, places))
    if on and not roomy():
        for i in on:
            at[i] = turned(edge)
    return at


def _refuse_rule(ax, line):
    """Raise ValueError for a labelled line drawn across the panel rather
    than in the units of the data (`axhline`): the panel's edge is where it
    ends, and the numbers there are shares of the panel, not values."""
    transform, name = line.get_transform(), line.get_label()
    if _from_data(transform, ax):
        return
    if transform is ax.get_yaxis_transform(which='grid'):
        instead = f'draw it with refline(ax, y, {name!r}), which names it in place'
    elif transform is ax.get_xaxis_transform(which='grid'):
        instead = f"draw it with refline(ax, x, {name!r}, axis='x'), which names it in place"
    else:
        instead = 'draw it between two points of the data with ax.plot, or give it no label'
    raise ValueError(f'label_lines: {name!r} is a rule drawn across the panel, with no end '
                     f'in the data to name it at; {instead}')


def _refuse_placeless(ax, names, ends, side):
    """Raise ValueError when one of the lines `names` ends where an axis has
    no place: 0 on a log scale, which would put the label hundreds of panels
    away. Asked at every draw too, as the scale may be set last."""
    verb, which = ('end', 'last') if side == 'right' else ('start', 'first')
    for name, end in zip(names, ends):
        for letter, axis, v in zip('xy', (ax.xaxis, ax.yaxis), end):
            if not _has_place(axis, v):
                scale = axis.get_scale()
                raise ValueError(
                    f'label_lines: series {name!r} {verb}s at ({end[0]:g}, {end[1]:g}), and the {letter}-axis, '
                    f'on a {scale} scale, has no place for {v:g}; {verb} the line at its {which} '
                    + ('positive value' if scale == 'log' else 'value that has one'))


def _place(renderer, ax, anns, names, ends, fixed, gap, wrap, side='right', x=None, framed=False):
    """Position every direct label on one `side` of `ax`, at the `ends` of
    the lines `names` or all at `x`; return whether anything moved. With
    `framed` they keep clear of the panel's frame (`_past_frame`).

    Two things have to be true of a finished label: it does not sit on another
    label, and it does not sit on a plotted line. Both are properties of the
    drawn figure, not of the data, so this runs at draw time (when the axes box
    has its final size, after the layout engine has run) and recomputes from
    the anchors each pass, which makes it idempotent and safe to re-run on any
    later draw.
    """
    _refuse_placeless(ax, names, ends, side)
    moved, extra = _end_panel(ax, side)
    panel = _Panel(ax, renderer)
    panel_size = ax.get_window_extent().size / (ax.figure.dpi / 72)   # in points
    drawn, middles = panel.marker_boxes(size=0)
    anchors = _to_axes(ax, ends)
    # Wrapping first, from each label's original text, because it changes
    # the boxes everything below is measured from; it depends on the figure
    # width, so the paper and slide renders each get their own answer.
    rewrapped = False
    if wrap is not None:
        cap = wrap * ax.figure.bbox.width
        for ann in anns:
            text = _wrapped(renderer, ann, ann._figtools_text, cap)
            if text != ann.get_text():
                ann.set_text(text)
                rewrapped = True
    # The gap between a line's end and its label is measured on screen, so
    # where the label stands in the data follows the limits.
    sizes = [panel.box(a).size for a in anns]
    at = (_past_bars(panel, [(float(u), float(v)) for u, v in anchors], sizes, side, panel.taken(fixed))
          if x is None else [_x_frac(ax, x)] * len(anchors))
    near = [drawn[~_away(middles, a)] for a in anchors]
    starts = _starts(at, near, side, extra, white=2 / panel_size[0])
    hops = np.zeros(len(starts))   # how far past its place the frame sends each, in points
    if framed and x is None:
        past = _past_frame(panel, starts, [w for w, _ in sizes], side)
        hops, starts = np.abs(np.subtract(past, starts)) * panel_size[0], past
    for ann, start in zip(anns, starts):
        px, py = ann.get_position()
        if abs(_x_frac(ax, px) - start) > 1e-6:
            ann.set_position((_x_at(ax, start), py))
            moved = True
    boxes = [panel.box(a) for a in anns]
    heights = [b.height for b in boxes]

    # Where each box sits relative to its text position, so a candidate
    # position can be tested by translating the box already measured.
    pos = _to_axes(ax, [a.get_position() for a in anns])
    off = [(b.x0 - p[0], b.y0 - p[1]) for b, p in zip(boxes, pos)]

    want = [float(a[1]) for a in anchors]
    xf = [float(a[0]) for a in anchors]

    # A series finishing within a tenth of the panel width of the right edge
    # belongs to the margin group and is spread against the rest of it; one
    # stopping earlier is labelled where it actually ends, since dragging it
    # to the margin would strand it in the middle of the data. On the left,
    # the same holds of the series' starts. One sent past the panel's frame
    # stands in the margin whatever its line does.
    if side == 'right':
        xmax = max(xf)
        at_edge = [i for i, v in enumerate(xf) if v >= xmax - 0.1 or hops[i]]
    else:
        xmin = min(xf)
        at_edge = [i for i, v in enumerate(xf) if v <= xmin + 0.1 or hops[i]]

    # The separation that actually clears two labels is the height of half of
    # each, which is measurable; `gap` only raises that floor. Deriving it
    # beats hand-tuning per figure, and taking it pair by pair gives a label
    # of three lines the room it needs without setting the others apart.
    # It must cover what the ladder's floor below demands (the two halves plus
    # the collision pad), or the spread's own rungs trip the floor and every
    # label bumps a full dodge step, double-spacing the ladder: 1.15 times
    # covers it at text sizes near the default, 0.007 more at small ones.
    at_edge.sort(key=lambda i: want[i])
    halves = [heights[i] / 2 for i in at_edge]
    lo, hi = halves[0] + 0.012, 1 - halves[-1] - 0.012
    gaps = np.array([max(1.15 * (a + b), a + b + 0.007) for a, b in pairwise(halves)])
    apart = np.array([_one_to_the_eye(anns[i], anns[j], heights[i], heights[j]) for i, j in pairwise(at_edge)])
    ends_at = np.array([want[i] for i in at_edge])
    spread = _spread(ends_at, np.maximum(gaps, gap or 0.0), lo=lo, hi=hi)
    if apart.any():
        # Only where it gives no name a leader it did not need, and takes one
        # that has a leader no more than another half of its height away.
        wider = np.maximum(gaps + apart, gap or 0.0)
        wide, tall = np.array(_spread(ends_at, wider, lo=lo, hi=hi)), 2 * np.array(halves)
        now, then = np.abs(spread - ends_at) / tall, np.abs(wide - ends_at) / tall
        if wider.sum() <= hi - lo and (then <= np.where(now > 1.5, now + 0.5, 1.5)).all():
            spread = wide.tolist()
    for i, f in zip(at_edge, spread):
        want[i] = f

    blocked = panel.taken(fixed)
    dots, centres = panel.marker_boxes()

    def rect(i, y):
        return Bbox.from_bounds(pos[i][0] + off[i][0], y + off[i][1],
                                boxes[i].width, heights[i])

    def obstacles(i):
        # The label's own line runs right up to the anchor it is placed
        # against, so that stretch is not something to dodge, nor is a
        # marker there.
        return dots[_away(centres, anchors[i])], [c[_away(c, anchors[i])] for c in panel.curves]

    def walls(i):
        # Nor is a shape holding the line's end, such as the line's band.
        return [s for s in panel.shapes if not _holds(s, anchors[i])]

    def dodge(i, floor):
        """The height nearest the wanted one, on either side of it, where the
        label is clear of everything and above `floor`; None if none is."""
        step = max(heights[i] * 1.05, 0.028)
        (marks, near), own = obstacles(i), walls(i)
        for dy in [0.0] + [s * k * step for k in range(1, 13) for s in (1, -1)]:
            y = want[i] + dy
            if (y - heights[i] / 2 >= floor and y + heights[i] / 2 <= 0.995
                    and not _hits(rect(i, y), blocked, marks, near, shapes=own)):
                return y
        return None

    final = list(want)
    # Margin labels first: they are already spread, so they settle at their
    # own height and become obstacles for the free-floating ones. They go
    # bottom-to-top, each barred from dipping below the top of the one just
    # placed, because the ladder's vertical order is the pairing with the
    # line ends: a free dodge could clear an obstacle by leaping over a
    # neighbour, leaving every label readable but the ladder ordered unlike
    # the lines. When nothing above the floor is clear, the label settles at
    # the floor and any remaining overlap is left for `collisions` to
    # report, which fails loudly where a swapped ladder would not.
    floor = -np.inf
    for i in sorted(at_edge, key=lambda i: want[i]):
        lo = max(floor, 0.005)
        clear = dodge(i, lo)
        final[i] = max(want[i], lo + heights[i] / 2) if clear is None else clear
        blocked.append(rect(i, final[i]))
        floor = final[i] + heights[i] / 2 + 0.006
    for i in range(len(anns)):
        if i in at_edge:
            continue
        clear = dodge(i, 0.005)
        final[i] = want[i] if clear is None else clear
        blocked.append(rect(i, final[i]))

    for i, ann in enumerate(anns):
        if abs(final[i] - pos[i][1]) > 1e-3:
            moved = True
        ann.set_position((ann.get_position()[0],
                          float(_to_data(ax, [(pos[i][0], final[i])])[0][1])))
        # A leader earns its ink only once the label sits clearly away from
        # its line end, beyond 1.5 of its own height: closer than that, the
        # word's colour and the ladder's order already carry the pairing,
        # and a threshold under a label height would sprout stubs on labels
        # still level with their lines.
        show = (abs(final[i] - anchors[i][1]) > 1.5 * heights[i]
                or bool(hops[i] > 1.5 * heights[i] * panel_size[1]))
        # It stops short of the line's end, and of the marker there.
        mine = np.abs(middles - anchors[i]).max(axis=1, initial=0) < 1e-6
        short = max(3.0, ((middles - drawn[:, :2])[mine] * panel_size).max(initial=0) + 1)
        if show != ann.arrow_patch.get_visible() or (show and abs(short - ann.arrow_patch.shrinkB) > 0.1):
            moved = True
        ann.arrow_patch.set_visible(show)
        ann.arrow_patch.shrinkB = short
    return moved or rewrapped


# How far past the last point the panel ends, as a fraction of the data's
# x-span: enough for a round line cap, which the panel edge would otherwise
# cut through the middle, as it would a marker, whose room is measured
# (`_end_panel`). A label starts `_LABEL_GAP` of the panel width past its line
# end, which puts a margin label just beyond the panel edge and an
# early-ending one just past where its line stops, or past the marker there
# (`_starts`) or the last bar (`_past_bars`). Both are distances on screen (see `_x_frac`), so a log axis
# gets the same pad and gap as a linear one.
_END_PAD = 0.012
_LABEL_GAP = 0.018


# How far a label stands off the panel's frame, or the tick marks on it, in
# points: about the room between two letters and a word's space.
_FRAME_GAP = 3


def _widened_by_hand(ax):
    """Whether the x-limits are neither the ones a helper set nor what
    autoscaling gives, though the axis autoscales: `set_xticks` and
    `set_xbound` widen the limits and leave autoscaling on. Asked only after a
    helper has set the limits, since ticks chosen before do not hold the
    panel past its data. Turning the axis round widens nothing."""
    now = tuple(ax.get_xlim())
    limits, _ = getattr(ax, '_figtools_xlim', (now, False))
    if sorted(now) == sorted(limits):
        return False
    # Of axes sharing x, with margins of their own, any may have scaled it.
    for a in ax.get_shared_x_axes().get_siblings(ax):
        if _autoscaled(a) == sorted(now):
            return False
    return True


def _autoscaled(ax):
    """The x-limits autoscaling would give, in order, the limits left as
    they are."""
    now = ax.get_xlim()
    ax.autoscale_view(scalex=True, scaley=False)
    then = sorted(ax.get_xlim())
    ax.set_xlim(now, auto=None)
    return then


def _hold_ticks(ax, side):
    """Remember, as `label_lines` starts on one `side`, whether ticks the
    author chose hold the panel's other end past the data: matplotlib
    forgets that when the next series is drawn. The end labelled is held by
    none, here or in the panels sharing the axis."""
    if not hasattr(ax, '_figtools_held'):
        (left, right), (lo, hi) = ax.get_xlim(), _autoscaled(ax)
        if left > right:
            lo, hi = hi, lo
        along = partial(_x_frac, ax)
        ax._figtools_held = {'left': left if along(left) < along(lo) - 1e-6 else None,
                             'right': right if along(right) > along(hi) + 1e-6 else None}
    for a in ax.get_shared_x_axes().get_siblings(ax):
        getattr(a, '_figtools_held', {})[side] = None


def _line_x(ax, line):
    """The x values a line is plotted at, in the units of the data: none for
    a rule, nor for an unlabelled line that is not in those units. A labelled
    one shifted by some pixels, as lines are moved apart, is where its data
    are."""
    transform = line.get_transform()
    if isinstance(line, mpl.lines.AxLine):   # a slanted rule, its points of no meaning
        return np.empty(0)
    xy = np.asarray(line.get_xydata(), float)
    if _in_data(transform, ax):
        if transform is not ax.transData:   # shifted in the data's units
            xy = (transform - ax.transData).transform(xy)
    elif any(transform.contains_branch_seperately(ax.transData)) or _name(line) == 'unlabelled':
        return np.empty(0)
    return xy[np.isfinite(xy).all(axis=1), 0]


def _ends(ax, x):
    """The least and the greatest of the `x` values, of those the axis has a
    place for: a log axis has none for 0, and would put it far to the left."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]

    def shown(lo, hi):
        return tuple(ax.xaxis.limit_range_for_scale(lo, hi)) == (lo, hi)

    if len(x) and not shown(x.min(), x.max()):
        x = np.array([v for v in np.unique(x) if shown(v, v)])
    return [float(x.min()), float(x.max())] if len(x) else []


def _marks_across(ax, centres, reach):
    """Of markers given by their centres and how far they reach from there
    (left, below, right, above), in pixels: where each stands along x, in the
    units of the data, and the room it takes to the left and to the right, as
    shares of the panel's width. A row each, those above or below the panel
    left out."""
    panel, reach = ax.get_window_extent(), np.broadcast_to(reach, (len(centres), 4))
    at = ax.transData.inverted().transform(centres)[:, 0]
    seen = (np.isfinite(at) & (centres[:, 1] + reach[:, 3] > panel.y0)
            & (centres[:, 1] + reach[:, 1] < panel.y1))
    hair = 0.5 * ax.figure.dpi / 72   # the marker's own edge blurs into the pixel next to it
    return np.column_stack([at, (hair - reach[:, 0]) / panel.width, (hair + reach[:, 2]) / panel.width])[seen]


def _x_reach(ax):
    """The x values the data on `ax` reach, as plotted: the two ends of each
    line, scatter, band, bar, stroke and image, labelled or not, background
    curves included; those of the labelled lines alone; and the markers the
    panel's edge would cut (`_marks_across`). Rules, shaded spans, strokes
    across the panel and arrows mark places on it rather than fill it with
    data, and are left out."""
    if _engine._reached is not None and ax in _engine._reached:
        return _engine._reached[ax]
    ax.get_ylim()   # has matplotlib apply an autoscale it has pending
    out, named, marks, labelled = [], [], [np.empty((0, 3))], _plotted_lines(ax)
    point = ax.figure.dpi / 72
    for ln in ax.get_lines():
        ends = _ends(ax, _line_x(ax, ln)) if ln.get_visible() else []
        out += ends
        named += ends if ln in labelled else []
        if ends and _marked(ln) and ln.get_clip_on():
            marks.append(_marks_across(ax, ln.get_transform().transform(_marks(ln)), _marker_reach(ln) * point))
    for coll in ax.collections:
        if not coll.get_visible():
            continue
        if _in_data(coll.get_offset_transform(), ax):   # markers, arrows
            at = _offsets(coll)
            out += _ends(ax, at[np.isfinite(at).all(axis=1), 0])
            if isinstance(coll, mpl.collections.PathCollection) and len(at) and coll.get_clip_on():
                edge = max(coll.get_linewidths(), default=0) / 2 if len(coll.get_edgecolor()) else 0
                marks.append(_marks_across(ax, coll.get_offset_transform().transform(at), _dot_reach(coll, len(at))
                                           + np.array([-1, -1, 1, 1]) * edge * point))
        elif isinstance(coll.get_offset_transform(), AffineDeltaTransform):
            out += list(ax.dataLim.intervalx)   # `hexbin`, whose cells only the axes know
        elif _in_data(coll.get_transform(), ax):
            out += list(coll.get_datalim(ax.transData).intervalx)
    for pa in ax.patches:
        # An arrow's outline, that of one joining two panels above all, is
        # worked out on the screen, and moves with the limits set from it.
        if not pa.get_visible() or isinstance(pa, mpl.patches.FancyArrowPatch):
            continue
        if (isinstance(pa, mpl.patches.Rectangle) and not pa.get_angle()
                and mpl.artist.Artist.get_transform(pa) is ax.transData
                and isinstance(pa.get_x(), (int, float))):   # a bar, of which there may be many
            out += [pa.get_x(), pa.get_x() + pa.get_width()]
        elif _in_data(pa.get_transform(), ax):
            out += list(pa.get_path().get_extents(pa.get_transform() - ax.transData).intervalx)
    for im in ax.images:
        if im.get_visible() and _in_data(im.get_transform(), ax):
            out += list(im.get_extent()[:2])
    found = _ends(ax, out), _ends(ax, named), np.vstack(marks)
    if _engine._reached is not None:
        _engine._reached[ax] = found
    return found


def _end_panel(ax, side):
    """End the panel a hair past the data, or begin it a hair before them on
    the left `side`, unless the x-limit was set by hand; return whether the
    limit moved, and how much farther than a hair the panel goes for the sake
    of a marker, as a share of its width.

    Matplotlib's autoscale pads the data by 5% on each side, and a label hung
    past the last point would straddle that strip: gridlines under its first
    letters, the rest in the margin. So while the x-axis is still autoscaling
    the right-hand limit as drawn (the smaller value on an inverted axis)
    moves to the data end plus `_END_PAD` of the labelled lines' span,
    measured on screen, and the grid stops with the data. Where a marker
    there reaches farther, which is a matter of points and not of a share of
    the panel, the limit moves to hold the whole of it. The data are
    everything plotted (`_x_reach`), so a scatter or an unlabelled line that
    runs past the labelled ones is not cut off with them. A limit set by
    hand is the figure's own decision (a horizon drawn past the data) and
    stays, and so do limits that an equal aspect stretches past the data and
    ends held by ticks the author chose (`_hold_ticks`). Data at a single x
    have no end to move the limit to, and keep the room matplotlib gives
    them. Shared x-axes are treated as one: every panel ends where the data
    of the longest do, with the room the largest marker there takes in the
    narrowest. The left side is the mirror image.

    Run at every draw, since the axis goes on autoscaling: what is plotted
    after the labels moves the end, and brings the padding back with it.
    """
    if _stretched(ax) or not _may_move(ax, 'x') or _widened_by_hand(ax):
        return False, 0.0
    along = partial(_x_frac, ax)
    found = [_x_reach(a) for a in ax.get_shared_x_axes().get_siblings(ax)]
    reach, named = ([x for f in found for x in f[k]] for k in (0, 1))
    if not named:   # the lines were hidden or taken off after being labelled
        return False, 0.0
    last, first, out, other = (max, min, 1, 'left') if side == 'right' else (min, max, -1, 'right')
    end = along(last(reach, key=along))
    # The labelled lines' span, or that of all the data where the labelled
    # are points in one place, as of a single year.
    span = next((s for xs in (named, reach) if (s := abs(end - along(first(xs, key=along))))), 0)
    if not span:
        return False, 0.0
    edges = dict(zip(('left', 'right'), ax.get_xlim()))
    for which, farther in (('left', min), ('right', max)):
        held = ax._figtools_held[which]
        if held is not None:
            edges[which] = farther(edges[which], held, key=along)
    # Measured from the panel's other edge, which stays. A marker takes a
    # share of the panel's width whatever the limits, so for it to fit, the
    # panel is 1 / (1 - share) times as wide as the way to the marker's middle.
    base = along(edges[other])
    marks = np.vstack([f[2] for f in found])
    way = out * (_to_axes(ax, np.column_stack([marks[:, 0], np.full(len(marks), ax.get_ylim()[0])]))[:, 0] - base)
    share = marks[:, 2 if side == 'right' else 1].clip(max=0.5)   # a panel not laid out yet may be any size
    near = np.abs(way - out * (end - base)) < 1   # a zero on a log axis stands hundreds of panels away
    hair = out * (end - base) + _END_PAD * span
    width = (way / (1 - share))[near].max(initial=hair)
    edges[side] = _x_at(ax, base + out * width)
    moved = abs(along(edges['left'])) >= 1e-6 or abs(along(edges['right']) - 1) >= 1e-6
    if moved:
        _set_lim(ax, 'x', edges['left'], edges['right'])
    return moved, 1 - hair / width


def _among_numbers(ax, texts, ends, x, fontsize, wrap):
    """What y-axes write to the right of the panel in the columns where the
    labels `texts`, at the `ends` of the lines or at `x`, would stand: nothing
    when the labels have room in the panel, or stand past the axis.

    The layout still changes the panel's size, and `save` the figure's, so the
    room, a share of the panel, is taken for a fifth more than it is now: this
    finds the labels that have none whatever the size, and `collisions` those
    that turn out to have too little. So it asks at the width the figure has
    and at those `save` writes, and a name with room at one of them has room.
    """
    columns = _right_columns(ax)
    if not columns:
        return []
    fig = ax.figure.figure
    renderer = fig._get_renderer()
    white, panel = renderer.points_to_pixels(3), _Panel(ax, renderer)
    anchors, now = [(float(u), float(v)) for u, v in _to_axes(ax, ends)], fig.bbox.width

    def struck(width):
        """Those in the way in a figure `width` pixels wide, in which a name
        wraps to fit and the axis stands as far from the panel as now."""
        sizes, across = [], ax.bbox.width * width / now
        for text in texts:
            label = mpl.text.Text(0, 0, text, fontsize=fontsize, figure=fig)
            if wrap is not None:
                label.set_text(_wrapped(renderer, label, label.get_text(), wrap * width))
            sizes.append(label.get_window_extent(renderer).size)
        at = (_past_bars(panel, anchors, [s / (across, ax.bbox.height) for s in sizes], 'right') if x is None
              else [_x_frac(ax, x)] * len(ends))
        starts = [1.2 * (u + _LABEL_GAP - 1) * across for u in at]
        return [t for written, x0, x1 in columns for t in written
                if any(start - white < x1 - ax.bbox.x1 and start + w + white > x0 - ax.bbox.x1
                       for start, (w, _) in zip(starts, sizes))]
    return min(map(struck, {now, *(inches * fig.dpi for inches in TARGET_WIDTHS.values())}), key=len)


def label_lines(ax, fontsize=None, gap=None, x=None, texts=None, wrap=0.2, side='right'):
    """Label each data line at its right-hand end, in the line's own colour,
    or at its left-hand start.

    Replaces `ax.legend()`. Call it once per axes, after plotting every
    series, or once for each `side` (below); a second call for the same side
    is an error. Places one coloured label per line
    just past the end of the line that is rightmost as drawn (its last
    finite point when x runs left to right, its first on an inverted
    axis), hanging in the figure margin beyond the panel: the panel stays
    the data region, the grid stops with the data, and the layout engine
    reserves the space the labels need (below). While the x-axis is
    still autoscaling the panel is ended a hair past the data, whatever they
    are drawn as (lines, points, bars, bands), and past the whole of a marker
    there, since autoscale's own padding would leave the labels straddling
    the panel edge; limits set by hand are kept, and if they run past the
    data the labels sit inside the panel at their line ends. Panels sharing
    the x-axis end at the data of the longest. The gap between a line end and
    its label is a fixed share of the panel width on screen, on a log axis as
    on a linear one, or what it takes to clear the marker there, or the whole
    of the last bar for a line that ends at it. Under a style that draws a
    frame or tick marks on that side, a label that would meet them starts
    past them, with a hairline leader when that takes it well off its line.

    The space in the margin is made by matplotlib's constrained layout,
    which `setup` turns on for every figure. Under another style this call
    turns it on, for its figure alone, if no layout was chosen for that
    figure. One that was is left as it is: another engine, such as 'tight';
    none, by `layout='none'` as the figure is created; an axes box placed by
    hand (`fig.add_axes`, `ax.set_position`); margins set by hand
    (`subplots_adjust`, or `left` and the like in `gridspec_kw`). The labels
    then have the margin there is, and `collisions` reports one that runs
    off the figure. Once the layout is on, `subplots_adjust` warns and
    changes nothing, so set margins before this call. Matplotlib keeps no
    record of `layout='none'` for a figure made without pyplot, or before
    the package was imported: place the boxes of such a figure by hand too.

    Labels are spread apart by the measured heights of each two neighbours,
    so one on three lines sets none but those beside it apart, and moved
    clear of anything they would otherwise sit on: another label, a
    reference-line or shaded-band annotation, or a plotted line. The margin
    labels always read top-to-bottom in the order the lines end, so the
    ladder itself carries the pairing; a label moved clearly off its own line
    (beyond one and a half times its height) gets a hairline leader back to
    it.

    A series whose end the axes limits clip off is an error: its anchor sits
    outside the panel, and the figure's limits are what need fixing. So is
    one that ends at a value the axis has no place for, such as 0 on a log
    scale, which a scale set after the labels raises as the figure is drawn;
    and so is a labelled rule (`axhline`), which ends only with the panel:
    draw it with `refline`, which names it in place.

    A label wider than `wrap` of the figure width would take that width from
    the panel, so it is broken at spaces into the fewest lines (up to three)
    that fit, cut as evenly as possible. The decision is made at every draw,
    so the paper and slide renders each get their own answer. A label broken
    by hand (with a newline in it) or holding a formula (a `$`) is kept as
    written; `wrap=None` turns this off.

    `gap` sets a minimum separation (axes fraction) over the measured one, for
    the occasional figure that wants the labels further apart than they
    strictly need to be. `texts` overrides the labels; `x` forces a common
    label position. The labels are placed anew at every draw, across as well
    as up, so moving one afterwards has no effect: `x` is what sets their
    column. To write the lines' end values here and their names
    beside the lines, call `label_lines_inside` as well and pass the values
    as `texts`.

    `side='left'` does all of this at the lines' starts, the ends leftmost
    as drawn: the labels hang in the left margin, right-aligned against the
    lines, and the panel begins a hair before the data. With values as
    `texts` it writes the lines' first values, beside or without a call for
    the right-hand side:

        ft.label_lines(ax, texts=first, side='left')
        ft.label_lines(ax, texts=last)

    A second axis that writes its scale in the right margin (`twinx`,
    `secondary_yaxis`) leaves the labels no room there, so the call is an
    error, unless they stand elsewhere: in the panel, where the lines end
    before it or a limit set by hand makes room, or past the numbers, at `x`.
    `collisions` reports a label that stands among the numbers all the same,
    as where the axis is made afterwards or the room is too small on a slide.
    Of two axes laid over each other, each can be labelled: the labels written
    second keep clear of the first.

    The left margin is the y-axis's, whose tick labels the values stand in
    for, so while the y-axis writes anything there the call is an error;
    hide the tick labels with `ax.tick_params(labelleft=False)`, which keeps
    the grid, or `ax.set_yticks([])`, which drops it. To keep the axis, make
    room for the labels between it and the lines by setting the left-hand
    limit by hand; `collisions` reports a label that still meets the axis.
    Each line is named once, so without `texts` a second side is an error.

    Each label names its line by colour, so two lines drawn alike (one
    colour, one line style, one marker) are an error: past the seventh
    series the colour cycle comes round again. A line dashed or marked in
    another series' colour is told apart by its dashes or markers.

    Returns the labels.
    """
    if side not in ('left', 'right'):
        raise ValueError(f"label_lines: side must be 'left' or 'right', not {side!r}")
    fontsize = _text_size() if fontsize is None else fontsize
    # A second call would label every line again, and its labels would
    # dodge the first call's, so the figure would pass `collisions` with
    # each series named twice.
    sides = getattr(ax, '_figtools_labelled', ())
    if side in sides:
        raise ValueError(f'label_lines: this axes is already labelled on the {side}; '
                         'call label_lines once per side of an axes, after '
                         'plotting every series')
    lines = _plotted_lines(ax)
    if not lines:
        raise ValueError('label_lines: no labelled lines on this axes')
    if texts is not None and len(texts) != len(lines):
        raise ValueError(f'label_lines: {len(texts)} texts for '
                         f'{len(lines)} lines')
    # The names inside the panel, or on the other side, do the naming, so the
    # margin is free for something else, such as the lines' end values, but
    # not for the names again.
    labels = {ln.get_label() for ln in lines}
    if texts is None and any(getattr(t, '_figtools_beside', False)
                             or getattr(t, '_figtools_text', None) in labels for t in ax.texts):
        raise ValueError('label_lines: these lines are already named, inside the '
                         'panel or on its other side, and each would be named '
                         'twice; pass texts= to write something else here, such '
                         "as the lines' first or last values")
    for ln in lines:
        _refuse_rule(ax, ln)
    _refuse_alike(lines, 'label_lines')

    ends = []
    for ln in lines:
        # where the line is plotted: positions for category names, the
        # axis's own units for dates
        xd = np.asarray(ln.get_xdata(orig=False), float)
        yd = np.asarray(ln.get_ydata(orig=False), float)
        ok = np.isfinite(xd) & np.isfinite(yd)
        if not ok.any():
            raise ValueError(f'label_lines: series {ln.get_label()!r} is empty')
        # The end labelled is the one rightmost as drawn: the last point of
        # a series stored left to right, the first of one stored the other
        # way round or drawn on an inverted axis. Ties go to the last. On
        # the left it is the other one, the leftmost, ties to the first.
        k = np.flatnonzero(ok)
        j = (max((k[-1], k[0]), key=lambda i: _x_frac(ax, xd[i])) if side == 'right'
             else min((k[0], k[-1]), key=lambda i: _x_frac(ax, xd[i])))
        ends.append((xd[j], yd[j]))
    names = [ln.get_label() for ln in lines]
    _refuse_placeless(ax, names, ends, side)

    def quoted(texts):
        texts = [' '.join(t.get_text().split()) for t in texts]
        return ', '.join(map(repr, texts[:3])) + (', ...' if len(texts) > 3 else '')

    # Said before anything is drawn. On the left a limit set by hand may leave
    # the labels room, and it is for `collisions` to see whether it does.
    taken = ([t for a in _same_place(ax) for t in _margin_texts(a, side)]
             if side == 'left' and _may_move(ax, 'x') else [])
    if taken:
        raise ValueError(
            f'label_lines: the y-axis writes in the left margin ({quoted(taken)}), where '
            "side='left' puts its labels. Hide the tick labels, which values at "
            "the lines' starts replace, with ax.tick_params(labelleft=False), or "
            'with ax.set_yticks([]) to drop the grid too, and leave out '
            'ax.set_ylabel; or keep the axis and make room for the labels between '
            'it and the lines with ax.set_xlim(left=...)')

    limits = ax.get_xlim()
    _hold_ticks(ax, side)
    moved, _ = _end_panel(ax, side)
    taken = _among_numbers(ax, names if texts is None else texts, ends, x, fontsize, wrap) if side == 'right' else []
    if taken:
        if moved:
            _set_lim(ax, 'x', *limits)
        raise ValueError(
            f'label_lines: a y-axis writes in the right margin ({quoted(taken)}), where the '
            'labels go. Name the lines in the panel, with label_lines_inside or key; '
            'hide what the axis on the right writes, with '
            'tick_params(labelright=False) on its axes; or write the labels before the '
            'axis, in room made with ax.set_xlim(right=...), or past it, at x=')

    # A line whose end the limits clip off cannot be labelled at its end:
    # the anchor sits outside the panel and the label would name a line that
    # visibly stops somewhere else. That is a limits problem in the calling
    # figure, raised as one rather than papered over.
    xlo, xhi = sorted(ax.get_xlim())
    ylo, yhi = sorted(ax.get_ylim())
    for ln, (xe, ye) in zip(lines, ends):
        if not (xlo <= xe <= xhi and ylo <= ye <= yhi):
            raise ValueError(
                f'label_lines: series {ln.get_label()!r} '
                f'{"ends" if side == "right" else "starts"} at '
                f'({xe:g}, {ye:g}), outside the axes limits; widen the '
                'limits or drop the series')

    # Anything already annotated on this axes is furniture the labels have to
    # avoid, so capture it before adding any of our own. The y-range is left
    # to autoscale: placement re-solves from the data anchors at every draw,
    # so a rule or a sibling panel's series added later just widens it.
    fixed = _settled_texts(ax)
    _make_room(_whole_figure(ax))

    ax._figtools_labelled = (*sides, side)
    out = 1 if side == 'right' else -1
    anns = []
    for i, (ln, (xe, ye)) in enumerate(zip(lines, ends)):
        # relpos attaches the stroke to the label's near edge. Aimed at the
        # centre of the text box, as matplotlib's default is, a leader to a
        # label in the margin ladder would run under any word sitting
        # between it and its line end; attached to the edge, it stays in
        # the gutter beside the column.
        leader = {'arrowstyle': '-', 'color': ln.get_color(), 'lw': 0.6,
                  'alpha': 0.55, 'shrinkA': 0, 'shrinkB': 3,
                  'relpos': (0 if side == 'right' else 1, 0.5),
                  'connectionstyle': 'arc3,rad=0'}
        start = _x_frac(ax, x if x is not None else xe) + out * _LABEL_GAP
        ann = ax.annotate(
            texts[i] if texts is not None else ln.get_label(),
            xy=(xe, ye),
            xytext=(_x_at(ax, start), ye),
            color=ln.get_color(), fontsize=fontsize,
            va='center', ha='left' if side == 'right' else 'right',
            clip_on=False, annotation_clip=False, arrowprops=leader,
        )
        ann.arrow_patch.set_visible(False)
        setattr(ann, f'_figtools_{side}', True)   # shares that margin with a y-axis (`collisions`)
        # The text as given: wrapping is re-decided from it at every draw,
        # so a label wrapped at one size can go back to one line at another.
        ann._figtools_text = ann.get_text()
        anns.append(ann)

    # Settled here, as the sizes and colours are, since the figure may be drawn
    # once other settings are in force, as after a `style` block.
    _defer(ax, partial(_place, ax=ax, anns=anns, names=names, ends=ends, fixed=fixed, gap=gap,
                       wrap=wrap, side=side, x=x, framed=not _styled()))
    return _Drawn(anns)
