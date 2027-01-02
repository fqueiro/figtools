"""What a drawn panel holds: lines, strokes, markers, shapes and texts, for the
helpers to place labels clear of and for the check to test them against.

`_Panel` reads it, in fractions of the panel. Beside it stand the tests of a
label against what was read, the breaking of a label into lines, and the
grids of points in which `label_area` and `label_lines_inside` look for room.
"""

from functools import cached_property
from itertools import combinations, pairwise
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib.path import Path
from matplotlib.transforms import Bbox


def _plotted_lines(ax):
    """Data lines on `ax`: those given a label and not switched off, in draw
    order.

    Reference lines from `axhline`/`axvline` and helper artists carry no
    label (matplotlib prefixes theirs with '_'), so labelling by opting in is
    what separates data from furniture.
    """
    return [ln for ln in ax.get_lines()
            if ln.get_visible() and ln.get_label() and not ln.get_label().startswith('_')]


def _data_lines(ax):
    """Every line drawn in data space, whether or not it carries a label.

    What a label must not sit on is any plotted line, and a single-series
    panel never labels its line: there is nothing to tell it apart from. The
    rules from `axhline`/`axvline` are drawn in a blended transform instead,
    which is what separates data from furniture here.
    """
    return [ln for ln in ax.get_lines()
            if _from_data(ln.get_transform(), ax) and len(ln.get_xdata()) > 1
            and not getattr(ln, '_figtools_refcurve', False)]


def _in_data(transform, ax):
    """Whether an artist is drawn in the units of the data along both axes.
    A rule, a span or a stroke across the panel is so along one, or none."""
    return transform is ax.transData or all(transform.contains_branch_seperately(ax.transData))


def _from_data(transform, ax):
    """Whether an artist stands where the data put it along both axes
    (`_in_data`), or is then moved some points from there, as series that
    would cover one another are set apart (`offset_copy`)."""
    return _in_data(transform, ax) or any(
        start is ax.transData for start, _ in transform._iter_break_from_left_to_right())


def _and_insets(axes):
    """Those of the axes that are shown, and the axes drawn inside them
    (`inset_axes`). A secondary axis is another scale of its axes, and none
    itself."""
    shown = [ax for ax in axes if ax.get_visible()]
    for ax in shown:
        shown += [a for a in ax.child_axes if a.get_visible() and isinstance(a, mpl.axes.Axes)]
    return shown


def _same_place(ax):
    """The axes drawn where `ax` is, itself first: the one `twinx` lays over
    it for a second scale, or one laid there by hand. A label in any of them
    stands on what they all show."""
    every = _and_insets(ax.figure.figure.axes)
    for a in every:
        _take_place(a)
    here = ax.bbox.extents
    return [ax, *(a for a in every if a is not ax and np.abs(a.bbox.extents - here).max() < 0.5)]


def _take_place(ax):
    """Put axes that others place where they will be drawn, as matplotlib does
    when it draws them. Until the first draw an inset or a colour bar of
    `axes_grid1` has the whole box of its panel, and a secondary axis has no
    limits."""
    locator = ax.get_axes_locator()
    if locator is not None:
        ax.apply_aspect(locator(ax, ax.figure.figure._get_renderer()))


def _background(axes):
    """The colour behind the data of a panel, given the axes drawn there
    (`_same_place`), as red, green and blue from 0 to 1: the figure's over
    white paper and the panel's over that, each as far as it covers."""
    fig = axes[0].figure
    figures = [fig.figure] if fig.figure is fig else [fig.figure, fig]   # a subfigure on its figure
    return _overlaid([*figures, *(a for a in reversed(axes) if a.axison and a.get_frame_on())])


def _overlaid(holders):
    """The colour of the backgrounds of figures and axes, each laid over the
    one before it and the first over white paper."""
    seen = np.ones(3)
    for holder in holders:
        if holder.patch.get_visible():
            seen = _laid(holder.get_facecolor(), seen)
    return seen


def _laid(rgba, behind):
    """A colour as it shows over another, as far as it covers it."""
    return behind + rgba[3] * (np.array(rgba[:3]) - behind)


def _scales_here(ax):
    """The axes that may write a y-scale beside the panel: those drawn where
    `ax` is, and their secondary axes."""
    here = _same_place(ax)
    for a in here[:]:
        for s in a.child_axes:
            if s.get_visible() and not isinstance(s, mpl.axes.Axes):
                _take_place(s)
                here.append(s)
    return here


def _settled_texts(ax):
    """The texts on `ax`, and on the axes in the same place, that a label
    being placed keeps clear of: all but the names `label_lines_inside` wrote.

    Those have the whole length of their line to choose from, where a rule's
    label, an area's name or a margin label has a few spots, so they are the
    ones that give way: they dodge every other text, and no other text
    dodges them. Were both to dodge, the two would chase each other from
    one draw to the next. So would the labels of two axes in one place: a
    helper takes this list when it is called, and its labels keep clear of
    those written before them alone.
    """
    return [t for a in _same_place(ax) for t in a.texts if not getattr(t, '_figtools_beside', False)]


def _has_place(axis, v):
    """Whether an axis has a place for the value `v`, which a log one has not
    for 0: matplotlib leaves it out or puts it a thousand decades away."""
    return (tuple(axis.limit_range_for_scale(v, v)) == (v, v)
            and bool(np.isfinite(axis.get_transform().transform(np.array([float(v)]))).all()))


def _to_axes(ax, pts):
    """Data coordinates -> axes fraction, honouring log and inverted scales."""
    pts = np.atleast_2d(np.asarray(pts, float))
    return ax.transAxes.inverted().transform(ax.transData.transform(pts))


def _plotted(ax, xy):
    """A point given in data units (numbers, category names, dates) as the
    numbers it is plotted at, NaN for a missing value."""
    def number(v):
        try:
            return float(np.ravel(v)[0])
        except TypeError:   # a pandas NA and None are no numbers at all
            return np.nan

    x, y = xy
    return number(ax.convert_xunits(x)), number(ax.convert_yunits(y))


def _in_units(axis, v):
    """Dates or names `v` as the numbers they stand at on `axis`, where it has
    units already; numbers, and anything on an axis without, as they are.

    `Axes.plot` has the axis take its units from whatever it is given last. An
    axis pandas drew counts the months or the quarters since 1970, and after
    dates plotted on it that way it counted days: what was there was read as
    days in 1970, and the new marks stood far outside the panel."""
    if not axis.have_units():
        return v
    given = np.ma.asarray(v)
    if given.dtype.kind in 'biufm':
        return v
    if given.dtype.kind == 'M':   # the missing ones have no place in pandas' count
        there = ~np.ma.getmaskarray(given) & ~np.isnat(given.data)
        at = np.full(len(given), np.nan)
        if there.any():
            at[there] = axis.convert_units(given.data[there])
        return at
    # An axis of pandas' converts lists, arrays and indexes, those of periods
    # by their length too, and hands any other column back as it came.
    column = hasattr(v, 'to_numpy') and not hasattr(v, 'freqstr')
    return axis.convert_units(np.asarray(v) if column else v)


def _to_data(ax, pts):
    """Axes fraction -> data coordinates."""
    pts = np.atleast_2d(np.asarray(pts, float))
    return ax.transData.inverted().transform(ax.transAxes.transform(pts))


def _joined(line):
    """Whether a line draws a stroke from point to point. A series of markers
    alone (a scatter drawn through `plot`, or dotted observations) occupies
    its markers and nothing between them."""
    return line.get_linestyle() not in ('None', ' ', '') and bool(line.get_linewidth())


def _marked(line):
    """Whether a line draws markers at its points."""
    return line.get_marker() not in (None, '', ' ', 'None', 'none') and line.get_markersize() > 0


def _marks(line):
    """The points a line draws its markers at, in its own units: all of
    them, or those `markevery` picks, as matplotlib picks them."""
    xy, every = np.asarray(line.get_xydata(), float), line.get_markevery()
    if every is None or not len(xy):
        return xy
    return mpl.lines._mark_every_path(every, Path(xy), line.get_transform(), line.axes).vertices


def _stroke(line):
    """The corners of a line's stroke, in its own units: those of its steps
    when it has steps, and NaN where a missing value breaks it.

    Worked out from the data, since matplotlib's own path (`get_path`) has
    lost the steps once a stepped line that carries markers has been drawn.
    """
    xy = np.asarray(line.get_xydata(), float)
    return np.column_stack(mpl.cbook.STEP_LOOKUP_MAP[line.get_drawstyle()](*xy.T))


def _shown_within(artist, ax):
    """The box outside which nothing of an artist shows, as its lower left
    and its upper right corner in axes fraction: the panel where the axes cut
    the artist off at its edge, a hair wider for what rounding moves off the
    edge, and the figure where they do not."""
    if artist.get_clip_on():
        return np.array([[-1e-6, -1e-6], [1 + 1e-6, 1 + 1e-6]])
    return ax.transAxes.inverted().transform(ax.figure.figure.bbox.get_points())


def _curve(ax, line, step=0.004):
    """What a line draws, in axes fraction, resampled fine enough to test
    against: its stroke, or the points alone of a series of markers.

    Testing a label box against the plotted points alone would miss a steep
    segment that crosses the box between two observations, which is exactly
    where a line and a label are most likely to collide. The points are
    read where they are plotted, so a line against category names or dates
    is measured at its positions on the axis, not at the names or dates.
    """
    within = _shown_within(line, ax)
    if _joined(line):
        return _densify(_on_panel(ax, line, _stroke(line)), step, within)
    if not _marked(line):
        return np.empty((0, 2))
    pts = _on_panel(ax, line, _marks(line))
    return pts[_falls_in(pts, within)]


def _on_panel(ax, artist, pts):
    """Points in an artist's own units -> axes fraction. None of the points
    is left out: one with no place on the axis, as a masked one, is NaN."""
    return ax.transAxes.inverted().transform(artist.get_transform().transform(pts))


def _densify(pts, step=0.004, within=None):
    """Resample a polyline (axes fraction) finely enough to test against:
    each segment cut into the fewest equal parts no longer than `step`. A
    point that is not finite is a gap, which nothing crosses, and a point
    alone draws nothing.

    `within`, the lower left and the upper right corner of a box, keeps the
    points that fall in it. The others are never made: a zero on a log axis
    stands hundreds of panels below the panel, and the way there and back
    would take a hundred thousand points.

    Computed for all segments at once. The fractions along a segment are
    those `np.linspace(0, 1, n + 1)` gives, k times 1/n with the last one
    exactly 1, so the points are the same to the bit as a segment-by-segment
    loop would give, and placements built on them do not move.
    """
    pts = np.asarray(pts, float)
    ok = np.isfinite(pts).all(axis=1)
    joined = ok[:-1] & ok[1:]
    a, d = pts[:-1][joined], np.diff(pts, axis=0)[joined]
    n = np.maximum(1, np.ceil(np.hypot(d[:, 0], d[:, 1]) / step))
    # A segment's first point is the last of the one before it, unless the
    # line starts there, at its beginning or past a gap.
    first, last = np.where(np.append(True, ~joined[:-1])[joined], 0.0, 1.0), n
    if within is not None:
        # Where along itself each segment comes into the box and leaves it;
        # zero by zero is one that runs along an edge.
        with np.errstate(divide='ignore', invalid='ignore'):
            low, high = ((edge - a) / d for edge in within)
        low, high = np.where(np.isnan(low), -np.inf, low), np.where(np.isnan(high), np.inf, high)
        enter, leave = np.minimum(low, high).max(axis=1), np.maximum(low, high).min(axis=1)
        first = np.maximum(first, np.floor(enter.clip(0, 1) * n))
        last = np.ceil(leave.clip(0, 1) * n)
    count = np.maximum(last - first + 1, 0).astype(int)
    seg = np.repeat(np.arange(len(d)), count)
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + first[seg]
    t = k * (1.0 / n)[seg]
    t[k == n[seg]] = 1.0
    out = a[seg] + t[:, None] * d[seg]
    return out if within is None else out[_falls_in(out, within)]


def _falls_in(pts, within):
    """Which points fall in a box, given by its lower left and its upper
    right corner."""
    return ((pts >= within[0]) & (pts <= within[1])).all(axis=1)


def _pad_box(box, pad):
    return Bbox.from_extents(box.x0 - pad, box.y0 - pad,
                             box.x1 + pad, box.y1 + pad)


def _name(artist):
    """An artist's label as the figure's reader would know it; 'unlabelled'
    for matplotlib's own '_'-prefixed ones."""
    lab = str(artist.get_label() or '')
    return 'unlabelled' if not lab or lab.startswith('_') else lab


def _is_span(artist, ax):
    """Is the artist a shaded span (`shade`, `axvspan`, `axhspan`, or
    `fill_between` told to measure its height by the panel, as recessions are
    often shaded)? Spans are drawn in the axis-blended transforms, data along
    one axis and the full panel along the other. One that `label_area` names
    is an area, which its name has to stay inside."""
    tr = mpl.artist.Artist.get_transform(artist)
    return ((tr is ax.get_xaxis_transform(which='grid') or tr is ax.get_yaxis_transform(which='grid'))
            and isinstance(artist, (mpl.patches.Patch, mpl.collections.PolyCollection))
            and not hasattr(artist, '_figtools_names'))


class _Shape(NamedTuple):
    """A filled shape of a panel."""

    name: str
    clipped: bool    # do the axes cut it off at the panel's edge?
    outline: Path    # as drawn, so an arrow is its shaft and head, not a box
    arrow: bool = False


class _Dots(NamedTuple):
    """The markers of one scatter or line, at their drawn size."""

    name: str
    clipped: bool
    centres: np.ndarray   # (N, 2)
    boxes: np.ndarray     # (N, 4), as x0, y0, x1, y1
    line: bool            # are they drawn along with a line (`plot`)?


class _Panel:
    """What a drawn panel holds that a label may have to keep clear of, in
    fractions of the panel: what its axes draw, and what the others in the
    same place do (`_same_place`), unless it is to be read `alone`.

    Each kind of thing has one reading, for every placer and for the check.
    Which kinds a label heeds is each caller's to name, so a kind added here
    protects a label only once its placer asks for it:

      - all of them, and the check, heed `curves`, `shapes`, the markers,
        the `insets`, and what `taken` gives the placers: the texts they name
        and the `packed` ones, such as a legend;
      - `rules` by `key` and `label_lines_inside`, and by `label_area` where
        the area has the room, as a short label may cross one;
      - `layers` by `label_area`, and by the check for an area's name.

    `label_lines_inside` also reads shaded spans, reference curves and the
    bands of its lines, which are nobody else's to avoid. Each kind is read
    when first asked for and then kept, so a `_Panel` serves one placing or
    one check, not the next draw.
    """

    def __init__(self, ax, renderer, alone=False):
        self.ax, self.renderer = ax, renderer
        self.axes = [ax] if alone else _same_place(ax)
        self.inv = ax.transAxes.inverted()
        for a in self.axes[1:]:   # has matplotlib apply an autoscale it has pending
            a.get_xlim(), a.get_ylim()

    def shown(self, kind):
        """The artists of one `kind` ('lines', 'collections', 'patches') that
        are not switched off."""
        return [a for ax in self.axes for a in getattr(ax, kind) if a.get_visible()]

    def box(self, text, to=None):
        """The extent of a text (`_box`), in fractions of the panel or, with
        `to`, wherever that transform takes display pixels."""
        return _box(text, self.renderer, self.inv if to is None else to)

    def boxes(self, texts, to=None):
        """The extents of those of the texts that are visible."""
        return [self.box(t, to) for t in texts if t.get_visible()]

    def taken(self, texts, to=None):
        """The extents of what a label being placed may not stand on at all:
        those of the texts that are visible, each legend or boxed note, and
        each inset with its tick labels."""
        packed = [t for ax in self.axes for _, t in _text_blocks(ax.get_children())]
        return (self.boxes(texts, to) + [self._around(t, to) for t in packed]
                + [ax.get_tightbbox(self.renderer).transformed(self.inv if to is None else to)
                   for ax in self.insets])

    @cached_property
    def background(self):
        """The colour behind what the panel shows (`_background`)."""
        return _background(self.axes)

    @cached_property
    def packed(self):
        """The texts of each box of these axes that packs some, and the
        extent of the box: a legend, an `AnchoredText`, a key assembled from
        offset boxes. What the helper `key` writes are texts of the axes like
        any other."""
        return [(texts, self._around(texts)) for _, texts in _text_blocks(self.ax.get_children())]

    def _around(self, texts, to=None):
        """The extent of several texts together."""
        return Bbox.union([mpl.text.Text.get_window_extent(t, self.renderer) for t in texts]
                          ).transformed(self.inv if to is None else to)

    @cached_property
    def insets(self):
        """The axes drawn over a part of the panel, in it (`inset_axes`) or
        laid on it by hand."""
        return [a for a in self.covers if a not in self.ax.figure.figure.axes
                or (np.minimum(a.bbox.max, self.ax.bbox.max) - np.maximum(a.bbox.min, self.ax.bbox.min) > 1).all()]

    @cached_property
    def covers(self):
        """The axes drawn after the panel whose background hides what it
        covers: the insets, and the panels and colour bars beside it, which a
        label hanging in the margin may reach."""
        every = self.ax.figure.figure.axes
        over = [a for ax in self.axes for a in ax.child_axes if isinstance(a, mpl.axes.Axes)]
        if self.ax in every:
            rank = {ax: (ax.get_zorder(), k) for k, ax in enumerate(every)}
            over += [a for a in every if rank[a] > rank[self.ax]]
        return [a for a in over if a.get_visible() and a not in self.axes and a.axison and a.get_frame_on()
                and a.patch.get_visible() and a.patch.get_facecolor()[3] > 0]

    @cached_property
    def lines(self):
        """Every line drawn in data space (`_data_lines`) and not switched
        off, with its path."""
        return [(ln, _curve(self.ax, ln)) for ax in self.axes for ln in _data_lines(ax) if ln.get_visible()]

    @cached_property
    def curves(self):
        """The paths of the data ink a label must not rest on: `lines` and
        `strokes`."""
        return [path for _, path in self.lines] + self.strokes

    @cached_property
    def strokes(self):
        """The paths of strokes drawn as collections: dot-plot stems and
        dumbbell connectors (`hlines`), pointrange intervals (`vlines`),
        contour lines (`contour`). They are data ink like any plotted line,
        but live in `ax.collections`, where a reader of lines does not see
        them. Those not in the units of the data along both axes are `rules`."""
        out = []
        for coll in self.shown('collections'):
            if isinstance(coll, mpl.contour.ContourSet) and not coll.filled:
                # One path per level, each holding the level's separate pieces.
                tr, within = coll.get_transform(), _shown_within(coll, self.ax)
                out += [_densify(self.inv.transform(piece), within=within) for path in coll.get_paths()
                        for piece in tr.transform_path(path).to_polygons(closed_only=False)]
            elif isinstance(coll, mpl.collections.LineCollection) and _from_data(coll.get_transform(), coll.axes):
                out += self._each_stroke(coll)
        return [path for path in out if len(path)]

    def _each_stroke(self, coll):
        """The path of each stroke of a `LineCollection`."""
        within = _shown_within(coll, self.ax)
        return [_densify(_on_panel(self.ax, coll, path.vertices), within=within) for path in coll.get_paths()]

    @cached_property
    def rules(self):
        """The paths of what marks a place in the panel, a position along one
        axis or none: reference rules (`axhline`, `axvline`, `axline`), and
        strokes from edge to edge, as `vlines` draws them when told to measure
        their ends by the panel (`transform=ax.get_xaxis_transform()`)."""
        out = [_curve(self.ax, ln) for ln in self.shown('lines') if not _from_data(ln.get_transform(), ln.axes)]
        for coll in self.shown('collections'):
            if (isinstance(coll, mpl.collections.LineCollection)
                    and not _from_data(coll.get_transform(), coll.axes)):
                out += self._each_stroke(coll)
        return [path for path in out if len(path)]

    @cached_property
    def shapes(self):
        """The filled shapes: patches (bars, arrows, rectangles, polygons)
        and polygon collections (`fill_between`, `band`).

        Shaded spans are furniture a label may sit across, as rules are, and
        are left out; so is a collection repeating one shape at many offsets
        (`hexbin`), a grid of cells rather than a shape, and so are the
        `layers` of filled contours.
        """
        out = []
        for pa in self.shown('patches'):
            if not _is_span(pa, pa.axes):
                path = pa.get_transform().transform_path(pa.get_path())
                out.append(_Shape(_name(pa) if _name(pa) != 'unlabelled' else type(pa).__name__,
                                  pa.get_clip_on(), self.inv.transform_path(path),
                                  isinstance(pa, mpl.patches.FancyArrowPatch)))
        for coll in self.shown('collections'):
            if isinstance(coll, mpl.contour.ContourSet) or _is_span(coll, coll.axes):
                continue
            if (len(coll.get_offsets()) > 1
                    or not isinstance(coll, (mpl.collections.PolyCollection,
                                             mpl.collections.PatchCollection))):
                continue
            name = _name(coll) if _name(coll) != 'unlabelled' else type(coll).__name__
            tr = coll.get_transform()
            out += [_Shape(name, coll.get_clip_on(), self.inv.transform_path(tr.transform_path(p)))
                    for p in coll.get_paths()]
        return out

    @cached_property
    def spans(self):
        """The outlines of the shaded spans (`_is_span`)."""
        return [self.inv.transform_path(a.get_transform().transform_path(path))
                for a in self.shown('patches') + self.shown('collections') if _is_span(a, a.axes)
                for path in ([a.get_path()] if isinstance(a, mpl.patches.Patch) else a.get_paths())]

    @cached_property
    def bounded(self):
        """The filled shapes and the shaded spans, for what would rather not
        sit across the edge of either."""
        return self.shapes + [_Shape('span', True, path) for path in self.spans]

    @cached_property
    def layers(self):
        """The layers of the filled contours (`contourf`), as shapes.

        They are shapes only to an area's name (`label_area`), which belongs
        inside its own layer. To every other label a filled contour map is a
        field of colour, as heatmap cells are: on a continuous surface its
        layer edges run everywhere, so a key, a rule's label or a contour
        line's number could not sit anywhere at all.
        """
        out = []
        for coll in self.shown('collections'):
            if isinstance(coll, mpl.contour.ContourSet) and coll.filled:
                tr = coll.get_transform()
                out += [_Shape(f'contour layer {i + 1}', coll.get_clip_on(),
                               self.inv.transform_path(tr.transform_path(p)))
                        for i, p in enumerate(coll.get_paths()) if len(p.vertices)]
        return out

    @cached_property
    def markers(self):
        """The markers of each scatter and of each line plotted with some,
        those of a single point included.

        Scatters and dot plots draw their data as a collection rather than a
        line, so testing lines alone would let a label land on a point. A
        marker's size is its area in points squared, and its path is drawn at
        the square root of that in points, so a large dot is measured large.
        """
        unit, out = self.ax.figure.dpi / 72, []
        for coll in self.shown('collections'):
            if not isinstance(coll, mpl.collections.PathCollection):
                continue
            off = _offsets(coll)
            if off.size == 0:
                continue
            out.append(self._dots(coll, coll.get_offset_transform().transform(off), _dot_reach(coll, len(off))))
        for ln in self.shown('lines'):
            if (_marked(ln) and _from_data(ln.get_transform(), ln.axes)
                    and not getattr(ln, '_figtools_refcurve', False)):
                out.append(self._dots(ln, ln.get_transform().transform(_marks(ln)), _marker_reach(ln) * unit))
        return out

    def _dots(self, artist, centres, reach):
        """The `_Dots` of an artist, from its markers' centres and how far
        they reach from there, in pixels."""
        box = np.column_stack([centres, centres]) + reach
        ok = np.isfinite(box).all(axis=1)
        (x0, y0), (w, h) = self.ax.get_window_extent().min, self.ax.get_window_extent().size
        return _Dots(_name(artist), artist.get_clip_on(),
                     (centres[ok] - (x0, y0)) / (w, h), (box[ok] - (x0, y0, x0, y0)) / (w, h, w, h),
                     isinstance(artist, mpl.lines.Line2D))

    def marker_boxes(self, size=3.0, line=None):
        """Boxes around the markers, one (x0, y0, x1, y1) a row, and the
        markers' centres. The boxes, for placement to dodge, have the drawn
        size and reach at least `size` points from each centre: the floor
        keeps small markers from being passed too closely, and the drawn size
        keeps a large dot from being passed at all, which `collisions` would
        refuse. What the axes cut off at the panel's edge is left out. With
        `line` True or False, those drawn along with a line alone, or those
        of scatters."""
        reach = size * self.ax.figure.dpi / 72 / self.ax.get_window_extent().size
        out = [np.empty((0, 6))]
        for dots in self.markers:
            if line in (None, dots.line):
                boxes = np.column_stack([np.minimum(dots.boxes[:, :2], dots.centres - reach),
                                         np.maximum(dots.boxes[:, 2:], dots.centres + reach)])
                if dots.clipped:
                    boxes = boxes.clip(0, 1)
                out.append(np.column_stack([boxes, dots.centres])[(boxes[:, :2] < boxes[:, 2:]).all(axis=1)])
        out = np.vstack(out)
        return out[:, :4], out[:, 4:]


def _offsets(coll):
    """Where a collection repeats its shape, in its own units: NaN for a
    point matplotlib leaves out, masked or with no value to colour it by."""
    return np.ma.filled(np.ma.asarray(coll.get_offsets(), float), np.nan)


def _dot_reach(coll, n):
    """How far each of a scatter's `n` markers reaches from its centre, in
    pixels: to the left, below, to the right and above, without its edge."""
    k = np.arange(n)
    ext = np.array([p.get_extents().extents for p in coll.get_paths()])
    sizes = np.asarray(coll.get_sizes(), float)
    # With no sizes the paths are drawn as they are, in pixels.
    scale = (np.sqrt(sizes[k % len(sizes)]) * (coll.axes.figure.dpi / 72) if len(sizes)
             else np.ones(n))[:, None]
    return ext[k % len(ext)] * scale


def _marker_reach(line):
    """How far a line's markers reach from their centres, in points: to the
    left, below, to the right and above, half the width of their edge
    included."""
    style, size, edge = line._marker, line.get_markersize(), line.get_markeredgewidth() / 2
    if isinstance(style.get_marker(), str) and style.get_marker() == ',':
        size, edge = 1, 0   # a pixel, whatever the size asked for
    shapes = [(style.get_path(), style.get_transform())]
    if style.get_alt_path() is not None:   # the other half of one in two colours
        shapes.append((style.get_alt_path(), style.get_alt_transform()))
    box = Bbox.union([path.get_extents(transform) for path, transform in shapes])
    return box.extents * size + (-edge, -edge, edge, edge)


def _meets(box, shape):
    """Does a box (axes fraction) cross a shape's edge or cover the whole
    shape? A box wholly inside a shape is text written on it, which is
    allowed. Where the axes clip a shape, only the part of the box inside
    the panel can meet it."""
    if shape.clipped:
        box = Bbox.intersection(box, Bbox.unit())
        if box is None:
            return False
    return shape.outline.intersects_bbox(box, filled=False)


def _holds(shape, point, tol=0.004):
    """Does a shape hold `point` (axes fraction), inside it or on its edge?
    A label anchored there belongs to the shape: a value written on its
    bar, a direct label at its line's end inside that line's band."""
    return shape.outline.intersects_bbox(
        Bbox.from_bounds(point[0] - tol, point[1] - tol, 2 * tol, 2 * tol),
        filled=True)


# A label is written for a point of the data, and the line or the marker there
# reaches it: within this share of the panel from the point, that is no
# collision, to the placers and to the check alike.
_OWN_REACH = 0.025


def _away(points, anchor):
    """Which points lie too far from a label's anchor to belong to it."""
    return np.hypot(points[:, 0] - anchor[0], points[:, 1] - anchor[1]) > _OWN_REACH


def _crosses(rect, curve):
    """Does a sampled path enter `rect`? Both in axes fraction."""
    return len(curve) > 0 and bool(
        ((curve[:, 0] >= rect.x0) & (curve[:, 0] <= rect.x1)
         & (curve[:, 1] >= rect.y0) & (curve[:, 1] <= rect.y1)).any())


def _touched(box, boxes):
    """Which of `boxes`, one (x0, y0, x1, y1) a row, does `box` touch?"""
    return ((boxes[:, 0] <= box.x1) & (boxes[:, 2] >= box.x0)
            & (boxes[:, 1] <= box.y1) & (boxes[:, 3] >= box.y0))


def _hits(box, boxes, dots, curves, pad=0.006, shapes=()):
    """Does `box` (axes fraction) touch another label, of those in `boxes`,
    or a marker (`marker_boxes`), cross a data line, or cross the edge of a
    filled shape?"""
    r = _pad_box(box, pad)
    return (any(r.overlaps(b) for b in boxes) or _touched(r, dots).any()
            or any(_crosses(r, c) for c in curves)
            or any(_meets(r, s) for s in shapes))


def _box(artist, renderer, inv):
    """The extent of the drawn text, in axes fraction.

    `Annotation.get_window_extent` unions in the leader arrow, so a label that
    has been moved off its line would measure as tall as its own leader and
    then dodge things it does not touch. Only the text occupies space a reader
    can collide with, so only the text is measured.

    A name `label_lines_inside` wrote is measured by its letters as drawn,
    since it is placed by them: matplotlib's extent keeps room under every
    text for a p or a g, which would hold a name without one a step farther
    above its line than the rest.
    """
    if getattr(artist, '_figtools_beside', False):
        return Bbox.union(_letter_boxes(artist, renderer, inv))
    if isinstance(artist, mpl.text.Annotation):
        artist.update_positions(renderer)
    return mpl.text.Text.get_window_extent(artist, renderer).transformed(inv)


def _wrapped(renderer, ann, text, cap):
    """`text` broken at spaces into the fewest lines (up to three) whose
    widest line fits within `cap` pixels, cut as evenly as those lines can
    be; `text` itself when it fits, has one word, or was broken by hand.

    Among the ways to cut a given number of lines, the one whose widest line
    is narrowest wins, ties going to the most even. A word wider than `cap`
    cannot be brought under it: the label is then cut as narrow as three
    lines allow and left to the author, who can shorten it.
    """
    words = _breakable(text)
    if len(words) == 1:
        return text
    best = _even_cut(renderer, ann, words, 1)
    for n in range(2, min(3, len(words)) + 1):
        if best[0][0] <= cap:
            break
        best = min(best, _even_cut(renderer, ann, words, n), key=lambda cut: cut[0])
    return best[1]


def _breakable(text):
    """The words at whose spaces a label may be broken into lines: one, the
    whole text, when it was broken by hand or holds math."""
    return [text] if '\n' in text or '$' in text else text.split(' ')


def _even_cut(renderer, label, words, n):
    """The `words` of a label on `n` lines, cut as evenly as they can be: the
    cut whose widest line is narrowest, ties going to the most even. As (what
    decides between cuts, the widest line in pixels first; the text)."""
    font, cuts = label.get_fontproperties(), []
    for at in combinations(range(1, len(words)), n - 1):
        lines = [' '.join(words[a:b]) for a, b in pairwise((0, *at, len(words)))]
        widths = [renderer.get_text_width_height_descent(s, font, ismath=False)[0] for s in lines]
        cuts.append(((max(widths), max(widths) - min(widths)), '\n'.join(lines)))
    return min(cuts, key=lambda cut: cut[0])


def _x_frac(ax, x):
    """A data x as a fraction of the panel width, left to right as drawn.

    Measured in the scale's own space, so equal steps are equal distances on
    screen on a log axis as on a linear one, and in the direction the axis
    is drawn, so on an inverted axis it grows towards smaller values. Values
    past the limits give fractions outside [0, 1].
    """
    return float(ax.transAxes.inverted().transform(
        ax.get_xaxis_transform().transform((x, 0.0)))[0])


def _x_at(ax, frac):
    """The data x at `frac` of the panel width, the inverse of `_x_frac`."""
    return float(ax.get_xaxis_transform().inverted().transform(
        ax.transAxes.transform((frac, 0.0)))[0])


def _margin_texts(ax, side, numbers=False):
    """What the y-axis writes in the margin on one `side`, 'left' or 'right':
    its tick labels in view, its label and its offset text, those with
    something to show; or the tick labels alone, the `numbers`."""
    axis = ax.yaxis
    if not ax.axison or not axis.get_visible():
        return []
    axis.get_majorticklabels()   # matplotlib writes the ticks' texts on asking
    lo, hi = sorted(axis.get_view_interval())
    texts = [tick.label1 if side == 'left' else tick.label2
             for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]
             if tick.get_visible() and lo <= tick.get_loc() <= hi]
    if not numbers and axis.get_label_position() == side:
        texts.append(axis.label)
    if not numbers and axis.get_offset_text().get_ha() == side:
        texts.append(axis.get_offset_text())
    return [t for t in texts if t.get_visible() and t.get_text().strip()]


def _drawn_spines(ax):
    """The lines of the frame `ax` draws, by name: 'left', 'right', 'bottom'
    and 'top', or those of a panel of another shape."""
    if not (ax.axison and ax.get_frame_on()):
        return {}
    return {name: spine for name, spine in ax.spines.items()
            if spine.get_visible() and spine.get_linewidth() > 0 and spine.get_edgecolor()[3] > 0}


def _frame_reach(ax, side, renderer):
    """How far past the edge of the panel on one `side`, 'left' or 'right',
    its frame reaches, in pixels, the tick marks standing out of it included;
    None where the axes draw neither there."""
    found = []
    for a in _same_place(ax):
        if side not in a.spines or not a.axison:   # a polar panel has no sides
            continue
        spine = a.spines[side]
        drawn, panel = spine.get_window_extent(renderer), a.bbox   # with the axis's tick marks
        out = panel.x0 - drawn.x0 if side == 'left' else drawn.x1 - panel.x1
        if side in _drawn_spines(a) and out > -0.5:   # not one moved into the panel
            out = max(out, renderer.points_to_pixels(spine.get_linewidth()) / 2)
        if out > 0.01:   # more than rounding
            found.append(out)
    return max(found, default=None)


# How far a label stands off the panel's frame, or the tick marks on it, in
# points: about the room between two letters and a word's space.
_FRAME_GAP = 3


# How far the frame may send a label from its place, in heights of the label,
# before it gets a leader: farther than it may be moved up or down, as it
# stays level with the point or the line's end it names. The margin
# matplotlib leaves around the data takes one and a half on a paper's width.
_FRAME_HOP = 2.5


def _past_frame(panel, starts, widths, side):
    """Where the labels written beside the data on one `side` of a panel
    start, when it has a frame there, or tick marks, which the package's own
    style draws none of: at their `starts` when they have room before it, and
    `_FRAME_GAP` past it when they would be printed across it or against it.
    In fractions of the panel width, as `widths` are. Labels that start
    together do so still."""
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


class _FrameLine(NamedTuple):
    """A line of the frame drawn around a panel."""

    ax: object           # the panel's axes
    side: str            # 'left', 'right', 'bottom', 'top', or of another shape
    points: np.ndarray   # its corners, in pixels


def _frame_lines(fig):
    """The lines of the frames in a figure that are seen as lines, those of
    its secondary axes as their panel's.

    One in the colour of the panel or of the page, as the white one of
    ggplot, is seen as the panel's edge alone. One moved into the panel, as
    to stand at zero, is no frame: it marks a place, as a reference rule
    does, which a label may cross."""
    out, page = [], _overlaid([fig])
    for ax in _and_insets(fig.axes):
        behind, inv = _background(_same_place(ax)), ax.transAxes.inverted()
        for a in [ax, *(s for s in ax.child_axes if s.get_visible() and not isinstance(s, mpl.axes.Axes))]:
            for side, spine in _drawn_spines(a).items():
                color = _laid(spine.get_edgecolor(), behind)
                if min(np.abs(color - other).max() for other in (behind, page)) < 0.03:
                    continue
                for points in spine.get_transform().transform_path(spine.get_path()).to_polygons(closed_only=False):
                    at = inv.transform(points).mean(axis=0)
                    if not ((side in ('left', 'right') and 0.01 < at[0] < 0.99)
                            or (side in ('bottom', 'top') and 0.01 < at[1] < 0.99)):
                        out.append(_FrameLine(ax, side, points))
    return out


def _right_columns(ax, numbers=False):
    """The columns in which y-axes write to the right of their scales, beside
    `ax` or in it: for each that writes there, its texts (`_margin_texts`) and
    where they begin and end across, in pixels."""
    out = []
    for a in _scales_here(ax):
        texts = _margin_texts(a, 'right', numbers)
        if texts:
            renderer = ax.figure.figure._get_renderer()
            a.yaxis.get_tightbbox(renderer)   # puts the axis's label past its tick labels
            box = Bbox.union([mpl.text.Text.get_window_extent(t, renderer) for t in texts])
            out.append((texts, box.x0, box.x1))
    return out


def _look(line):
    """What tells a line apart from another at a glance: its colour, line
    style, dash pattern and marker."""
    marker = line.get_marker()
    if marker in (None, '', ' ', 'None', 'none'):
        marker = 'none'
    # Every custom dash pattern reports the line style '--', so the pattern
    # itself is what separates two of them; matplotlib keeps it privately.
    _, dashes = line._unscaled_dash_pattern
    return (mpl.colors.to_hex(line.get_color()), line.get_linestyle(),
            None if dashes is None else tuple(dashes), str(marker))


def _refuse_alike(lines, names, helper):
    """Raise ValueError when two of `lines` are drawn alike, since a name in
    a line's colour could then mean either; `helper` is who asks."""
    drawn = {}
    for ln, name in zip(lines, names):
        look = _look(ln)
        if look in drawn:
            raise ValueError(
                f'{helper}: series {drawn[look]!r} and '
                f'{name!r} are drawn alike ({look[0]}, line style '
                f'{look[1]!r}, marker {look[3]!r}), so their labels cannot '
                'tell them apart; pass colours explicitly when plotting them '
                '(or a line style or marker that differs)')
        drawn[look] = name


def _mark_points(grid, pts, x0, y0):
    """Mark in `grid` the cells holding `pts` (points); its first cell stands
    for the point (x0, y0). What falls outside the grid is left out."""
    rows, cols = grid.shape
    p = np.round(pts).astype(int) - (x0, y0)
    p = p[(p[:, 0] >= 0) & (p[:, 0] < cols) & (p[:, 1] >= 0) & (p[:, 1] < rows)]
    grid[p[:, 1], p[:, 0]] = True


def _mark_boxes(grid, boxes, x0, y0):
    """Mark in `grid` every cell each box (left, bottom, right, top, in
    points) touches, as `_mark_points` marks points."""
    rows, cols = grid.shape
    first = np.maximum(np.floor(boxes[:, :2]).astype(int) - (x0, y0), 0)
    last = np.minimum(np.ceil(boxes[:, 2:]).astype(int) - (x0, y0), (cols - 1, rows - 1))
    for (a, c), (b, d) in zip(first.tolist(), last.tolist()):
        if a <= b and c <= d:
            grid[c:d + 1, a:b + 1] = True


def _counts(grid):
    """The summed-area table of a grid of marked cells."""
    rows, cols = grid.shape
    table = np.zeros((rows + 1, cols + 1), np.int32)
    table[1:, 1:] = grid.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
    return table


def _clear(field, cx, cy, hw, hh):
    """Whether each window centred at (cx, cy), hw and hh points to either
    side, holds no obstacle of `field` (see `_area_obstacles`)."""
    table, x0, y0 = field
    rows, cols = table.shape[0] - 1, table.shape[1] - 1
    xa = np.clip(np.floor(cx - hw).astype(int) - x0, 0, cols - 1)
    xb = np.clip(np.ceil(cx + hw).astype(int) - x0, 0, cols - 1)
    ya = np.clip(np.floor(cy - hh).astype(int) - y0, 0, rows - 1)
    yb = np.clip(np.ceil(cy + hh).astype(int) - y0, 0, rows - 1)
    count = table[yb + 1, xb + 1] - table[ya, xb + 1] - table[yb + 1, xa] + table[ya, xa]
    return count == 0


def _inside(rings, xy):
    """Whether each point of `xy` lies inside the area whose outline is
    `rings`, its separate closed rings, by the even-odd rule: inside an odd
    number of them. A hole is a ring inside the outer one, so a point in it
    is outside the area, which `Path.contains_points` on the whole outline
    of a contour layer does not give."""
    count = np.zeros(len(xy), int)
    for ring in rings:
        count += ring.contains_points(xy)
    return count % 2 == 1


def _wordings(renderer, label, words):
    """The ways to set a name: whole, then on two and on three lines, each
    cut as evenly as it can be, as (text, width, height) in pixels. Another
    line that leaves the name as wide as before is no way to set it."""
    parts, out = _breakable(words), []
    for n in range(1, min(3, len(parts)) + 1):
        text = words if n == 1 else _even_cut(renderer, label, parts, n)[1]
        label.set_text(text)
        ext = mpl.text.Text.get_window_extent(label, renderer)
        if not out or ext.width < out[-1][1]:
            out.append((text, ext.width, ext.height))
    return out


def _filled(rings, shape):
    """The cells of a grid inside the area whose outline is `rings`, closed
    and in cells, by the even-odd rule of `_inside`: a cell is inside when an
    odd number of edges cross its column below it. The work grows with the
    length of the outline, not with its corners times the cells, which a band
    over thousands of observations would make slow."""
    rows, cols = shape
    turns = np.zeros((rows + 1, cols), np.int32)
    for ring in rings:
        a, b = ring[:-1], ring[1:]
        back = a[:, 0] > b[:, 0]
        a, b = np.where(back[:, None], b, a), np.where(back[:, None], a, b)
        first, last = (np.clip(np.ceil(p[:, 0]), 0, cols).astype(int) for p in (a, b))
        n = last - first   # the columns each edge crosses
        edge = np.repeat(np.arange(len(n)), n)
        column = first[edge] + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        slope = (b[edge, 1] - a[edge, 1]) / (b[edge, 0] - a[edge, 0])
        y = a[edge, 1] + (column - a[edge, 0]) * slope
        np.add.at(turns, (np.clip(np.ceil(y), 0, rows).astype(int), column), 1)
    return turns[:-1].cumsum(axis=0) % 2 == 1


def _letters(name, text, lead):
    """The letters of a name column by column, a point to a column: how far
    each column lies from the name's middle, and its lowest and highest ink
    above the last baseline. Columns with no ink, as between words, are left
    out. `lead` is the distance between two baselines."""
    font = name.get_fontproperties()
    rows = text.split('\n')
    ink = []
    for k, row in enumerate(rows):
        path = mpl.textpath.TextPath((0, 0), row, prop=font, usetex=name.get_usetex())
        ismath = 'TeX' if name.get_usetex() else mpl.cbook.is_math_text(row)
        width = mpl.textpath.text_to_path.get_text_width_height_descent(row, font, ismath)[0]
        # Enlarged while its curves are cut into segments, which matplotlib
        # does to the pixel.
        large = mpl.transforms.Affine2D().scale(20)
        ink += [_densify(ring / 20, 0.25) + (-width / 2, lead * (len(rows) - 1 - k))
                for ring in path.to_polygons(large, closed_only=False)]
    ink = np.vstack(ink)
    column = np.floor(ink[:, 0]).astype(int)
    first = column.min()
    low = np.full(column.max() - first + 1, np.inf)
    high = -low
    np.minimum.at(low, column - first, ink[:, 1])
    np.maximum.at(high, column - first, ink[:, 1])
    some = np.isfinite(low)
    return (np.arange(len(low)) + first + 0.5)[some], low[some], high[some]


def _letters_box(letters):
    """The box around `_letters`: left, bottom, right, top from the anchor,
    in points."""
    dx, low, high = letters
    return float(dx[0]) - 0.5, float(low.min()), float(dx[-1]) + 0.5, float(high.max())


def _letter_boxes(name, renderer, inv):
    """The boxes of a drawn name's letters, a point's width each, in axes
    fraction."""
    dx, low, high = _letters(name, name.get_text(), _lead(renderer, name))
    unit = renderer.points_to_pixels(1.0)
    anchor = name.get_transform().transform(name.get_position())
    corners = [inv.transform(anchor + np.column_stack(xy) * unit)
               for xy in ((dx - 0.5, low), (dx + 0.5, high))]
    return [Bbox(pair) for pair in zip(*corners)]


def _lead(renderer, name):
    """The distance between two baselines of a name broken into lines, in
    points: what a third line adds to two, since matplotlib spaces a single
    line differently."""
    heights = []
    for rows in (2, 3):
        probe = mpl.text.Text(0, 0, '\n'.join('l' * rows), usetex=name.get_usetex(),
                              fontproperties=name.get_fontproperties())
        probe.set_figure(name.get_figure())
        heights.append(probe.get_window_extent(renderer).height)
    return (heights[1] - heights[0]) / renderer.points_to_pixels(1.0)


def _texts_within(artist):
    """The visible, non-empty texts an artist draws inside itself, at any
    depth: the pieces of a key assembled from offset boxes, a legend's
    entries."""
    for c in artist.get_children():
        if not c.get_visible():
            continue
        if isinstance(c, mpl.text.Text):
            if c.get_text().strip():
                yield c
        else:
            yield from _texts_within(c)


def _text_blocks(artists):
    """Each of `artists` that draws text inside itself (a key assembled from
    offset boxes, `AnchoredText`, a legend), with those texts. Text, axes
    and axis artists are left out: their text is measured on its own. A
    secondary axis is axes too, though not of the class `Axes`."""
    out = []
    for a in artists:
        if (isinstance(a, (mpl.text.Text, mpl.axis.Axis, mpl.axes._base._AxesBase))
                or not a.get_visible()):
            continue
        texts = list(_texts_within(a))
        if texts:
            out.append((a, texts))
    return out


def _axis_texts(ax):
    """The axis labels, offset texts and tick labels of `ax` inside the
    view, those of an axis that is drawn."""
    if not getattr(ax, '_axis3don', ax.axison):   # 3D axes switch the plain axis off
        return
    for axis in (ax.xaxis, ax.yaxis, getattr(ax, 'zaxis', None)):
        if axis is None or not axis.get_visible():
            continue
        yield axis.label
        yield axis.offsetText
        lo, hi = sorted(axis.get_view_interval())
        for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
            if tick.get_visible() and lo <= tick.get_loc() <= hi:
                yield tick.label1
                yield tick.label2
