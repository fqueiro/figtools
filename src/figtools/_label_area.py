"""The name of a filled area, inside it: `label_area`."""

from functools import partial
from itertools import pairwise

import matplotlib as mpl
import numpy as np
from matplotlib.transforms import Bbox

from ._engine import _defer
from ._measure import (
    _clear,
    _counts,
    _densify,
    _inside,
    _mark_boxes,
    _mark_points,
    _pad_box,
    _Panel,
    _settled_texts,
    _wordings,
)
from ._style import _Drawn, _grey, _merged, _text_size


def label_area(ax, area, text, value=None, fontsize=None, **kw):
    """Name a filled area in place: write `text` inside it, where the text
    has the most room.

    `area` is what matplotlib drew: a band from `band` or `fill_between`
    (the one-element list `band` returns will do), or a filled contour set
    from `contourf`, with `value` a value inside the layer to name, such as
    the code of one category in a map of categories. Contour lines enclose
    no area, so a set from `contour` is refused.

    The name is to an area what a direct label is to a line: placed when
    the figure is drawn, and again at each size `save` writes, near the
    middle of the area where its box clears the area's edge, the other
    labels, the plotted lines and markers and the edges of other shapes.
    Where a reference rule runs through the area, the name stands beside the
    rule if it has its full room there, and otherwise across it, as in a
    thin band around zero. Where the text fits nowhere it is broken into two
    or three lines. Where it still fits nowhere, as in a thin wedge between
    two curves, it goes outside the area, as near as it has room, with a
    hairline leader to a point inside. Where even that fails it is left
    where it comes closest, across an edge, for `collisions` to report and
    `save` to refuse: the check does not let an area's name cross its own
    area's edge, as it lets a value written on a bar.

    The digest records the area under the name. Keywords pass to the text
    and override the defaults: the grey `shade` names a range in, and the
    running text size.

    Returns the text, in a one-element list.
    """
    if isinstance(area, (list, tuple)) and len(area) == 1:
        area = area[0]
    if isinstance(area, mpl.contour.ContourSet):
        if not area.filled:
            raise TypeError('label_area: contour lines enclose no area; pass '
                            'the filled contour set contourf returns')
        if value is None:
            raise ValueError('label_area: a contour set has a layer between each '
                             'two levels; pass value=, a value inside the layer '
                             'to name')
        layer = _contour_layer(area, value)
    elif isinstance(area, mpl.collections.PolyCollection):
        if value is not None:
            raise ValueError('label_area: value picks a layer of a contour set; '
                             'a band has none, so leave it out')
        layer = None
    else:
        raise TypeError(f'label_area: area is a band (from band or fill_between) '
                        f'or a filled contour set (from contourf), not '
                        f'{type(area).__name__}')
    if area.axes is not ax:
        raise ValueError('label_area: the area is drawn in another axes')
    paths = [p for p in (area.get_paths() if layer is None
                         else [area.get_paths()[layer]]) if len(p.vertices)]
    if not paths:
        raise ValueError('label_area: the area is empty: nothing was drawn there')
    # A first position, at the middle of the area's extent, so the text
    # exists at once; the placement below moves it on every draw.
    box = Bbox.union([area.get_transform().transform_path(p).get_extents() for p in paths])
    x0, y0 = ax.transData.inverted().transform(box.get_points().mean(axis=0))
    fontsize = _text_size() if fontsize is None else fontsize
    defaults = {'color': _grey(ax, 'text'), 'fontsize': fontsize, 'ha': 'center', 'va': 'center'}
    # An annotation, so that a name moved outside its area can carry a
    # leader back into it; inside, the leader stays hidden.
    label = ax.annotate(text, xy=(x0, y0), xytext=(x0, y0), annotation_clip=False,
                        arrowprops={'arrowstyle': '-', 'color': _grey(ax, 'rule'), 'lw': 0.5,
                                    'alpha': 0.6, 'shrinkA': 0, 'shrinkB': 2},
                        **_merged(defaults, kw, mpl.text.Text))
    label.arrow_patch.set_visible(False)
    label._figtools_area = True
    # Kept on the area, so the digest records the series under the name.
    names = dict(getattr(area, '_figtools_names', None) or {})
    names[layer] = text
    area._figtools_names = names
    _defer(ax, partial(_place_in_area, ax=ax, label=label, area=area, layer=layer,
                       words=text))
    return _Drawn([label])


def _contour_layer(cs, value):
    """The index of the layer of the filled contour set `cs` that holds
    `value`; ValueError when it lies on a level, in no layer, or in a layer
    with nothing drawn."""
    levels = [float(v) for v in cs.levels]
    bounds = (([-np.inf] if cs.extend in ('min', 'both') else []) + levels
              + ([np.inf] if cs.extend in ('max', 'both') else []))
    paths = cs.get_paths()
    if len(paths) != len(bounds) - 1:
        raise ValueError(f'label_area: the contour set has {len(paths)} layers '
                         f'for {len(bounds) - 1} spans between its levels')
    v = float(value)
    if v in bounds:
        raise ValueError(f'label_area: value {value!r} lies on a contour level; '
                         f'give one inside the layer to name')
    for i, (lo, hi) in enumerate(pairwise(bounds)):
        if lo < v < hi:
            if not len(paths[i].vertices):
                raise ValueError(f'label_area: the layer holding {value!r} is '
                                 f'empty: nothing was drawn there')
            return i
    raise ValueError(f'label_area: value {value!r} lies in no layer; the levels '
                     f'run from {levels[0]:g} to {levels[-1]:g}')


def _area_obstacles(ax, renderer, label, reach, scale):
    """What an area's name must keep clear of, drawn into a grid of points
    covering the panel and `reach` points around it: every plotted line,
    stroke and shape edge, its own area's included, and the boxes of the
    other labels, keys and markers; the same with the reference rules added,
    which a name may cross but reads better beside; and the rules' paths in
    points. `scale` takes display pixels to points.

    Each grid is returned as a summed-area table, with the point its first cell
    stands for, so that `_clear` counts the obstacles in any window in four
    lookups, however many points the edges hold. Drawn in points rather than
    pixels, it is nearly the same at every resolution, but for what the texts
    measure at each (`_roomiest`).
    """
    extent, panel = ax.get_window_extent(renderer), _Panel(ax, renderer)
    x0, y0 = int(np.floor(extent.x0 * scale)) - reach, int(np.floor(extent.y0 * scale)) - reach
    cols = int(np.ceil(extent.x1 * scale)) + reach - x0 + 1
    rows = int(np.ceil(extent.y1 * scale)) + reach - y0 + 1
    grid = np.zeros((rows, cols), bool)
    within = panel.inv.transform(np.array([(x0, y0), (x0 + cols, y0 + rows)]) / scale)
    edges = [_densify(ring, within=within) for shape in panel.shapes + panel.layers
             for ring in shape.outline.to_polygons(closed_only=False)]
    for c in panel.curves + edges:
        if len(c):
            _mark_points(grid, ax.transAxes.transform(c) * scale, x0, y0)
    pixels = mpl.transforms.IdentityTransform()
    boxes = [b.extents for b in panel.taken((t for t in _settled_texts(ax) if t is not label
                                             and t.get_text().strip()), pixels)]
    dots = ax.transAxes.transform(panel.marker_boxes()[0].reshape(-1, 2)).reshape(-1, 4)
    _mark_boxes(grid, np.vstack([np.array(boxes, float).reshape(-1, 4), dots]) * scale, x0, y0)
    field, rules = (_counts(grid), x0, y0), [ax.transAxes.transform(c) * scale for c in panel.rules]
    for c in rules:
        _mark_points(grid, c, x0, y0)
    return field, (_counts(grid), x0, y0), rules


def _room(cx, cy, w, h, outlines, field, extent, cap):
    """For each candidate centre (cx, cy), in points, the margin by which a
    w x h box there clears every obstacle of `field` and the panel's edges,
    in whole points up to `cap`, the most any caller asks for; minus
    infinity where the centre lies outside the area."""
    edges = np.minimum.reduce([cx - w / 2 - extent.x0, extent.x1 - cx - w / 2,
                               cy - h / 2 - extent.y0, extent.y1 - cy - h / 2])
    # A window clear at one margin is clear at every smaller one, so the
    # room, the largest margin at which it is clear, is found by halving:
    # each centre keeps a margin known clear (a) and one known not (b).
    low, top = -int(np.ceil(max(w, h) / 2)), int(np.ceil(cap))
    a = np.full(len(cx), low - 1)
    b = np.full(len(cx), top + 1)
    while (b - a > 1).any():
        m = (a + b) // 2
        ok = _clear(field, cx, cy, np.maximum(w / 2 + m, 0), np.maximum(h / 2 + m, 0))
        a, b = np.where(ok, m, a), np.where(ok, b, m)
    room = np.minimum(a.astype(float), edges)
    return np.where(_inside(outlines, np.column_stack([cx, cy])), room, -np.inf)


def _roomiest(w, h, outlines, field, extent, lean=(0, 0)):
    """(room, x, y): the centre, in points, for a w x h box inside the area,
    by the room `_room` measures; None when no centre tried lies inside.
    `lean` is what being right of the middle and being above it add to the
    score, and being left and below take off, to settle between two sides
    alike.

    Each centre scores its room, less a point for every 20 points it lies
    from the middle of the area's visible part. Room is counted up to the
    box's own height, and no more: a name with that much space around it
    reads as sitting in its area, and more would only pull it towards
    wherever the area bulges, so among roomy centres the one nearest the
    middle wins, midway along a strip and in the middle of a broad area,
    while a cramped middle loses to a roomy spot further out. A coarse grid
    over the visible extent samples the area and finds the best few centres,
    and a finer grid around each settles the spot.

    Two spots far apart may score almost alike, as in a wavy band, and text
    measures a little differently at each resolution, which is enough to
    change which wins: matplotlib's own `savefig` at another resolution, or
    another figure dpi, can then write the name elsewhere than on screen,
    clear in both. The files of `save` cannot, since it holds the labels
    where the check passed them (`_engine._writing`).
    """
    ext = Bbox.union([o.get_extents() for o in outlines])
    ext = Bbox.intersection(ext, extent)
    if ext is None or ext.width <= 0 or ext.height <= 0:
        return None
    n = 24
    sx, sy = ext.width / n, ext.height / n
    gx, gy = np.meshgrid(ext.x0 + sx * (np.arange(n) + 0.5), ext.y0 + sy * (np.arange(n) + 0.5))
    cx, cy = gx.ravel(), gy.ravel()
    room = _room(cx, cy, w, h, outlines, field, extent, h)
    if not np.isfinite(room).any():
        # A thin area, such as a ring or a narrow band, can slip between the
        # coarse centres: look at every point of its extent instead, and keep
        # an even sample of those inside it.
        gx, gy = np.meshgrid(np.arange(ext.x0 + 0.5, ext.x1, 1.0),
                             np.arange(ext.y0 + 0.5, ext.y1, 1.0))
        cx, cy = gx.ravel(), gy.ravel()
        inside = _inside(outlines, np.column_stack([cx, cy]))
        cx, cy = cx[inside], cy[inside]
        if not len(cx):
            return None
        keep = np.unique(np.linspace(0, len(cx) - 1, min(len(cx), 2000)).astype(int))
        cx, cy = cx[keep], cy[keep]
        sx = sy = 1.0
        room = _room(cx, cy, w, h, outlines, field, extent, h)
    inside = np.isfinite(room)
    mx, my = cx[inside].mean(), cy[inside].mean()

    def score(x, y, r):
        return r - np.hypot(x - mx, y - my) / 20 + lean[0] * np.sign(x - mx) + lean[1] * np.sign(y - my)

    fine = np.linspace(-1, 1, 9)
    tries = [(cx, cy, room)]
    for i in np.argsort(-score(cx, cy, room), kind='stable')[:3]:
        if not np.isfinite(room[i]):
            continue
        fx, fy = np.meshgrid(cx[i] + sx * fine, cy[i] + sy * fine)
        fx, fy = fx.ravel(), fy.ravel()
        tries.append((fx, fy, _room(fx, fy, w, h, outlines, field, extent, h)))
    x, y, room = (np.concatenate(v) for v in zip(*tries))
    j = int(np.argmax(score(x, y, room)))
    return float(room[j]), float(x[j]), float(y[j])


def _callout(w, h, anchor, outlines, field, extent, clear):
    """(room, x, y): the centre, in points, for a w x h name outside its
    area, as near the point `anchor` inside it as the name has `clear`
    room, by `_room`; where no centre has that room, the roomiest; None when
    no centre tried lies in the panel outside the area.

    A coarse grid over the panel finds the nearest roomy centre and a finer
    grid around it settles the spot. Nearness is the gap between the anchor
    and the name's box, which the leader spans.
    """
    edge = mpl.path.Path([(extent.x0, extent.y0), (extent.x1, extent.y0), (extent.x1, extent.y1),
                          (extent.x0, extent.y1), (extent.x0, extent.y0)], closed=True)

    def rate(cx, cy):
        room = _room(cx, cy, w, h, [edge], field, extent, clear)
        room[_inside(outlines, np.column_stack([cx, cy]))] = -np.inf
        gap = np.hypot(np.maximum(np.abs(cx - anchor[0]) - w / 2, 0),
                       np.maximum(np.abs(cy - anchor[1]) - h / 2, 0))
        return room, gap

    n = 32
    sx, sy = extent.width / n, extent.height / n
    gx, gy = np.meshgrid(extent.x0 + sx * (np.arange(n) + 0.5), extent.y0 + sy * (np.arange(n) + 0.5))
    cx, cy = gx.ravel(), gy.ravel()
    room, gap = rate(cx, cy)
    if not np.isfinite(room).any():
        return None
    ok = room >= clear
    i = int(np.argmin(np.where(ok, gap, np.inf))) if ok.any() else int(np.argmax(room))
    fine = np.linspace(-1, 1, 9)
    fx, fy = (v.ravel() for v in np.meshgrid(cx[i] + sx * fine, cy[i] + sy * fine))
    froom, fgap = rate(fx, fy)
    x, y = np.concatenate([cx, fx]), np.concatenate([cy, fy])
    room, gap = np.concatenate([room, froom]), np.concatenate([gap, fgap])
    ok = room >= clear
    j = int(np.argmin(np.where(ok, gap, np.inf))) if ok.any() else int(np.argmax(room))
    return float(room[j]), float(x[j]), float(y[j])


def _place_in_area(renderer, ax, label, area, layer, words):
    """Put an area's name near the middle of the area where it has room,
    broken into two or three lines when it fits nowhere whole, or outside
    the area with a leader when it fits nowhere inside; return whether it
    moved, was rewrapped or gained or lost its leader."""
    before = (ax.transData.transform(label.xyann), ax.transData.transform(label.xy),
              label.get_text(), label.arrow_patch.get_visible())
    # Everything below is in points, not in the render's pixels, so that the
    # resolution changes as little as it can of where the name goes.
    scale = 1 / renderer.points_to_pixels(1.0)
    tr = area.get_transform()
    paths = area.get_paths() if layer is None else [area.get_paths()[layer]]
    # The outline as its separate rings, for the even-odd test (`_inside`).
    outlines = [mpl.path.Path(ring * scale) for p in paths if len(p.vertices)
                for ring in tr.transform_path(p).to_polygons()]
    extent = Bbox(ax.get_window_extent(renderer).get_points() * scale)
    clear = 3.0   # the room a name wants, in points
    # The least room that passes the check, whose padding is 0.004 of the
    # panel, with a little over for the resampled edges.
    least = 0.006 * max(extent.width, extent.height)
    # Text measures a little differently in each renderer, which whole points
    # mostly hide.
    wordings = [(text, float(np.ceil(w * scale)), float(np.ceil(h * scale)))
                for text, w, h in _wordings(renderer, label, words)]
    # The grid reaches as far past the panel as any window tried can.
    reach = int(np.ceil(max(w for _, w, _ in wordings) + max(h for _, _, h in wordings)
                        + 4 * clear)) + 2
    field, ruled, rules = _area_obstacles(ax, renderer, label, reach, scale)
    best = None   # ((room, x, y), text, anchor or None)
    for text, w, h in wordings:
        found = _roomiest(w, h, outlines, field, extent)
        if found is not None and (best is None or found[0] > best[0][0]):
            best = (found, text, None)
        if best is not None and best[0][0] >= clear:
            break
    # A whole name with a rule through it goes beside the rule where it has
    # its full room there too. In a thinner band the rule is left to cross it.
    whole, w, h = wordings[0]
    if best is not None and best[0][0] >= clear and best[1] == whole:
        (_, x, y), pad = best[0], min(least, clear)
        around = _pad_box(Bbox.from_bounds(x - w / 2, y - h / 2, w, h), pad)
        through = [c[(c >= around.min).all(axis=1) & (c <= around.max).all(axis=1)] for c in rules]
        if through := [np.ptp(c, axis=0) for c in through if len(c)]:
            # A rule through the middle leaves two sides alike, between which
            # the last digits would decide, one way at one draw and the other
            # at the next. The one above a level rule, or right of an upright
            # one, where a rule's own name stands, is given a tenth of a point.
            level = [across * h > up * w for across, up in through]
            beside = _roomiest(w, h, outlines, ruled, extent, lean=(0.1 * (not all(level)), 0.1 * any(level)))
            if beside is not None and beside[0] >= clear:
                best = (beside, whole, None)
    if best is None or best[0][0] < least:
        # Nowhere inside: outside, as near as there is room, the leader
        # running to the point inside with the most room around it.
        spot = _roomiest(2 * clear, 2 * clear, outlines, field, extent)
        if spot is not None:
            anchor = spot[1:]
            for text, w, h in wordings:
                found = _callout(w, h, anchor, outlines, field, extent, clear)
                if found is not None and (best is None or found[0] > best[0][0]):
                    best = (found, text, anchor)
                if best is not None and best[2] is not None and best[0][0] >= clear:
                    break
    # No spot at all, inside or beside: nothing of the area shows in the
    # panel. The name waits in the panel's middle, where it cannot drag the
    # layout after it, marked for `collisions` to report, since a name
    # never placed must not pass for one that was.
    label._figtools_unplaced = best is None
    if best is None:
        best = ((-np.inf, (extent.x0 + extent.x1) / 2, (extent.y0 + extent.y1) / 2), words, None)
    (_, px, py), text, anchor = best
    px, py = px / scale, py / scale   # back to the render's pixels
    tip = (px, py) if anchor is None else (anchor[0] / scale, anchor[1] / scale)
    label.set_text(text)
    to_data = ax.transData.inverted().transform
    label.xyann = tuple(to_data((px, py)))
    label.xy = tuple(to_data(tip))
    label.arrow_patch.set_visible(anchor is not None)
    # Moved means moved on screen, by more than half a pixel, so that
    # rounding alone never sets off another draw.
    return (text != before[2] or (anchor is not None) != before[3]
            or float(np.hypot(px - before[0][0], py - before[0][1])) > 0.5
            or float(np.hypot(tip[0] - before[1][0], tip[1] - before[1][1])) > 0.5)
