"""The check on a drawn figure: `collisions`."""

import copy
from collections import Counter
from functools import cache
from itertools import chain, combinations
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.transforms import Bbox

from ._engine import _layouts, _measurable, _renderer
from ._measure import (
    _and_insets,
    _away,
    _axis_texts,
    _crosses,
    _falls_in,
    _holds,
    _joined,
    _letter_boxes,
    _margin_texts,
    _meets,
    _name,
    _offsets,
    _on_panel,
    _pad_box,
    _Panel,
    _plotted,
    _right_columns,
    _shown_within,
    _text_blocks,
    _to_axes,
)


def _drawn_texts(fig):
    """Every piece of text the drawn figure shows, with its panel index (-1
    for figure-level text): annotations, titles, axis labels, offset texts,
    the texts inside keys and legends, and the tick labels inside the view.
    Ticks outside the view exist as artists but are never drawn, so they
    are skipped. The text of a subfigure is the figure's, and that of an
    inset or a secondary axis its panel's."""
    for n, holder, artists in _text_holders(fig):
        for a in artists:
            if isinstance(a, mpl.text.Text):
                yield n, a
        for _, texts in _text_blocks(artists):
            for t in texts:
                yield n, t
        for t in _axis_texts(holder) if n >= 0 else ():
            yield n, t


def _text_holders(fig):
    """The figure and its subfigures, each with -1, and the axes drawn on
    them and inside other axes, each with its panel's index; with the
    artists of each."""
    figures = [fig]
    for f in figures:
        figures += f.subfigs
        yield -1, f, [*f.texts, *f.artists, *f.legends]
    for n, panel in enumerate(fig.axes):
        axes = [panel]
        for ax in axes:
            if ax.get_visible():
                axes += ax.child_axes
                yield n, ax, ax.get_children()


def _is_shown(text, renderer):
    """Is a text drawn at all? Not when it is hidden, blank or in no colour
    (`labelcolor='none'`), when its annotation's anchor lies outside the
    panel (matplotlib leaves out one anchored in the data there, unless told
    otherwise), or when it is clipped to a panel it lies wholly outside."""
    if (not text.get_visible() or not text.get_text().strip()
            or mpl.colors.to_rgba(text.get_color(), text.get_alpha())[3] == 0):
        return False
    if isinstance(text, mpl.text.Annotation) and not text._check_xy(renderer):
        return False
    clip = text.get_clip_box() if text.get_clip_on() else None
    return clip is None or clip.overlaps(mpl.text.Text.get_window_extent(text, renderer))


def _inked(text, canvas):
    """The pixels a text's letters cover by more than half, drawn alone on
    `canvas`, and those between the top and the foot of each column of them:
    the first row and column of the smallest block holding them, and the
    block. Two texts that touch within a pixel share none; of a 0 printed
    half over a 1, whose strokes cross in a pixel or two, half is shared.

    The letters settle what boxes around them cannot. Every box keeps room
    for accents and tails whether there are any or not, that of 1,000 for
    the comma's under every digit, so boxes meet where nothing does, as at
    the corner two axes start from; and measured any smaller they would let
    through rows that do overprint."""
    bare = copy.copy(text)
    bare._bbox_patch = None   # the frame or the halo round them is not letters
    bare.set_path_effects([])
    bare.set_color('black')
    bare.set_alpha(None)
    canvas.clear()
    mpl.text.Text.draw(bare, canvas)
    ink = np.asarray(canvas.buffer_rgba())[..., 3] > 127
    ink = np.maximum.accumulate(ink, axis=0) & np.maximum.accumulate(ink[::-1], axis=0)[::-1]
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if not len(rows):
        return 0, 0, np.zeros((0, 0), bool)
    return rows[0], cols[0], ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].copy()


def _overlap(a, b, least):
    """Whether two blocks of letters have more than `least` pixels in common,
    in more than one row and one column, or not at the rim of both: letters
    that touch may share one, text being drawn at whole pixels, and a minus
    sign is one pixel high."""
    top, left = max(a[0], b[0]), max(a[1], b[1])
    bottom = min(a[0] + a[2].shape[0], b[0] + b[2].shape[0])
    right = min(a[1] + a[2].shape[1], b[1] + b[2].shape[1])
    if bottom <= top or right <= left:
        return False
    one, other = (m[top - r:bottom - r, left - c:right - c] for r, c, m in (a, b))
    both = one & other
    if both.sum() <= least:
        return False
    if min(both.any(axis=0).sum(), both.any(axis=1).sum()) > 1:
        return True
    deep = [_within(m)[top - r:bottom - r, left - c:right - c] for r, c, m in (a, b)]
    return bool((both & (deep[0] | deep[1])).sum() > least)


def _within(ink):
    """The pixels of a block of letters with another on each of their four
    sides."""
    m = np.pad(ink, 1)
    return ink & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]


def _skyline(text, panel):
    """The boxes a text's letters fill, a pixel wide each, from the foot of
    the column to its top, in axes fraction. A column between two letters is
    as tall as the two around it, so that an edge passing between two words
    meets it."""
    size = panel.ax.figure.figure.bbox.size
    canvas = RendererAgg(*size, panel.ax.figure.dpi)
    top, left, ink = _inked(text, canvas)
    full = np.flatnonzero(ink.any(axis=0))
    if not len(full):
        return []
    column = np.arange(ink.shape[1])
    before, after = full[np.searchsorted(full, column, side='right') - 1], full[np.searchsorted(full, column)]
    first, last = ink.argmax(axis=0), ink.shape[0] - ink[::-1].argmax(axis=0)   # rows from the top
    high = canvas.height - top - np.minimum(first[before], first[after])
    low = canvas.height - top - np.maximum(last[before], last[after])
    return [Bbox(panel.inv.transform([(left + c, low[c]), (left + c + 1, high[c])])) for c in column]


# The least room between two words on one line, in type sizes: half a space.
# With less, the years of an axis read as one long number. Letters are up to
# 3% wider in a PDF than on screen, which it covers as well.
_WORD_GAP = 0.15


def _run_together(a, b, renderer):
    """Whether two texts stand on one line, level or slanted, with less than
    `_WORD_GAP` between them, the spaces either begins or ends with counted
    as room: a title in several colours is written in such pieces."""
    words = []
    for t in (a, b):
        x, y = t.get_transform().transform((float(t.convert_xunits(t._x)),
                                            float(t.convert_yunits(t._y))))
        turn = np.deg2rad(t.get_rotation())
        for line, _, *start in t._get_layout(renderer)[1]:
            if line.strip():
                part, math_ = t._preprocess_math(line)
                full, short, bare = (
                    renderer.get_text_width_height_descent(s, t.get_fontproperties(), math_)[0]
                    for s in (part, part.lstrip(), part.strip()))
                # From matplotlib 3.11 `start` is a pair in itself.
                first = np.ravel(start) + (x, y) + (full - short) * np.array([np.cos(turn), np.sin(turn)])
                words.append((t, first, bare, turn, renderer.points_to_pixels(t.get_fontsize())))
    for (one, p, w, turn, s), (other, q, v, turned, z) in combinations(words, 2):
        if one is other or abs(np.sin(turn - turned)) > 0.01 or np.cos(turn - turned) < 0:
            continue
        ahead = float((q - p) @ (np.cos(turn), np.sin(turn)))
        above = float((q - p) @ (-np.sin(turn), np.cos(turn)))
        size = min(s, z)
        if abs(above) < 0.3 * size and -v < ahead + _WORD_GAP * size and ahead < w + _WORD_GAP * size:
            return True
    return False


def _overprinted(fig, renderer, panels):
    """The pairs of texts printed over each other, or run together on one
    line, that `collisions` does not find panel by panel: tick labels, axis
    labels, titles and figure-level text, among themselves, with the labels
    in the panels and across panels.

    The same words in the same place read as one, and are left out: an axes
    laid over another for a second scale prints the shared axis again. So
    are the pieces of one key or legend, which it sets out itself."""
    seen, drawn = set(), []
    for n, t in _drawn_texts(fig):
        if id(t) not in seen and _is_shown(t, renderer):
            seen.add(id(t))
            drawn.append((n, t))
    # What `_over_labels` compares: a panel's annotations and boxed keys, and
    # the y-axis with the labels that share its margin.
    inside, margin = {}, {}
    for n, panel in enumerate(panels):
        for t in chain(panel.ax.texts, *(texts for texts, _ in panel.packed)):
            inside[id(t)] = n
        if any(getattr(t, '_figtools_left', False) for t in panel.ax.texts):
            margin |= {id(t): n for t in _margin_texts(panel.ax, 'left')}
    piece = {id(t): id(a) for _, _, artists in _text_holders(fig)
             for a, ts in _text_blocks(artists) for t in ts}
    size = np.array([renderer.points_to_pixels(t.get_fontsize()) for _, t in drawn])
    boxes = np.array([mpl.text.Text.get_window_extent(t, renderer).extents
                      for _, t in drawn]).reshape(-1, 4)
    room = _WORD_GAP * size.max(initial=0)
    low, high = boxes[:, :2] - room / 2, boxes[:, 2:] + room / 2
    close = np.triu(((low[:, None] < high) & (high[:, None] > low)).all(axis=2), 1)
    canvas = RendererAgg(*fig.bbox.size, fig.dpi)
    letters = cache(lambda i: _inked(drawn[i][1], canvas))
    out = []
    for i, j in np.argwhere(close):
        (n, a), (_, b) = drawn[i], drawn[j]
        if a.get_text() == b.get_text() and np.abs(boxes[i] - boxes[j]).max() < 0.5:
            continue
        if any(id(a) in same and same[id(a)] == same.get(id(b)) for same in (inside, piece)):
            continue
        if any(getattr(s, '_figtools_left', False) and margin.get(id(t)) == inside[id(s)]
               for s, t in ((a, b), (b, a))):
            continue
        # The least that counts is three pixels at the usual type size.
        if (_run_together(a, b, renderer)
                or _overlap(letters(i), letters(j), 0.012 * min(size[i], size[j]) ** 2)):
            out.append((n, 'text/text', f'{_words(a)!r} over {_words(b)!r}'))
    return out


def _words(text):
    """A text on one line, as the reports quote it."""
    return ' '.join(text.get_text().split())


def _off_the_edge(fig, renderer):
    """Each text that runs off the figure."""
    w, h = fig.bbox.width, fig.bbox.height
    for n, t in _drawn_texts(fig):
        if _is_shown(t, renderer):
            b = mpl.text.Text.get_window_extent(t, renderer)
            if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > w + 0.5 or b.y1 > h + 0.5:
                yield n, 'text/edge', f'{_words(t)!r} runs off the figure'


class _Label(NamedTuple):
    """A label in a panel, a boxed key or legend counting as one, with what
    decides which things it may lie on. Places are fractions of the panel."""

    text: str
    box: Bbox
    artist: mpl.text.Text = None   # None for a box of several texts
    mark: bool = False      # a name that is itself the mark (`label_scatter`)
    area: bool = False      # the name of an area (`label_area`)
    anchor: np.ndarray = None   # the point of the data it is written for
    home: np.ndarray = None     # where it is pinned, which decides its shape
    letters: list = None    # the boxes of its letters, if it was placed by them


def _labels(panel):
    """The labels of a panel that are drawn: its texts and boxed keys."""
    out = []
    for t in panel.ax.texts:
        if not _is_shown(t, panel.renderer):
            continue
        # A direct label is anchored to a point on its own line, so the line
        # necessarily reaches it. Only an intrusion away from that anchor is
        # a collision. An area's name is anchored in its area, not on a
        # line, so no line is excused near it.
        area, anchor = getattr(t, '_figtools_area', False), None
        if isinstance(t, mpl.text.Annotation) and t.xycoords == 'data' and not area:
            anchor = _to_axes(panel.ax, [_plotted(panel.ax, t.xy)])[0]
        # Where a text is pinned in the data, which decides the shape it
        # belongs to: an annotation's anchor, or a plain text's position. An
        # area's name belongs inside its area, so it gets no home there, and
        # crossing the area's edge is reported.
        home = anchor
        if anchor is None and not area and t.get_transform() is panel.ax.transData:
            home = _to_axes(panel.ax, [_plotted(panel.ax, t.get_position())])[0]
        out.append(_Label(_words(t), panel.box(t), t, getattr(t, '_figtools_mark', False), area, anchor, home,
                          _letter_boxes(t, panel.renderer, panel.inv)
                          if getattr(t, '_figtools_beside', False) else None))
    return out + [_Label(' '.join(_words(t) for t in texts), box)
                  for texts, box in panel.packed]


def _bent_fits(ax):
    """Each fitted line whose axis is not linear. The helpers refuse a fit on
    such an axis; its scale may be set later."""
    for scale in {ax.get_xscale(), ax.get_yscale()} - {'linear'}:
        for helper in {a._figtools_fit for a in [*ax.get_lines(), *ax.texts]
                       if hasattr(a, '_figtools_fit') and a.get_visible()}:
            yield 'fit/scale', (f"{helper}'s fit is a straight line in the "
                                f'values given, drawn on a {scale} scale')


def _vanished(artist, panel, n):
    """Which of an artist's `n` marks show nothing though they were asked for
    an outline, one in a colour that shows but with no width: those with no
    fill, and those filled with the panel's own colour, as a hollow dot is
    with white, which show only over something coloured."""
    lw = np.atleast_1d(artist.get_linewidth())
    edges, faces = (np.reshape(np.asarray(c, float), (-1, 4)) for c in (artist.get_edgecolor(), artist.get_facecolor()))
    if (not artist.get_visible() or artist.get_hatch() or artist.get_path_effects() or lw.all()
            or not len(edges)):
        return np.zeros(n, bool), np.zeros(n, bool)
    if isinstance(artist, mpl.patches.FancyArrowPatch) and not np.any(artist._get_path_in_displaycoord()[1]):
        faces = faces[:0]   # an arrow drawn as a line, whose fill colour is for nothing
    under = _behind(panel)

    def each(seen):
        return seen[np.arange(n) % len(seen)] if len(seen) else np.zeros(n, bool)
    lost = each(_unlike(edges, under)) & (lw[np.arange(n) % len(lw)] == 0)
    filled = each(faces[:, 3] > 0)
    return lost & ~filled, lost & filled & ~each(_unlike(faces, under))


def _unlike(colors, under, by=0.002):
    """Which of these colours are told from the colour `under` them, seen
    through them where they are transparent."""
    return colors[:, 3] * np.abs(colors[:, :3] - under[:3]).max(axis=1) > by


def _behind(panel):
    """The colour a panel's marks are drawn on."""
    return next((a.get_facecolor() for a in panel.axes if a.patch.get_visible() and a.get_facecolor()[3] > 0),
                panel.ax.figure.figure.get_facecolor())


def _coloured(panel):
    """What a mark in the panel's own colour shows on, as outlines in
    fractions of the panel: each image and grid of cells, and the filled
    shapes and contour layers of a colour well apart from the panel's. A
    fifth of the way to black is enough, as the grey of a bar; the tint of a
    confidence band is not."""
    for art in panel.ax.get_children():
        if not art.get_visible() or art is panel.ax.patch:
            continue
        spread = isinstance(art, mpl.collections.Collection) and len(art.get_offsets()) > 1   # as the cells of `hexbin`
        corners = None   # of what is taken whole, in pixels
        if isinstance(art, (mpl.image.AxesImage, mpl.collections.QuadMesh)):
            corners = art.get_window_extent(panel.renderer).get_points()
        elif isinstance(art, mpl.collections.TriMesh):
            corners = art.get_transform().transform(np.concatenate([p.vertices for p in art.get_paths()]))
        elif spread and isinstance(art, mpl.collections.PolyCollection):
            corners = art.get_offset_transform().transform(_offsets(art))
        if corners is not None:
            corners = panel.inv.transform(corners)
            (x0, y0), (x1, y1) = np.nanmin(corners, axis=0), np.nanmax(corners, axis=0)
            yield mpl.path.Path([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
        elif not spread and isinstance(art, (mpl.patches.Patch, mpl.collections.PolyCollection,
                                             mpl.collections.PatchCollection, mpl.contour.ContourSet)):
            paths = [art.get_path()] if isinstance(art, mpl.patches.Patch) else art.get_paths()
            seen = _unlike(np.reshape(np.asarray(art.get_facecolor(), float), (-1, 4)), _behind(panel), by=0.18)
            for i, path in enumerate(paths):
                if len(seen) and seen[i % len(seen)] and len(path.vertices) > 2:
                    yield panel.inv.transform_path(art.get_transform().transform_path(path))


def _on_colour(panel, boxes):
    """Which marks in the panel's own colour show, given the box of each, one
    (x0, y0, x1, y1) a row in fractions of the panel: those whose middle is on
    something coloured, and those between two coloured things, as the middle
    category of a stacked bar. One that only stands next to a coloured bar
    has no edge on its other side."""
    (x0, y0, x1, y1), e = boxes.T, 0.002
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    probes = np.concatenate([np.column_stack(p) for p in
                             ((x, y), (x0 - e, y), (x1 + e, y), (x, y0 - e), (x, y1 + e))])
    on = np.zeros(len(probes), bool)
    for path in _coloured(panel):
        box = path.get_extents()
        near = np.flatnonzero(~on & (probes >= box.min).all(axis=1) & (probes <= box.max).all(axis=1))
        if len(near):
            on[near] = path.contains_points(probes[near])
    middle, left, right, low, high = on.reshape(5, -1)
    return middle | (left & right) | (low & high)


def _invisible(panel):
    """The marks that were asked for an outline and of which nothing shows
    (`_vanished`).

    Under `setup` a shape has an outline only where it is given a width
    (`patch.linewidth` is 0), so hollow dots, hollow bars, a step histogram or
    an arrow drawn as a line vanish without one, and leave a panel with its
    axes and ticks. Passed over is what the code can have meant: a mark with
    no colour for an outline, one that is clear, empty, hatched or out of
    view, and lines and contours, whose width `setup` leaves alone."""
    ax, lost = panel.ax, Counter()

    def in_view(path, artist):
        """Whether a shape has any extent, and some of it in view."""
        pts = _on_panel(ax, artist, path.vertices)
        pts = pts[np.isfinite(pts).all(axis=1)]
        (x0, y0), (x1, y1) = _shown_within(artist, ax)
        return len(pts) > 0 and np.ptp(pts, axis=0).min() > 1e-9 and Bbox.from_extents(x0, y0, x1, y1).overlaps(
            Bbox([pts.min(axis=0), pts.max(axis=0)]))

    def gone(artist, paths=None, points=None):
        """Which of an artist's marks show nothing where they lie, given
        their outlines or, for dots, where they are in the panel."""
        empty, white = _vanished(artist, panel, len(paths if points is None else points))
        if white.any():
            boxes = (np.hstack([points, points]) if points is not None else np.array(
                [panel.inv.transform_path(artist.get_transform().transform_path(path)).get_extents().extents
                 for path in paths]))
            white[white] = ~_on_colour(panel, boxes[white])
        return empty | white

    bars = {id(r): c for c in ax.containers if isinstance(c, mpl.container.BarContainer) for r in c.patches}
    # What `indicate_inset` draws is an artist of its own from matplotlib 3.10.
    frames = [a.rectangle for a in ax.artists if hasattr(a, 'rectangle') and a.get_visible()]
    for pa in [*ax.patches, *frames]:
        arrow = isinstance(pa, mpl.patches.FancyArrowPatch)
        if (gone(pa, [pa.get_path()]).any() and pa.get_linestyle() not in ('None', 'none', ' ', '')
                and (arrow or in_view(pa.get_path(), pa))):
            lost['bar' if id(pa) in bars else 'arrow' if arrow else type(pa).__name__, _name(bars.get(id(pa), pa))] += 1
    for coll in ax.collections:
        # Faces coloured by a variable are the data, whatever colour they come to.
        if (isinstance(coll, (mpl.collections.LineCollection, mpl.contour.ContourSet))
                or (coll.get_array() is not None and coll.get_fill())):
            continue
        if isinstance(coll, mpl.collections.PathCollection):
            off = _offsets(coll)
            pts = panel.inv.transform(coll.get_offset_transform().transform(off))
            lacking = gone(coll, points=pts)
            if lacking.any():
                sizes = coll.get_sizes()
                lacking &= (_falls_in(pts, _shown_within(coll, ax))
                            & (np.resize(sizes, len(off)) > 0 if len(sizes) else True))
                lost['marker', _name(coll)] += int(lacking.sum())
        elif isinstance(coll, mpl.collections.QuadMesh):
            lost['grid of cells', _name(coll)] += int(_vanished(coll, panel, 1)[0][0])
        else:
            paths = coll.get_paths()
            lost[type(coll).__name__, _name(coll)] += sum(
                bool(in_view(paths[i], coll)) for i in np.flatnonzero(gone(coll, paths)))
    for (thing, name), n in lost.items():
        if n:
            yield 'mark/invisible', (f"nothing shows of {n} {thing}{'s' if n > 1 else ''}"
                                     f"{'' if name == 'unlabelled' else f' {name!r}'}: no fill that shows, and an "
                                     'outline of width 0; pass lw=1, or call set_linewidth(1) on it')
    for t in ax.texts:
        arrow = getattr(t, 'arrow_patch', None)
        if (arrow is not None and t.get_visible() and t._check_xy(panel.renderer)
                and any(v[0] for v in _vanished(arrow, panel, 1))):
            whose = f'the arrow of {_words(t)!r}' if _words(t) else 'an arrow'
            yield 'mark/invisible', (f'nothing shows of {whose}: no fill that shows, and a line of width 0; '
                                     "pass 'lw': 1 in arrowprops")


def _over_labels(labels, panel, pad):
    """Each label over another, or over what the y-axis writes."""
    for one, other in combinations(labels, 2):
        # Names that are the marks themselves are data: two of them
        # overlapping are overlapping observations, which the figure is
        # supposed to show. Any other label over one hides an observation.
        if not (one.mark and other.mark) and _pad_box(one.box, pad).overlaps(other.box):
            yield 'label/label', f'{one.text!r} over {other.text!r}'
    # Labels at the lines' starts share the left margin with the y-axis,
    # which other labels have no cause to reach.
    left = [b for b in labels if getattr(b.artist, '_figtools_left', False)]
    for t in _margin_texts(panel.ax, 'left') if left else ():
        box = panel.box(t)
        for b in left:
            if _pad_box(b.box, pad).overlaps(box):
                yield 'label/label', f"{b.text!r} over the y-axis's {_words(t)!r}"
    # A name at a line's end reads as one of the numbers when it stands in
    # their column, between two of them too.
    right = [b for b in labels if getattr(b.artist, '_figtools_right', False)]
    for numbers, *ends in _right_columns(panel.ax, numbers=True) if right else ():
        first, last = panel.inv.transform([(x, 0) for x in ends])[:, 0]
        for b in right:
            if b.box.x1 > first and b.box.x0 < last:
                yield 'label/label', (f'{b.text!r} in the column of the numbers on the right, '
                                      f'such as {_words(numbers[0])!r}')


def _misplaced(labels):
    """Each label its helper found no place for."""
    for b in labels:
        # A label naming a rule in place hovers over nothing outside the panel.
        if getattr(b.artist, '_figtools_inside', False) and (
                b.box.x0 < -0.005 or b.box.y0 < -0.005 or b.box.x1 > 1.005 or b.box.y1 > 1.005):
            yield 'label/outside', f'{b.text!r} sits outside its panel'
        if getattr(b.artist, '_figtools_unplaced', False):
            yield 'label/area', (f'{b.text!r} found no spot in or beside '
                                 f'its area, nothing of which shows in the panel')
        if getattr(b.artist, '_figtools_astray', None):
            yield 'label/place', f'{b.text!r} {b.artist._figtools_astray}'


def _over_lines(labels, panel, pad):
    """Each label on a plotted line or stroke. A name that is itself the mark
    sits on lines as a dot would. A series of markers alone has no line, and
    is measured by them."""
    curves = [(_name(ln), path) for ln, path in panel.lines if _joined(ln)]
    curves += [('unlabelled stroke', path) for path in panel.strokes]
    for b in labels:
        for name, path in curves if not b.mark else ():
            away = path if b.anchor is None else path[_away(path, b.anchor)]
            # A name placed by its letters (`label_lines_inside`) is checked
            # by them: on a slope the line may pass the empty corner of its
            # box, under a short letter's end.
            if _crosses(_pad_box(b.box, pad), away) and (
                    b.letters is None or any(_crosses(_pad_box(c, pad), away) for c in b.letters)):
                yield 'label/line', f'{b.text!r} over the {name!r} line'


def _under_axes(labels, panel, pad):
    """Each label that an axes drawn over the panel, or beside it where the
    label hangs in the margin, hides in part or whole. Names that are the
    marks themselves may be hidden as the data are."""
    for ax in panel.covers:
        box = ax.bbox.transformed(panel.inv)
        for b in labels:
            if not b.mark and _pad_box(b.box, pad).overlaps(box):
                yield 'label/shape', f"{b.text!r} under {'an inset' if ax in panel.insets else 'the axes beside it'}"


def _reaches(box, boxes):
    """Which markers, given by the boxes around them, a letter reaches, each
    taken for a disc: `label_lines_inside` keeps its letters that far from
    them, where the corner of a marker's box may be nearer and empty."""
    middle, half = (boxes[:, :2] + boxes[:, 2:]) / 2, (boxes[:, 2:] - boxes[:, :2]) / 2
    return (((middle.clip(box.min, box.max) - middle) / half) ** 2).sum(axis=1) < 1


def _over_shapes_and_markers(labels, panel, pad):
    """Each label across the edge of a filled shape or on a marker."""
    for b in labels:
        if b.mark:
            continue
        box, letters = _pad_box(b.box, pad), None
        for shape in panel.shapes + (panel.layers if b.area else []):
            if (b.home is not None and _holds(shape, b.home)) or not _meets(box, shape):
                continue
            # The box keeps room under the digits for a comma's tail, which a
            # value written a few points above its bar does not fill. What
            # has a frame fills it, and an area's name needs its room.
            if b.artist is not None and not b.area and b.artist.get_bbox_patch() is None:
                if letters is None:
                    letters = [_pad_box(c, pad) for c in _skyline(b.artist, panel)]
                if not any(_meets(c, shape) for c in letters):
                    continue
            yield 'label/shape', f'{b.text!r} across the edge of the {shape.name!r} shape'
        inside = Bbox.intersection(box, Bbox.unit())
        for dots in panel.markers:
            seen = inside if dots.clipped else box
            if seen is None:
                continue
            hit = ((dots.boxes[:, 0] < seen.x1) & (dots.boxes[:, 2] > seen.x0)
                   & (dots.boxes[:, 1] < seen.y1) & (dots.boxes[:, 3] > seen.y0))
            if b.anchor is not None:
                hit &= _away(dots.centres, b.anchor)
            if b.letters is not None and hit.any():
                hit &= np.any([_reaches(_pad_box(c, pad), dots.boxes) for c in b.letters], axis=0)
            if hit.any():
                yield 'label/marker', f'{b.text!r} over the {dots.name!r} markers'


def collisions(fig, pad=0.004):
    """Report labels that overlap another label, sit on a plotted line or
    marker, or cross the edge of a filled shape, any other text printed over
    text, text that runs off the figure, and marks of which nothing shows.

    Direct labelling fails silently: a label landing on a line, or on another
    label, still renders and still raises nothing, so it survives until
    somebody looks at the picture. So does text past the figure's edge: the
    tight bounding box grows for most of it, which quietly breaks the
    figure's physical size, but never for an axis label's height, so a
    y-axis label taller than the panel is simply cut. This measures the drawn
    figure instead, once its layout stands still. Call it on any figure, not
    only ones built with `label_lines`.

    A key assembled from offset boxes (`TextArea`s packed in an
    `AnchoredOffsetbox`, `AnchoredText`) or a legend counts as one label,
    measured as the union of its texts: its pieces abut by construction, so
    only the block they make can collide with anything.

    Filled shapes are measured by their drawn outline: bars, arrows,
    rectangles and polygons, and bands (`fill_between`, `band`); contour
    lines (`contour`) count as plotted lines. A line is measured as it is
    drawn, along its steps and not across a missing value, and up to the
    panel's edge where the limits cut it off. A label may sit wholly inside
    a shape, which is text written on it, or clear of it, but not across its
    edge. A label pinned inside a shape or on its edge (an annotation's
    anchor or a plain text's position in data coordinates) belongs to that
    shape, and may cross that shape's edge: a value written at its bar's
    end, a direct label at its line's end inside the line's own band. An
    area's name (`label_area`) belongs wholly inside its area, so it has no
    such allowance, and to it alone each layer of a filled contour map
    (`contourf`) is a shape; to other labels the layers are a field of
    colour, as heatmap cells are. Where a label's box meets the edge of a
    shape its letters decide, so that a value written clear above its bar
    passes. Shaded spans (`shade`, `axvspan`, and `fill_between` with a
    height measured by the panel) are furniture a label may cross, as
    reference rules are, and strokes whose ends are measured by the panel.
    Markers, of a scatter or of a line, are measured at their drawn size,
    with the same allowance near a label's own anchor as lines.

    Axes drawn in one place, such as a panel and the second scale `twinx`
    lays over it, are read together: a label in either is measured against
    what both draw. An inset (`inset_axes`, or axes laid over a part of the
    panel by hand) hides what its background covers, so a label of the panel
    that reaches under it is reported, as a 'label/shape', and so is one that
    hangs in the margin as far as under the next panel or a colour bar; the
    inset's own labels are checked like a panel's, under the number of the
    panel that holds it.

    Tick labels, axis labels, titles and figure-level text are measured
    against one another and against the labels, in the panel or across
    panels: at a slide's size the years of an axis run together, and so do
    the titles of neighbouring panels. Two are reported when their letters
    overlap, or when they stand on one line with less than half a space
    between them.

    A reference rule's label (`refline`) names the rule in place, so one
    that sits outside its panel is reported too: no helper moves a limit
    set by hand to make room for it.

    A fit drawn by `label_scatter` or `binscatter` is reported when its axes
    were put on a scale that is not linear afterwards, where the line drawn
    is no fit.

    A label at a line's start (`label_lines` with `side='left'`) shares the
    left margin with the y-axis, so it is also measured against the axis's
    tick labels and its label. One at a line's end is reported wherever it
    stands in the column of the numbers a y-axis writes on the right, as that
    of `twinx` does: between two of them it reads as one of them.

    A line's name inside the panel (`label_lines_inside`) is measured by its
    letters as drawn, its own line included, with no allowance near an
    anchor, since it has none. It too is reported outside its panel, and
    where it stands for want of an acceptable place, even one that touches
    nothing.

    The names `label_scatter` prints are the marks themselves. They may
    overprint one another, which is overlapping observations, and sit on
    lines, shapes and markers as a dot would, so neither is reported; any
    other label over a name is a label/label collision, since it hides an
    observation.

    A mark that was asked for an outline and is drawn with none is reported
    as a 'mark/invisible': a patch, a collection or an arrow of a panel whose
    edge colour shows, whose fill does not (there is none, or it is the
    panel's own colour, as the white of a hollow dot, with nothing coloured
    below it), and whose line width is 0, which under `setup` it is unless given. Hollow dots and bars,
    `histtype='step'`, `stairs`, `indicate_inset_zoom` and the '->' of an
    annotation all vanish so. Pass `lw=1`, or `'lw': 1` in the `arrowprops`
    of an annotation. Of an arrow whose head is filled, as '-|>', the head
    shows, and it is not reported though its line is missing; nor is what has
    no edge colour, or is clear, empty, hatched or out of view.

    Returns a list of (panel, kind, description) tuples, empty when clean.
    `kind` is 'label/label', 'label/line', 'label/shape', 'label/marker',
    'label/outside', 'label/area' (the name of an area or of a shaded period
    that shows nowhere in the panel), 'label/place' (a line's name that
    `label_lines_inside` found no acceptable place for), 'text/text',
    'text/edge', 'fit/scale' or 'mark/invisible'.
    """
    with _measurable(fig):
        for _ in _layouts(fig):
            r = _renderer(fig)
            if r is None:
                raise RuntimeError(f'collisions: the window of this figure ({type(fig.canvas).__name__}) '
                                   "has no renderer to measure text with; choose matplotlib's backend "
                                   "for images, matplotlib.use('agg'), before drawing it")
            if not (found := _problems(fig, r, pad)):
                break
        return found


def _problems(fig, r, pad):
    """What `collisions` reports of the figure as it was last drawn."""
    panels = [(n, _Panel(a, r)) for n, ax in enumerate(fig.axes) for a in _and_insets([ax])]
    found = [*_off_the_edge(fig, r), *_overprinted(fig, r, [panel for _, panel in panels])]
    for n, panel in panels:
        labels = _labels(panel)
        for report in (_invisible(panel), _bent_fits(panel.ax), _over_labels(labels, panel, pad), _misplaced(labels),
                       _over_lines(labels, panel, pad), _over_shapes_and_markers(labels, panel, pad),
                       _under_axes(labels, panel, pad)):
            found += [(n, *problem) for problem in report]
    return found
