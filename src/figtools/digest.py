"""The digest of a figure, its plotted data as text a program can read, and
the companion file `save` writes it to.

A figure shows its findings to a reader who sees it and hides them from a
program: the source holds the code that made it, the file holds the drawing.
This module reads a live figure into a *digest* (`describe`), and writes it
beside the figure's files.

Beside the PDFs, each call to `save` that succeeds writes one plain-text
companion, `<path>.digest.txt` (`companion`): the figure's name; a line
`source: <file>:<line>` giving where `save` was called, and a line
`created: <file>:<line>` giving where the figure was created, each file
relative to the companion's folder and each line left out when its place
cannot be known with certainty; a `file:` line per PDF with its size; and
the digest, with every plotted value, one per line. The text is
deterministic, and the file is rewritten only when its text changes other
than in the line numbers of those two lines (`write_companion`), so it can
be tracked in version control while the PDFs are ignored. `find_companion`
goes from a PDF to its companion: `<name>.digest.txt` for `<name>.pdf`, the
same file for a variant `<name>_<target>.pdf`.

No figure file carries its digest, so neither does a paper or a page that
includes the figure. Each PDF carries one entry figtools wrote, the
fingerprint `save` compares, in its document catalog, which LaTeX never
copies into a document that includes the figure.

What a digest holds, per panel: its title, the axis labels, scales and kinds
(number, date, category); each plotted series with its label, colour and
values (lines and marker series, bars, scatters, bands, intervals, error
bars with or without their points, and contours level by level: a `region`
per layer a filled contour colours, the rings of its outline, and a
`contour` per contour line, its pieces); reference rules and shaded spans
with their in-place labels; points named in data coordinates; notes, which
are text written in axes coordinates, the lines of text packed in offset
boxes and the legend entries that name no series, each with its colour;
small image grids in full and larger ones by shape and range; and what was
not digested. A name `label_area` wrote names its area's series, marked
"named in place", and is not listed among the points. A key entry names the
unlabelled series drawn in its colour, marked "named by the key": an entry
of `key`, a line of a key packed from offset boxes, an entry of the legend
or, in a panel without one, of a legend the figure holds for its panels. An
unlabelled line is told by all in which the entries of the legend differ,
its dashes, marker and width too, and has two names joined, "North, before",
where one part of the legend names the colours and another the dashes, as
seaborn's does. Other notes, such as a panel letter, name no series. Values
keep six significant digits.

Where the bars, points, intervals or error bars of one series differ in
colour, the series has no colour of its own, so no key entry names it, and
ends in a column with each one's: `colour`, as `#0077bb`, or `none` for one
left hollow. Of a scatter coloured by a variable, the column holds that
variable, under `colour value`. In the dict of `describe` they are the lists
`colors` and `color_values`, where `color` is None. A marker size that varies
is remarked on and not listed.

The strokes of one collection, as `vlines`, `hlines` and `dotplot(ci=)` draw
them, are a series of intervals: where each stands, `at`, and what it spans,
`from` and `to`, all vertical or all horizontal. Strokes at a slant, and all
of them where a collection holds both directions, are listed by their two
ends, as `x0`, `y0`, `x1`, `y1`. Curves drawn as one collection are one line,
with a row of missing values between two of them, as a broken line has. The
stems of `dotplot` are left out: they say no more than its dots.

A band has a row per place it was given at, `x`, `lo` and `hi`, and one drawn
along y, as by `fill_betweenx` or `violinplot`, has `y`, `x lo` and `x hi`.
Where an edge jumps, as in a band drawn in steps, a place has two rows, the
bounds before it and after. A filled area with no two edges at the same
places is no band, and is remarked on, as are arrow fields and the cells of
`hexbin` and `pcolor`. The cells of `pcolormesh`, and so of seaborn's
`heatmap`, are an image when they are all of one size.

On an axis with names on its ticks, categories plotted as such or ticks given
labels by hand, a series is written by those names when each of its positions
there has one, and otherwise by its positions throughout, as bars beside each
other at every category are. The line `x ticks: 0 "North", 1 "Centre"`
(`xticks` in the dict, as pairs, and so for y) then says which name stands
where. It is there when something on the axis is by position, when bars run
along it, whose lengths are always written as numbers, when the panel holds an
image, whose rows and columns the names are of, and when the names are numbers
other than the positions, as the percent of a share, where one series by
position puts the whole axis by position. It is left out where the labels only
write the positions out, as is a tick that stands past the panel's edge and
past everything plotted.

Rules and spans are told from series by their transform: along one axis they
stand at a value, and along the other they cross the panel. So strokes and
filled areas drawn across the whole panel with `ax.get_xaxis_transform()` are
rules and spans too, as those of `axvline` and `axvspan` are. Whatever else
stands at a height of the panel, such as a rug or a line drawn by hand as a
key, has no value there, and is among what was not digested. A rule or a span
is named by the label `refline` or `shade` wrote, else by the `label=` it was
drawn with, else by a text written beside it by hand: on the rule, or alone
in the span, and not one of a row of texts, as the sample sizes along an
event study are.

The axes are the panels, numbered in the order the figure holds them. One
laid over another is "a second axis over panel 1" (`twin_of`), and the insets
come after all the others, each "an inset in panel 1" (`inset_of`). A colour
bar that matplotlib put beside panels, or drawn in an inset, is no panel:
what it says it shows, its title and label, is the line `colour bar:` of the
panels it was drawn for (`color_bars`). A panel with
several titles has a line for each (`title` and `more_titles`), and the label
of a secondary axis is the line `second x axis:` (`second_axes`). Before the
panels stand the figure's own title, its shared axis labels as `x:` and `y:`
(`xlabel`, `ylabel`), and as notes its other texts, the entries of its
legends that name no series, and the titles of its subfigures. Of a 3D panel
there are only the titles and the three axis labels, and a remark that the
rest was not digested, as there is for a table.

What is hidden or was taken off the figure is not listed, and a point of a
scatter that is masked, or is not drawn for want of a value to be coloured by,
is missing in both coordinates, as it is in the figure; a stroke so left out is
not listed. Bars along a date axis have the date
they start at as their `base`, and a note with the unit of their lengths. An
image given its extent by hand says at which end its first row of values
stands, `first row at y = 1` (`first_row`); of any other the order of the
extent says it.
"""

import contextlib
import hashlib
import math
import os
import re
import sys
import time
import warnings
import weakref
from bisect import bisect_left
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import matplotlib.category
import matplotlib.contour
import matplotlib.dates as mdates
import matplotlib.offsetbox
import matplotlib.quiver
import matplotlib.table
import numpy as np

from ._measure import _joined, _marked
from ._names import (
    _hex,
    _is_empty,
    _known_names,
    _packed_entries,
    _samples,
    _shared_entries,
)

COMPANION = '.digest.txt'   # the suffix of the companion `save` writes beside a figure's PDFs


# --- reading a figure ---------------------------------------------------------

def _num(f):
    """A float as an int when whole, else to six significant digits."""
    if abs(f) < 1e15 and f == round(f):
        return round(f)
    return float(f'{f:.6g}')


def _value(v):
    """A number as the digest holds it, None when it is missing."""
    return None if v is None or not np.isfinite(v) else _num(float(v))


def _period_name(axis, converter):
    """For an axis pandas' own `.plot()` drew against dates, a function from
    a position to the period there, such as 2000-01 or 2000Q1; None for any
    other axis.

    Pandas plots a regular dated index by the number of periods since 1970,
    months or quarters or years, which read as matplotlib's days since 1970
    would be dates in 1970 whatever the data. The axis carries the frequency
    that says what a position counts, and keeps it when it is cleared, so
    the converter says whether positions are periods at all.
    """
    if type(converter).__name__ != 'PeriodConverter' or getattr(axis, 'freq', None) is None:
        return None
    pandas = sys.modules['pandas']

    def name(v):
        whole = math.floor(v + 1e-6)
        part = v - whole
        with warnings.catch_warnings():   # pandas is dropping periods of business days
            warnings.simplefilter('ignore', FutureWarning)
            period = pandas.Period(ordinal=whole, freq=axis.freq)
            if part < 1e-6:
                return str(period)
            # Between two periods, where a rule or a span may stand: the moment.
            start, after = period.start_time, (period + 1).start_time
        return (start + part * (after - start)).isoformat(timespec='minutes')
    return name


def _number_at(label, at):
    """Whether a tick's label is the position `at` written out, rounded
    perhaps, as '1,000' is at 1000 and '0.33' at a third, or another number,
    as the 50 per cent at 0.5 is; None for a label that is no number."""
    plain = label.replace('\N{MINUS SIGN}', '-')
    number = None
    for text in (plain, re.sub(r'[,\s]', '', plain), plain.replace(',', '.')):
        try:
            off = abs(float(text) - at)
        except ValueError:
            continue
        number = bool(number) or off < 0.5 * 10.0 ** -len(text.partition('.')[2])
    return number


class _Names:
    """The names written on the ticks of an axis, from `names`, position to
    label. `by_hand` says they were put there over positions in numbers, and
    are not the data themselves, as strings plotted directly are."""

    def __init__(self, names, by_hand):
        self.ticks = sorted((at, label) for at, label in names.items() if label.strip())
        numbers = [_number_at(label, at) for at, label in self.ticks]
        self.plain = all(numbers)   # the positions written out, which name nothing
        # Labels that could be taken for positions, and are others: the
        # percent of a share, or the years of bars that stand at 0, 1, 2.
        self.renumbered = by_hand and False in numbers
        # A number stands for its tick only at a whole position, where it may
        # be the name of a row: at any other it is the value there, rounded.
        self.named = [tick for tick, number in zip(self.ticks, numbers, strict=True)
                      if number is None or tick[0] == round(tick[0])]
        self.slack = 1e-9 * (max((abs(at) for at, _ in self.ticks), default=0) or 1)

    def at(self, position):
        """The name at a position, None where no named tick stands."""
        i = bisect_left(self.named, position - self.slack, key=lambda tick: tick[0])
        near = i < len(self.named) and self.named[i][0] <= position + self.slack
        return self.named[i][1] if near else None


class _Spot(NamedTuple):
    """A position on an axis with names on its ticks, and the name there or
    None: what an entry holds until `_Reading.settle` knows which to write."""

    axis: str
    at: float
    name: str | None


def _unsettled(v):
    """The `_Spot`s among the values of an entry, at any depth."""
    if isinstance(v, _Spot):
        yield v
    elif isinstance(v, (list, dict)):
        for w in v.values() if isinstance(v, dict) else v:
            yield from _unsettled(w)


def _settled(v, by_position):
    """A value of an entry with each spot in it written as its name, or as
    its position on the axes in `by_position`."""
    if isinstance(v, _Spot):
        return v.at if v.axis in by_position else v.name
    return [_settled(w, by_position) for w in v] if isinstance(v, list) else v


def _axis_kind(axis):
    """How an axis is read: ('number' | 'date' | 'category', what turns a
    position into its label: the `_Names` of its ticks, or for pandas'
    periods a function)."""
    fmt = axis.get_major_formatter()
    conv = (axis.get_converter() if hasattr(axis, 'get_converter')
            else getattr(axis, 'converter', None))
    period = _period_name(axis, conv)
    if period is not None:
        return 'date', period
    if 'Date' in type(conv).__name__ or 'Date' in type(fmt).__name__:
        return 'date', None
    if isinstance(fmt, matplotlib.category.StrCategoryFormatter):
        # Strings plotted directly: the formatter holds category -> position.
        units = getattr(fmt, '_units', None) or getattr(axis.get_units(), '_mapping', {})
        return 'category', _Names({float(v): str(k) for k, v in dict(units).items()}, by_hand=False)
    # Ticks set by hand with labels (`set_yticks(y, labels)`): a fixed locator
    # with a fixed formatter, or the dict-backed function formatter matplotlib
    # builds for it. Any other function formatter is a number format.
    locator = axis.get_major_locator()
    fixed = isinstance(fmt, mpl.ticker.FixedFormatter) or (
        isinstance(fmt, mpl.ticker.FuncFormatter)
        and getattr(getattr(fmt.func, 'func', None), '__name__', '') == '_format_with_dict')
    if isinstance(locator, mpl.ticker.FixedLocator) and fixed:
        locs = list(locator.locs)
        mapping = {float(loc): str(fmt(loc, i)) for i, loc in enumerate(locs) if str(fmt(loc, i))}
        if mapping:
            return 'category', _Names(mapping, by_hand=True)
    return 'number', None


def _reader(name, kind, mapping):
    """A function turning one coordinate on the axis `name`, 'x' or 'y', into
    the value recorded; where its ticks carry names, into a `_Spot`."""
    def read(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return str(v)
        if not np.isfinite(f):
            return None
        if kind == 'date' and mapping is not None:
            return mapping(f)
        if kind == 'date':
            t = mdates.num2date(f)
            if (t.hour, t.minute, t.second, t.microsecond) == (0, 0, 0, 0):
                return t.date().isoformat()
            return t.replace(tzinfo=None).isoformat(timespec='minutes')
        return _num(f) if mapping is None else _Spot(name, _num(f), mapping.at(f))
    return read


def _quoted(name):
    """A name in quotes, to follow what it names; nothing for no name."""
    return f' "{" ".join(str(name).split())}"' if name else ''


def _label(artist):
    lab = artist.get_label()
    lab = str(lab) if lab is not None else ''
    return None if not lab or lab.startswith('_') else lab


def _color(c):
    try:
        return mpl.colors.to_hex(c)
    except (ValueError, TypeError):
        return None


def _first_color(colors):
    colors = np.atleast_2d(np.asarray(colors))
    return _color(colors[0]) if len(colors) and colors.shape[-1] in (3, 4) else None


def _any_color(c):
    """A colour given as a name, a tuple or an array of them, as hex; None
    when there is none."""
    if isinstance(c, str):
        return _color(c)
    a = np.asarray(c)
    if not a.size:
        return None
    return _color(tuple(a)) if a.ndim == 1 else _first_color(a)


def _cycled(items, n):
    """One of `items` for each of `n` things drawn, going round them when
    there are fewer, as matplotlib does with the colours of a collection;
    None for each when there are none."""
    items = list(items)
    return [items[i % len(items)] if items else None for i in range(n)]


def _coloring(colors, values=None):
    """The entries of a series that say its colour, from the colours of its
    items, as RGBA: the one `color` they share, or None and the list of each
    one's own in `colors`, 'none' for one left hollow.

    When matplotlib takes the colours from a variable (`values`, one per
    item), `color_values` lists that variable instead: the colours are worked
    out as the figure is drawn, and until then are those of no value.
    """
    if values is not None:
        return {'color': None, 'color_values': [_value(v) for v in values]}
    # `_cycled` repeats one colour for every item, of which there may be a million.
    hexes = {id(c): None if c is None else _color(c) for c in {id(c): c for c in colors}.values()}
    shown = [hexes[id(c)] for c in colors]
    if len(set(shown)) < 2:
        return {'color': shown[0] if shown else None}
    return {'color': None, 'colors': ['none' if c is not None and c[3] == 0 else h
                                      for c, h in zip(colors, shown, strict=True)]}


def _mapped(artist, n):
    """The values an artist takes the colours of its `n` items from, NaN for
    a missing one; None when they are given as colours."""
    values = artist.get_array()
    if values is None:
        return None
    return _cycled(np.ma.filled(np.ma.asarray(values, float), np.nan).ravel(), n)


def _uncoloured(coll, values):
    """Which items of a collection are not drawn for want of a colour: those
    whose value is missing among `values`, as `_mapped` gives them, in a
    colour map that shows a missing value as nothing, as most do. One with an
    outline of a colour of its own is drawn all the same."""
    unseen = np.zeros(len(values), bool)
    if coll.get_cmap().get_bad()[3] > 0:
        return unseen
    # As matplotlib decides, when it draws, what takes its colours from the
    # values: the faces, and the outlines with them or where there are no faces.
    def given(color, word):
        return isinstance(color, str) and color == word
    face, edge = coll._original_facecolor, coll._original_edgecolor
    mapped = edge is None if given(face, 'none') else given(edge, 'face')
    edges, widths = [] if mapped else coll.get_edgecolor(), coll.get_linewidths()
    for i in np.flatnonzero(~np.isfinite(values)):
        unseen[i] = not (len(edges) and edges[i % len(edges)][3] > 0 and widths[i % len(widths)] > 0)
    return unseen


def _handle_color(h):
    """The colour a legend entry's handle is drawn in; None when it has none
    to read, takes it from a variable, or draws nothing, as beside a title
    written as an entry."""
    if isinstance(h, mpl.collections.Collection) and h.get_array() is not None:
        return None
    if isinstance(h, mpl.lines.Line2D) and not (_joined(h) or _marked(h)):
        return None
    for get in ('get_color', 'get_facecolor'):
        c = _any_color(getattr(h, get)()) if hasattr(h, get) else None
        if c:
            return c
    return None


def _stacks(artist):
    """Does the artist stack anything vertically inside itself?"""
    return any(isinstance(c, mpl.offsetbox.VPacker) or _stacks(c) for c in artist.get_children())


def _packs(artist):
    """Does the artist pack text side by side or in a stack, as a key built
    from offset boxes does? A lone `AnchoredText`, such as a panel letter,
    packs nothing."""
    return any(isinstance(c, (mpl.offsetbox.HPacker, mpl.offsetbox.VPacker)) or _packs(c)
               for c in artist.get_children())


def _text_lines(artist):
    """The lines of text an artist draws inside itself, each a list of its
    pieces as (text, colour). Texts packed side by side in an `HPacker` read
    as one line, as the coloured words of a key do; any other text is a
    line of its own."""
    if isinstance(artist, mpl.text.Text):
        return [[(artist.get_text(), _color(artist.get_color()))]] if artist.get_visible() else []
    kids = [c for c in artist.get_children() if c.get_visible()]
    lines = [line for c in kids for line in _text_lines(c)]
    if isinstance(artist, mpl.offsetbox.HPacker) and not _stacks(artist):
        return [[p for line in lines for p in line]] if lines else []
    return lines


def _line_note(parts):
    """One line of boxed text as a note: its words, with its colour when it
    has one, and each coloured piece when its words differ in colour."""
    note = {'text': ' '.join(''.join(t for t, _ in parts).split())}
    pieces = [(' '.join(t.split()), c) for t, c in parts if t.strip()]
    colors = {c for _, c in pieces}
    if len(colors) == 1:
        note['color'] = colors.pop()
    elif colors:
        note['parts'] = [{'text': t, 'color': c} for t, c in pieces]
    return note


def _error_bars(s, coll, X, Y, xd, yd, missing):
    """Add to the series `s` the ranges that one set of error bars shows, all
    vertical or all horizontal, one per point; `xd` and `yd` are the points,
    None when the bars were drawn without them (`fmt='none'`, and every error
    bar `bar` draws). A point with no bar, its estimate or its error missing
    or left out by `errorevery`, gets None."""
    # A segment with one end missing is not drawn either.
    segs = [sg if len(sg) > 1 else None for sg in (np.asarray(sg, float) for sg in coll.get_segments())]
    drawn = [sg for sg in segs if sg is not None]
    if not drawn:
        return
    # A vertical bar stands at its point's x, a horizontal one at its y.
    j = 0 if all(abs(sg[0][0] - sg[-1][0]) < 1e-12 for sg in drawn) else 1
    at, along = ((X, Y), (Y, X))[j]
    if xd is None:
        s['xy'[j]] = [None if sg is None else at(sg[0][j]) for sg in segs]
    elif len(segs) != len(xd):
        # `errorevery` drew only some, and does not say whose. A bar is that
        # of the one point which stands where it does and lies within it.
        points, others = (xd, yd) if j == 0 else (yd, xd)
        there = {}
        for i, p in enumerate(points):
            there.setdefault(p, []).append(i)
        segs, unknown = [None] * len(points), 0
        for sg in drawn:
            lo, hi = sorted((sg[0][1 - j], sg[-1][1 - j]))
            slack = 1e-9 * max(abs(lo), abs(hi))
            whose = [i for i in there.get(sg[0][j], ()) if lo - slack <= others[i] <= hi + slack]
            if len(whose) == 1 and segs[whose[0]] is None:
                segs[whose[0]] = sg
            else:
                unknown += 1
        if unknown:
            missing.append(f'{unknown} error bars that may be of several points not digested; see the image')
    ends = [(np.nan, np.nan) if sg is None else sorted((sg[0][1 - j], sg[-1][1 - j])) for sg in segs]
    lo, hi = (('lo', 'hi'), ('xlo', 'xhi'))[j]
    s[lo], s[hi] = [along(a) for a, _ in ends], [along(b) for _, b in ends]


def _errorbar_series(c, X, Y, missing):
    """One call of `errorbar` as a series, listing its points and the range
    each bar shows; none when it drew neither."""
    line, _, bars = c.lines
    bars = [coll for coll in bars if _shows(coll)]
    s = {'kind': 'errorbar', 'label': _label(c)}
    xd = yd = None
    if line is not None and _shows(line):
        xd = np.asarray(line.get_xdata(orig=False), float)
        yd = np.asarray(line.get_ydata(orig=False), float)
        s |= {'color': _color(line.get_color()),
              'x': [X(v) for v in xd], 'y': [Y(v) for v in yd]}
    else:
        # Bars without their points: each bar's position and range are
        # all the figure shows. With both a vertical and a horizontal
        # one the point is known.
        s |= {**_coloring(_cycled(bars[0].get_colors(), len(bars[0].get_paths())) if bars else []),
              'note': 'error bars drawn without their points'}
    for coll in bars:
        _error_bars(s, coll, X, Y, xd, yd, missing)
    return [s] if 'x' in s or 'y' in s else []


def _in_no_colour(line):
    """Is a line drawn in no colour, as those plotnine lays along a ribbon
    that is to have no edge?"""
    drawn = [line.get_color()] * _joined(line)
    drawn += [line.get_markerfacecolor(), line.get_markeredgecolor()] * _marked(line)
    return bool(drawn) and not any(_hex(c, line.get_alpha()) for c in drawn)


def _shows(artist):
    """Is an artist a container holds still drawn? It may have been hidden,
    or taken off the axes, which the container does not learn of."""
    return artist.axes is not None and artist.get_visible()


def _bar_series(c, reading):
    """One call of `bar` or `barh` as a series, listing the bars that show:
    where each stands, its length, and its base when any starts away from
    zero."""
    rects = [r for r in c.patches if _shows(r)]
    if not rects:
        return []
    horizontal = getattr(c, 'orientation', 'vertical') == 'horizontal'
    s = {'kind': 'bars', 'label': _label(c), **_coloring([r.get_facecolor() for r in rects]),
         'orientation': 'horizontal' if horizontal else 'vertical'}
    if horizontal:
        s['category'] = [reading.Y(r.get_y() + r.get_height() / 2) for r in rects]
        s['value'] = [_num(float(r.get_width())) for r in rects]
        _add_base(s, [float(r.get_x()) for r in rects], reading.X, reading.kinds['x'])
    else:
        s['category'] = [reading.X(r.get_x() + r.get_width() / 2) for r in rects]
        s['value'] = [_num(float(r.get_height())) for r in rects]
        _add_base(s, [float(r.get_y()) for r in rects], reading.Y, reading.kinds['y'])
    return [s]


def _loose_bar_series(rects, reading):
    """The rectangles of a panel that no call of `bar` drew, all as one
    series of vertical bars."""
    s = {'kind': 'bars', 'label': None, **_coloring([r.get_facecolor() for r in rects]),
         'orientation': 'vertical',
         'category': [reading.X(r.get_x() + r.get_width() / 2) for r in rects],
         'value': [_num(float(r.get_height())) for r in rects],
         'note': 'rectangles drawn without a bar container, read as vertical bars'}
    _add_base(s, [float(r.get_y()) for r in rects], reading.Y, reading.kinds['y'])
    return [s]


def _add_base(s, base, read, kind):
    """Add to a series of bars where they start, when any starts away from
    zero. Bars along dates, as those of a timeline, always start at one."""
    if kind[0] == 'date':
        s['base'] = [read(b) for b in base]
        unit = 'days' if kind[1] is None else 'periods of the axis'
        s['note'] = '; '.join([*([s['note']] if 'note' in s else []), f'values are lengths in {unit}'])
    elif any(abs(b) > 1e-12 for b in base):
        s['base'] = [_num(b) for b in base]


def _point_series(coll, X, Y):
    """The points of one `scatter` as a series, in the colour of their faces,
    or of their edges when all are hollow. A size that varies by point is
    remarked on and not listed.

    Matplotlib masks a point it leaves out in both coordinates and keeps
    what is under the mask, which was hidden for a reason: both are missing
    here, as they are for a point with no colour to be drawn in. Where one of
    them is itself missing, that is the reason, and the other is listed, as
    it is for a line."""
    given = coll.get_offsets()
    off = np.array(np.ma.getdata(given), float)
    if len(off) == 0:
        return []
    off[np.ma.getmaskarray(given).any(axis=1) & np.isfinite(off).all(axis=1)] = np.nan
    values = _mapped(coll, len(off))
    if values is not None:
        off[_uncoloured(coll, values)] = np.nan
    colors = coll.get_facecolors()
    if not any(c[3] for c in colors):
        colors = coll.get_edgecolors()
    s = {'kind': 'points', 'label': _label(coll),
         **_coloring(_cycled(colors, len(off)), values),
         'x': [X(v) for v in off[:, 0]], 'y': [Y(v) for v in off[:, 1]]}
    sizes = np.asarray(coll.get_sizes(), float)
    if len(sizes) > 1 and np.ptp(sizes) > 0:
        s['note'] = 'marker size varies by point; not digested'
    return [s]


def _stroke_series(coll, X, Y):
    """The strokes of one collection as series: those of two points, as
    `vlines` and `hlines` draw them, as intervals, and longer ones, which
    are curves, as one line."""
    if getattr(coll, '_figtools_stem', False):
        return []   # a dot plot's, which say no more than its dots
    paths = coll.get_paths()
    colors, values = _cycled(coll.get_colors(), len(paths)), _mapped(coll, len(paths))
    unseen = [False] * len(paths) if values is None else _uncoloured(coll, values)
    strokes, curves = [], []
    for i, path in enumerate(paths):
        if unseen[i]:
            continue
        v = np.asarray(path.vertices, float)
        own = colors[i], values and values[i]
        if len(v) == 2 and np.isfinite(v).all():
            strokes.append((v.ravel(), *own))
        elif len(v) > 2 and np.isfinite(v).all(axis=1).any():
            curves.append((v, *own))
    out = []
    if strokes:
        out.append(_interval_series(coll, strokes, X, Y, values is not None))
    if curves:
        out.append(_curve_series(coll, curves, X, Y, values is not None))
    return out


def _interval_series(coll, strokes, X, Y, mapped):
    """Strokes of two points, each as (x0, y0, x1, y1) with its colour and
    its value, as a series of intervals: where each one stands and what it
    spans. One at a slant is listed by its two ends, under `segments`, and so
    is every one where some are vertical and some horizontal, since `at` is a
    place on one axis.

    One of no length, as the interval of a reference category is, runs the
    way the others do, and is vertical where no other says."""
    def way(x0, y0, x1, y1):
        upright, level = abs(x0 - x1) < 1e-12, abs(y0 - y1) < 1e-12
        return None if upright and level else 'vertical' if upright else 'horizontal' if level else 'slanted'

    ways = [way(*ends) for ends, *_ in strokes]
    both = {'vertical', 'horizontal'} <= set(ways)
    spans, slants = [], []
    for stroke, w in zip(strokes, ways, strict=True):
        (slants if both or w == 'slanted' else spans).append(stroke)
    colors, values = ([s[k] for s in spans + slants] for k in (1, 2))
    orientation = 'mixed' if not spans else 'horizontal' if 'horizontal' in ways else 'vertical'
    s = {'kind': 'intervals', 'label': _label(coll), **_coloring(colors, values if mapped else None),
         'orientation': orientation}
    if spans:
        # Vertical ones stand at an x and span a range of y, the others the reverse.
        (at, along), j = ((X, Y), 0) if orientation == 'vertical' else ((Y, X), 1)
        ends = [(e[j], *sorted((e[1 - j], e[3 - j]))) for e, *_ in spans]
        s['at'], s['lo'], s['hi'] = ([at(p) for p, _, _ in ends], [along(a) for _, a, _ in ends],
                                     [along(b) for _, _, b in ends])
    if slants:
        s['segments'] = [[X(x0), Y(y0), X(x1), Y(y1)] for (x0, y0, x1, y1), *_ in slants]
    return s


def _curve_series(coll, curves, X, Y, mapped):
    """The curves of one collection, each as its points with its colour and
    its value, as one line, with a missing value between two of them."""
    xs, ys, of = [], [], []   # `of` says which curve each row is of
    for k, (v, *_) in enumerate(curves):
        if k:
            for column in (xs, ys, of):
                column.append(None)
        xs += [X(x) for x in v[:, 0]]
        ys += [Y(y) for y in v[:, 1]]
        of += [k] * len(v)
    _, colors, values = zip(*curves, strict=True)
    own = _coloring(colors, values if mapped else None)
    for key in own.keys() & {'colors', 'color_values'}:
        own[key] = [None if k is None else own[key][k] for k in of]
    return {'kind': 'line', 'label': _label(coll), **own, 'x': xs, 'y': ys}


def _band(path):
    """The outline of a filled area read as a band: the axis it runs along,
    0 for x and 1 for y, and a row per place there, as (place, lowest,
    highest). None when it is no band: when it has no two edges that pass
    the same places, each in one direction.

    `fill_between` lays an outline as a corner, one edge, the other corner
    and the other edge backwards, where a corner is the end of an edge or
    the point the two meet at; `fill_betweenx` lays it so along y. One laid
    by hand mostly goes along one edge and back along the other."""
    v = np.asarray(path.vertices, float)
    if path.codes is not None and path.codes[-1] == mpl.path.Path.CLOSEPOLY:
        v = v[:-1]
    if len(v) % 2 and np.array_equal(v[0], v[-1]):
        v = v[:-1]   # closed by hand as well
    if len(v) % 2 or len(v) < 4:
        return None
    half = len(v) // 2
    turned = np.roll(v, -1, axis=0)
    with_corners = v[1:half], v[:half:-1], [v[0], v[half]]
    by_hand = [(o[:half], o[:half - 1:-1], []) for o in (v, turned)]
    for j, (one, other, corners) in [(0, with_corners), (1, with_corners),
                                     *((j, edges) for j in (0, 1) for edges in by_hand)]:
        if not np.array_equal(one[:, j], other[:, j]):
            continue
        rows = [(round(float(t), 9), float(lo), float(hi)) for t, lo, hi in zip(
            one[:, j], np.minimum(one, other)[:, 1 - j], np.maximum(one, other)[:, 1 - j], strict=True)]
        for corner, end in zip(corners, (0, -1), strict=False):
            place, edge = round(float(corner[j]), 9), float(corner[1 - j])
            t, lo, hi = rows[end]
            if place != t or not lo <= edge <= hi:   # where the edges meet, beyond the last place given
                rows.insert(0 if end == 0 else len(rows), (place, edge, edge))
        if rows[0][0] > rows[-1][0]:
            rows.reverse()
        if all(a[0] <= b[0] for a, b in pairwise(rows)):
            return j, [row for i, row in enumerate(rows) if not i or row != rows[i - 1]]
    return None


def _band_entry(path, face, artist, X, Y):
    """The `band` whose outline is `path`, filled with the colour `face` and
    named as `artist` is; None when it is no band (`_band`)."""
    found = _band(path)
    if found is None:
        return None
    j, rows = found
    s = {'kind': 'band', 'label': _label(artist), 'color': None if face is None else _color(face)}
    for key, read, k in ((('x', X, 0), ('lo', Y, 1), ('hi', Y, 2)), (('y', Y, 0), ('xlo', X, 1), ('xhi', X, 2)))[j]:
        s[key] = [read(row[k]) for row in rows]
    s['_around'] = None
    return s


def _band_series(coll, X, Y, around, missing):
    """The filled areas of one collection, as `fill_between` draws them, as
    series, a `band` per area: its two edges at each x, or for one that runs
    along y, as `fill_betweenx` and a violin do, at each y. Where an edge
    jumps, as those of steps do, a place has two rows, before and after.
    `around` is the series of the line `band` drew it around, None when that
    is not known; `_name_bands` names it from there."""
    out, left = [], False
    paths = coll.get_paths()
    for path, face in zip(paths, _cycled(coll.get_facecolors(), len(paths)), strict=True):
        if not np.isfinite(path.vertices).any():
            continue
        s = _band_entry(path, face, coll, X, Y)
        if s is None:
            left = True
            continue
        s['_around'] = around
        _name_in_place(s, coll, None)
        out.append(s)
    if left:
        missing.append(f'a filled area that is no band{_quoted(_area_name(coll, None))}; see the image')
    return out


def _contour_series(cs, X, Y, missing):
    """A contour set as series, one per level that draws anything.

    Filled contours (`contourf`) give a `region` per layer, between two
    levels, listing the rings of its outline, holes included; contour lines
    (`contour`) give a `contour` per level, listing its pieces. Rings and
    pieces follow one another with a missing value between them, as a broken
    line's do. A layer open at one end (`extend=`) has None for that level.
    """
    levels = [_num(float(v)) for v in cs.levels]
    if cs.filled:
        spans = list(pairwise(([None] if cs.extend in ('min', 'both') else []) + levels
                              + ([None] if cs.extend in ('max', 'both') else [])))
        colors = np.atleast_2d(np.asarray(cs.get_facecolors()))
    else:
        spans = levels
        colors = np.atleast_2d(np.asarray(cs.get_edgecolors()))
    paths = cs.get_paths()
    if len(paths) != len(spans):
        missing.append(f'{type(cs).__name__} with {len(paths)} paths for '
                       f'{len(spans)} levels not digested; see the image')
        return []
    out = []
    for i, (path, span) in enumerate(zip(paths, spans, strict=True)):
        xs, ys = [], []
        for ring in path.to_polygons(closed_only=cs.filled):
            ring = np.asarray(ring, float)
            ring = ring[np.isfinite(ring).all(axis=1)]
            if not len(ring):
                continue
            if xs:
                xs.append(None)
                ys.append(None)
            xs += [X(v) for v in ring[:, 0]]
            ys += [Y(v) for v in ring[:, 1]]
        if not xs:
            continue
        s = {'kind': 'region' if cs.filled else 'contour', 'label': _label(cs),
             'color': _color(colors[min(i, len(colors) - 1)]) if colors.size else None}
        if cs.filled:
            s['levels'] = list(span)
        else:
            s['level'] = span
        s['x'], s['y'] = xs, ys
        _name_in_place(s, cs, i)
        out.append(s)
    return out


def _area_name(artist, layer):
    """The name `label_area` wrote inside an area: a band's (layer None) or
    that of a contour layer; None when it wrote none."""
    return ' '.join((getattr(artist, '_figtools_names', None) or {}).get(layer, '').split()) or None


def _name_in_place(s, artist, layer):
    """Give a series the name `label_area` wrote inside its area, if any."""
    name = _area_name(artist, layer)
    if name:
        s['label'] = name
        s['named_by'] = 'label'


def _levels_text(s):
    """The level of a contour, or the levels a region lies between."""
    if s['kind'] == 'contour':
        return f'level {_plain(s["level"])}'
    lo, hi = s['levels']
    if lo is None:
        return f'below {_plain(hi)}'
    if hi is None:
        return f'above {_plain(lo)}'
    return f'levels {_plain(lo)} to {_plain(hi)}'


class _Reading:
    """One axes while it is read, `reading` in the functions below: the
    `_read_...` functions, one per list of artists the axes keeps, add what
    they find to its lists, and the `_name_...` functions then complete the
    entries.

    `X` and `Y` turn a coordinate into the value recorded, and `names` holds
    the `_Names` of an axis, 'x' or 'y', that has names on its ticks. The
    lists hold the digest's entries in the order they are found, and
    `missing` the remarks on what could not be read. A key that starts with
    an underscore is a mark an entry carries for the naming; `found` takes it
    off.
    """

    def __init__(self, ax, kinds):
        self.ax, self.kinds = ax, kinds   # how each axis is read, as `_axis_kind` says
        self.X, self.Y = (_reader(a, *kinds[a]) for a in 'xy')
        self.names = {a: names for a, (kind, names) in kinds.items() if kind == 'category'}
        self.series, self.rules, self.shades = [], [], []
        self.points, self.notes, self.images, self.missing = [], [], [], []
        self.claimed = set()   # the artists read with their container, by id
        self.of_line = {}   # each line's series, by the line's id, for the bands drawn around it
        self.written = set()   # the labels that named a rule or a span, by id
        self.in_legend = set()   # the names rules and spans were drawn with, as a legend shows them

    def pin(self, text, xy, color):
        """Add a text pinned to the data to the points. It keeps its anchor as
        the caller gave it, as a date or a category's name."""
        x, y = (_plotted_at(v, convert) for v, convert in zip(
            xy, (self.ax.convert_xunits, self.ax.convert_yunits), strict=True))
        self.points.append({'text': text, 'x': self.X(x), 'y': self.Y(y), 'color': color})

    def named(self, artist):
        """The name of a rule or a span, as what to add to its entry: the
        label `refline` or `shade` wrote for it, which they leave on the
        artist, so it is known to be its name wherever another stands; else
        the name `label_area` wrote in it; else the `label=` it was drawn
        with."""
        text = ' '.join((_label(artist) or '').split())
        self.in_legend.add(text)
        text = _area_name(artist, None) or text
        label = getattr(artist, '_figtools_named', None)
        if label is not None and label in self.ax.texts:
            self.written.add(id(label))
            if label.get_visible():
                text = ' '.join(label.get_text().split()) or text
        return {'label': text} if text else {}

    def settle(self):
        """Write each position on an axis with names on its ticks: those of
        an entry by name, when every one of them has a name there, and
        otherwise all by position, since of 0, 0.4 and 100 nobody can tell
        that the last is a tick's text. Where the names are numbers other
        than the positions, one series by position puts every entry by
        position, for the same reason. Return the ticks to list, by axis, for
        the reader to go from one to the other: where something is by
        position, as the length of a bar always is, where the names are such
        numbers, and under an image, whose rows and columns they name. Left
        out is a tick past the panel's edge and past everything plotted,
        where pandas puts some, under whatever name its count comes to."""
        entries = [*self.series, *self.rules, *self.shades, *self.points]
        held = [list(_unsettled(entry)) for entry in entries]
        unnamed = [{s.axis for s in spots if s.name is None} for spots in held]
        in_series = set().union(*unnamed[:len(self.series)])
        for entry, by_position in zip(entries, unnamed, strict=True):
            by_position |= {a for a in in_series if self.names[a].renumbered}
            entry |= {key: _settled(v, by_position) for key, v in entry.items()}
        grid = self.images or any(isinstance(c, (mpl.collections.QuadMesh, mpl.collections.PolyQuadMesh))
                                  and c.get_visible() for c in self.ax.collections)
        listed = set().union(*unnamed) | {s.axis for spots in held for s in spots if self.names[s.axis].renumbered}
        listed |= {'x' if s['orientation'] == 'horizontal' else 'y' for s in self.series if s['kind'] == 'bars'}
        ticks = {}
        for a, names in self.names.items():
            if names.plain or not (grid or a in listed):
                continue
            reach = [*getattr(self.ax, f'{a}axis').get_view_interval(), *(s.at for spots in held for s in spots
                                                                          if s.axis == a)]
            shown = [[_num(at), label] for at, label in names.ticks
                     if grid or min(reach) - names.slack <= at <= max(reach) + names.slack]
            if shown:
                ticks[f'{a}ticks'] = shown
        return ticks

    def found(self):
        """The ticks to list and the lists that hold anything, by their names
        in the digest, their entries without the marks."""
        for entry in (*self.series, *self.rules, *self.shades, *self.notes):
            for mark in [key for key in entry if key.startswith('_')]:
                del entry[mark]
        ticks = self.settle() if self.names else {}
        lists = {'series': self.series, 'rules': self.rules, 'shades': self.shades,
                 'points': self.points, 'notes': self.notes, 'images': self.images,
                 'incomplete': self.missing}
        return ticks | {name: entries for name, entries in lists.items() if entries}


def _by_data(transform, ax):
    """Along which axes, (x, y), what is drawn with `transform` is placed by
    the data: along both for a series, along one for a rule or a span, which
    cross the panel along the other, and along none for what stands at a
    fraction of the panel, as a line drawn by hand for a key does.

    Shifted from there by some points, or by some units of the data, as
    series are set apart, it counts as where it was, which is what its values
    say, and so it does when it was given in other units that a projection
    turns into the axes' own, such as the longitudes and latitudes of a map.
    Turned or stretched it does not: the axes then show other values.

    The transforms are told by what they are made of. Matplotlib's own test,
    `contains_branch_seperately`, compares them by their numbers too, and on
    axes that run from 0 to 1 a fraction of the panel has those of the data.
    """
    for place, axes in ((ax.transData, (True, True)), (ax.get_xaxis_transform(), (True, False)),
                        (ax.get_yaxis_transform(), (False, True))):
        if transform is place:
            return axes
    if isinstance(transform, mpl.transforms.BlendedGenericTransform):
        return _by_data(transform._x, ax)[0], _by_data(transform._y, ax)[1]
    if isinstance(transform, mpl.transforms.CompositeGenericTransform):
        first, then = transform._a, transform._b
        if _is_shift(then):
            return _by_data(first, ax)
        if _is_shift(first) or not first.is_affine:
            return _by_data(then, ax)
    return False, False


def _is_shift(transform):
    """Does a transform move everything alike, and no more?"""
    return transform.is_affine and np.array_equal(transform.get_matrix()[:2, :2], np.eye(2))


def _read_containers(reading):
    """The bars and the error bars, as series. The axes lists their artists
    again one by one, among its lines, collections and patches: they are
    claimed here, for the readers of those to pass over. Bars placed by a
    fraction of the panel are left to the reader of the patches."""
    for c in reading.ax.containers:
        if isinstance(c, mpl.container.BarContainer):
            if c.patches and not all(_by_data(mpl.artist.Artist.get_transform(c.patches[0]), reading.ax)):
                continue
            reading.claimed.update(id(r) for r in c.patches)
            reading.series += _bar_series(c, reading)
        elif isinstance(c, mpl.container.ErrorbarContainer):
            line, caps, bars = c.lines
            reading.claimed.update(id(a) for a in (line, *caps, *bars) if a is not None)
            reading.series += _errorbar_series(c, reading.X, reading.Y, reading.missing)


def _read_lines(reading):
    """The lines: as series those in data coordinates, `points` when they
    show their markers alone; as rules those that `axhline` and `axvline`
    draw, at one value of an axis and along a fraction of the other."""
    ax, X, Y = reading.ax, reading.X, reading.Y
    for ln in ax.get_lines():
        if id(ln) in reading.claimed or not ln.get_visible() or _in_no_colour(ln):
            continue
        xd = np.asarray(ln.get_xdata(orig=False), float)
        yd = np.asarray(ln.get_ydata(orig=False), float)
        by_x, by_y = _by_data(ln.get_transform(), ax)
        if by_x and by_y:
            if len(xd) == 0:
                continue
            drawn = ln.get_linestyle() not in ('None', ' ', '') and ln.get_linewidth() > 0
            s = {'kind': 'line' if drawn else 'points', 'label': _label(ln),
                 'color': _color(ln.get_color()),
                 'x': [X(v) for v in xd], 'y': [Y(v) for v in yd]}
            if getattr(ln, '_figtools_refcurve', False):
                s['role'] = 'guide'
            reading.series.append(s)
            reading.of_line[id(ln)] = s
        elif by_y and len(xd) >= 2 and np.allclose(yd, yd[0]) and xd.min() >= 0 and xd.max() <= 1:
            reading.rules.append({'axis': 'y', 'value': Y(yd[0]), '_raw': float(yd[0]),
                                **reading.named(ln)})
        elif by_x and len(yd) >= 2 and np.allclose(xd, xd[0]) and yd.min() >= 0 and yd.max() <= 1:
            reading.rules.append({'axis': 'x', 'value': X(xd[0]), '_raw': float(xd[0]),
                                **reading.named(ln)})
        else:
            reading.missing.append('a line drawn outside data coordinates')


def _read_collections(reading):
    """The collections, as series, each kind by its own function; a kind that
    has none is remarked on."""
    X, Y = reading.X, reading.Y
    for coll in reading.ax.collections:
        if id(coll) in reading.claimed or not coll.get_visible():
            continue
        if isinstance(coll, mpl.collections.QuadMesh) and _read_mesh(reading, coll):
            continue
        what = next((name for kind, name in _PLACED.items() if isinstance(coll, kind)), None)
        # The arrows of a field, the cells of a grid and the one cell `hexbin`
        # repeats are polygons too, but no areas of their own.
        if what is None or isinstance(coll, (mpl.quiver.Quiver, mpl.quiver.Barbs)) or (
                isinstance(coll, mpl.collections.PolyCollection)
                and (coll.get_array() is not None or len(coll.get_offsets()) > 1)):
            reading.missing.append(f'{type(coll).__name__} not digested; see the image')
            continue
        # A scatter's markers stand at its offsets; its paths are their shape.
        by = _by_data(coll.get_offset_transform() if isinstance(coll, mpl.collections.PathCollection)
                      else coll.get_transform(), reading.ax)
        if not all(by):
            _read_across(reading, coll, by, what)
        elif isinstance(coll, mpl.collections.PathCollection):
            reading.series += _point_series(coll, X, Y)
        elif isinstance(coll, mpl.collections.LineCollection):
            reading.series += _stroke_series(coll, X, Y)
        elif isinstance(coll, mpl.contour.ContourSet):
            reading.series += _contour_series(coll, X, Y, reading.missing)
        else:
            around = reading.of_line.get(id(getattr(coll, '_figtools_around', None)))
            reading.series += _band_series(coll, X, Y, around, reading.missing)


# The collections that are read, and what to call those of each kind that the
# data do not place.
_PLACED = {mpl.collections.PathCollection: 'markers', mpl.collections.LineCollection: 'strokes',
           mpl.collections.PolyCollection: 'a filled area', mpl.contour.ContourSet: 'contours'}


def _read_across(reading, coll, by, what):
    """A collection the data do not place along both axes. The strokes and
    filled areas that cross the whole panel at a place in the data, as
    `vlines` and `fill_between` draw them with the axes' own
    `get_xaxis_transform()`, are the rules and spans that `axvline` and
    `axvspan` would draw. Anything else stands at a height of the panel,
    which is no value, and is remarked on."""
    if isinstance(coll, mpl.collections.PathCollection) and not len(coll.get_offsets()):
        return
    j = by.index(True) if any(by) else 0
    axis, read = 'xy'[j], (reading.X, reading.Y)[j]
    left = not any(by) and len(coll.get_paths()) > 0
    for path in coll.get_paths() if any(by) else ():
        v = np.asarray(path.vertices, float)
        v = v[np.isfinite(v).all(axis=1)]
        if not len(v):
            continue
        at, across = v[:, j], v[:, 1 - j]
        ends = [at[across <= 1e-9], at[across >= 1 - 1e-9]]   # on one side of the panel, and on the other
        lo, hi = ({float(f(e)) for e in ends if len(e)} for f in (np.min, np.max))
        whole = all(map(len, ends)) and sum(map(len, ends)) == len(v) and len(lo) == len(hi) == 1
        if whole and isinstance(coll, mpl.collections.LineCollection) and lo == hi:
            value, = lo
            reading.rules.append({'axis': axis, 'value': read(value), '_raw': value, **reading.named(coll)})
        elif whole and isinstance(coll, mpl.collections.PolyCollection):
            (lo,), (hi,) = lo, hi
            reading.shades.append({'axis': axis, 'from': read(lo), 'to': read(hi), '_lo': lo, '_hi': hi,
                                   **reading.named(coll)})
        else:
            left = True
    if left:
        reading.missing.append(f'{what}{_quoted(_area_name(coll, None))} drawn outside data coordinates')


def _read_images(reading):
    """The image grids: their shape, extent and range, and the values of a
    small one."""
    for im in reading.ax.images:
        if not im.get_visible():
            continue
        extent = [float(e) for e in im.get_extent()]
        # Rows run from the top or from the bottom, which the order of the
        # extent says when it is matplotlib's own, and not when it was given.
        down = im.origin == 'upper' and not isinstance(im, (mpl.image.NonUniformImage, mpl.image.PcolorImage))
        rows, cols = im.get_array().shape[:2]
        given = extent != [-.5, cols - .5, *((rows - .5, -.5) if down else (-.5, rows - .5))]
        _add_grid(reading, im, extent, (extent[3] if down else extent[2]) if given else None)


def _read_mesh(reading, mesh):
    """A grid of cells that `pcolormesh` or seaborn's `heatmap` drew, read as
    an image; return whether it is one: its cells all of one size and each of
    one colour, in the units of the data. An image has no other way to say
    where its cells stand."""
    corners = np.asarray(mesh.get_coordinates(), float)
    xs, ys = corners[0, :, 0], corners[:, 0, 1]
    even = all(np.allclose(np.diff(v), (v[-1] - v[0]) / (len(v) - 1), atol=0) for v in (xs, ys))
    square = np.allclose(corners[..., 0], xs) and np.allclose(corners[..., 1], ys[:, None])
    in_bar = hasattr(reading.ax.get_axes_locator(), '_cbar')   # the scale of a colour bar given a panel of its own
    if not (even and square and not in_bar and all(_by_data(mesh.get_transform(), reading.ax))
            and np.shape(mesh.get_array()) == (len(ys) - 1, len(xs) - 1)):
        return False
    _add_grid(reading, mesh, [float(v) for v in (xs[0], xs[-1], ys[0], ys[-1])], float(ys[0]))
    return True


def _add_grid(reading, artist, extent, first_row):
    """Add to the images the grid of values `artist` colours, with the end
    its first row stands at unless `first_row` is None."""
    a = np.ma.filled(np.ma.asarray(artist.get_array(), dtype=float), np.nan)
    entry = {'shape': list(a.shape), 'extent': [_num(e) for e in extent]}
    if first_row is not None:
        entry['first_row'] = _num(first_row)
    if np.isfinite(a).any():
        entry['min'] = _num(float(np.nanmin(a)))
        entry['max'] = _num(float(np.nanmax(a)))
    if a.ndim == 2 and a.size <= 400:
        entry['values'] = [[None if not np.isfinite(v) else _num(float(v)) for v in row]
                           for row in a]
    else:
        reading.missing.append(f'image grid of shape {list(a.shape)} not digested; see the image')
    reading.images.append(entry)


def _read_patches(reading):
    """The patches: as shaded spans the rectangles `axvspan` and `axhspan`
    draw, across the whole of an axis; as bands the filled polygons that
    bound one, as seaborn.objects draws its; as one series of bars, after all
    others, the rectangles in data coordinates; any other is remarked on, and
    so is a table."""
    ax, X, Y = reading.ax, reading.X, reading.Y
    loose = []
    for pa in ax.patches:
        if id(pa) in reading.claimed or not pa.get_visible():
            continue
        tr = mpl.artist.Artist.get_transform(pa)
        if isinstance(pa, mpl.patches.Rectangle):
            if tr is ax.get_xaxis_transform(which='grid'):
                x0, x1 = sorted((float(pa.get_x()), float(pa.get_x() + pa.get_width())))
                reading.shades.append({'axis': 'x', 'from': X(x0), 'to': X(x1), '_lo': x0, '_hi': x1,
                                     **reading.named(pa)})
                continue
            if tr is ax.get_yaxis_transform(which='grid'):
                y0, y1 = sorted((float(pa.get_y()), float(pa.get_y() + pa.get_height())))
                reading.shades.append({'axis': 'y', 'from': Y(y0), 'to': Y(y1), '_lo': y0, '_hi': y1,
                                     **reading.named(pa)})
                continue
            if tr is ax.transData:
                loose += [] if _is_empty(pa) else [pa]
                continue
        # An outline left empty, as `hist` draws one in steps, and an arrow are no areas.
        if (type(pa) is mpl.patches.Polygon and tr is ax.transData and pa.get_fill() and _hex(pa.get_facecolor())
                and (band := _band_entry(pa.get_path(), pa.get_facecolor(), pa, X, Y)) is not None):
            reading.series.append(band)
            continue
        reading.missing.append(f'{type(pa).__name__} not digested; see the image')
    if loose:
        reading.series += _loose_bar_series(loose, reading)
    reading.missing += ['Table not digested; see the image' for table in ax.tables if table.get_visible()]


def _plotted_at(v, convert):
    """The number an anchor is plotted at, which the axis readers take. A
    text keeps its anchor as the caller gave it, a date or a category's name
    included."""
    return float(np.ravel(convert(v))[0])


class _Beside(NamedTuple):
    """A text at a value of one axis and a fraction of the other, its `level`.
    One placed by its transform has its entry among the notes, `note`, which
    it loses on naming something."""

    value: float
    text: str
    level: float
    note: dict | None = None


def _read_texts(reading):
    """The texts: as points those pinned to data coordinates, as notes the
    others. Left out are the names that other entries carry.

    A text placed by a value of one axis and a fraction of the other may have
    been written beside a rule or in a span: these are returned for
    `_name_rules`, by the axis the value is on.
    """
    ax = reading.ax

    def note(text, transform, at, color):
        """A text drawn with a transform, a note until it names something."""
        reading.notes.append({'text': text, 'color': color})
        by = _by_data(transform, ax)
        if sum(by) == 1:
            j = by.index(True)
            value = _plotted_at(at[j], (ax.convert_xunits, ax.convert_yunits)[j])
            beside['xy'[j]].append(_Beside(value, text, at[1 - j], reading.notes[-1]))

    beside = {'x': [], 'y': []}
    for t in ax.texts:
        if not t.get_visible() or id(t) in reading.written:
            continue
        txt = ' '.join(str(t.get_text()).split())
        # Direct line labels (label_lines, label_lines_inside) repeat the
        # series names, and an area's name (label_area) is the name of its
        # series.
        if (not txt or getattr(t, '_figtools_text', None) is not None
                or getattr(t, '_figtools_area', False)):
            continue
        color = _color(t.get_color())
        if getattr(t, '_figtools_key', False):
            # An entry of `key`: the only annotation whose colour names a
            # series. `_names` marks such notes for `_name_by_key`.
            reading.notes.append({'text': txt, 'color': color, '_names': True})
        elif isinstance(t, mpl.text.Annotation):
            xc = t.xycoords
            x, y = t.xy
            if xc == 'data':
                reading.pin(txt, t.xy, color)
            elif isinstance(xc, tuple) and tuple(xc) == ('axes fraction', 'data'):
                beside['y'].append(_Beside(_plotted_at(y, ax.convert_yunits), txt, x))
            elif isinstance(xc, tuple) and tuple(xc) == ('data', 'axes fraction'):
                beside['x'].append(_Beside(_plotted_at(x, ax.convert_xunits), txt, y))
            elif isinstance(xc, mpl.transforms.Transform):
                note(txt, xc, t.xy, color)
            else:
                reading.notes.append({'text': txt, 'color': color})
        elif t.get_transform() is ax.transData:
            reading.pin(txt, t.get_position(), color)
        else:
            note(txt, t.get_transform(), t.get_position(), color)
    return beside


def _read_boxes(reading):
    """The text drawn inside other artists: a key packed from offset boxes,
    `AnchoredText`, an annotation box. A box pinned to a data point names
    that point, as an annotation does; the lines of any other are notes.
    Those of a box that packs its text are a key's entries; a lone text, such
    as a panel letter in `AnchoredText`, names nothing."""
    for a in reading.ax.artists:
        if not a.get_visible():
            continue
        lines = [n for n in map(_line_note, _text_lines(a)) if n['text']]
        if not lines:
            continue
        if isinstance(a, mpl.offsetbox.AnnotationBbox) and a.xycoords == 'data':
            colors = {n.get('color') for n in lines}
            reading.pin(' '.join(n['text'] for n in lines), a.xy, colors.pop() if len(colors) == 1 else None)
        else:
            if _packs(a):
                for n in lines:
                    n['_names'] = True
            reading.notes += lines


def _carried(entries):
    """The labels that entries of the digest carry, as a legend shows them."""
    return {' '.join(e['label'].split()) for e in entries if e.get('label')}


def _legend_notes(leg, carried):
    """A legend as notes: its title, and each entry in its handle's colour,
    but for those whose text is in `carried`, the names already given."""
    title = leg.get_title()
    notes = [{'text': ' '.join(title.get_text().split())}] if title.get_visible() and title.get_text().strip() else []
    for t, h in _samples(leg):
        txt = ' '.join(t.get_text().split())
        if txt and t.get_visible() and txt not in carried:
            notes.append({'text': txt, 'color': _handle_color(h), '_names': True})
    return notes


def _read_legend(reading):
    """The legend, as notes: its title, and the entries that name no series.

    A legend's entries are the labels of the series, rules and spans they
    stand for, which these already carry; an entry naming none is a note in
    its handle's colour, and names the unlabelled series drawn in it, since
    the handle is drawn from that series.
    """
    leg = reading.ax.get_legend()
    if leg is not None and leg.get_visible():
        reading.notes += _legend_notes(leg, _carried(reading.series) | reading.in_legend)


def _name_rules(reading, beside):
    """Give the rules and the spans the labels written beside them by hand,
    as `_read_texts` returns them: each names the unnamed rule it stands on,
    or the unnamed span it stands in, and is otherwise a note.

    It may be there for another reason, as one of the sample sizes along an
    event study, of the estimates beside the rows of a plot, or of the values
    that lines end at. So one that holds a figure, or is no word ('***',
    'n.s.'), names nothing when two others at its level stand on nothing, or one that
    holds a figure too. Left as a note it is still in the digest, where a
    wrong name would take it out of its row. A word ('cutoff', between
    'control' and 'treated') is the name of what it stands on, but not one
    of a longer row, as of months or countries.
    In a span there is room for a row, so one placed by its transform names
    a span only when it is the only text there and no other at its level
    stands outside every span."""
    def near(a, b):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))

    for axis in ('y', 'x'):
        # Each text with the rules it stands on and the spans it stands in.
        texts = [(t, [r for r in reading.rules if r['axis'] == axis and near(r['_raw'], t.value)],
                  [s for s in reading.shades if s['axis'] == axis
                   and s['_lo'] - 1e-9 <= t.value <= s['_hi'] + 1e-9]) for t in beside[axis]]
        loose = {}   # the texts at each level that stand on nothing
        for t, on, within in texts:
            if not on and not within:
                loose.setdefault(t.level, []).append(t.text)
        for t, on, within in texts:
            row = loose.get(t.level, ())
            figures = [bool(re.search(r'\d', text)) for text in row]
            word = (re.search(r'[^\W\d_]', t.text) and not re.search(r'\d', t.text)
                    and t.text.replace('.', '').strip('() ').lower() != 'ns')
            if len(row) > 2 or (not word and (len(row) > 1 or any(figures))):
                on = within = ()
            if t.note is not None:
                within = [s for s in within if not row and 1 == sum(
                    not others and any(w is s for w in spans) for _, others, spans in texts)]
            target = next((entry for entry in (*on, *within) if 'label' not in entry), None)
            if target is not None:
                target['label'] = t.text
                reading.notes = [n for n in reading.notes if n is not t.note]
            elif t.note is None:
                reading.notes.append({'text': t.text})


def _name_by_look(reading):
    """Give the unlabelled lines the names the legend gives their looks, by
    whatever its entries differ in: colour, dashes, marker, width, or two of
    these (`_known_names`). Here a name that a series carries already names
    no other, as an unlabelled line may share its colour by chance; one that
    `label_lines` wrote, the author has seen beside its line. What the legend
    leaves open is left to the colours alone (`_name_by_key`)."""
    loose = [ln for ln in reading.ax.get_lines()
             if (s := reading.of_line.get(id(ln))) and s['label'] is None and 'role' not in s]
    names, _, _ = _known_names(reading.ax, loose)
    carried = _carried(reading.series) | reading.in_legend
    for ln in loose:
        name = names.get(id(ln))
        if name and (name not in carried or hasattr(ln, '_figtools_name')):
            reading.of_line[id(ln)] |= {'label': name, 'named_by': 'key'}


def _name_by_key(reading):
    """Give the unlabelled series the names a key's entries carry in their
    colour, or, in a panel without a key, those of a legend that the figure
    holds for all its panels. Entries that share a colour, told apart by
    their words ('WCDE, solid'; 'census rounds, dashed'), leave open which
    series each is: these stay unnamed, beside the entries listed as notes."""
    entries = {}
    for n in reading.notes:
        if n.get('_names') and n.get('color'):
            entries.setdefault(n['color'], set()).add(n['text'])
    if not entries:
        carried = _carried(reading.series) | reading.in_legend
        for part in _shared_entries(reading.ax.figure.figure):
            for e in part:
                if e.text not in carried:
                    entries.setdefault(e.look.color, set()).add(e.text)
    for s in reading.series:
        names = entries.get(s.get('color'), ())
        if s['label'] is None and len(names) == 1:
            s['label'], = names
            s['named_by'] = 'key'


def _name_bands(reading):
    """Name each unlabelled band after its line, whose uncertainty it is: the
    line `band` drew it around, or, drawn otherwise, the one named line in
    its colour."""
    for s in reading.series:
        if s['kind'] == 'band' and s['label'] is None:
            around = s['_around']
            same = {t['label'] for t in reading.series if t['kind'] in ('line', 'points')
                    and t.get('label') and t.get('color') == s.get('color') is not None}
            name = around['label'] if around else same.pop() if len(same) == 1 else None
            if name:
                s['label'] = f'band: {name}'


def _panel(ax):
    """One axes as a dict: its axes, series, rules, shades, points and notes.

    Each list of the digest keeps the order in which its entries are found
    here, which is thus part of its format.
    """
    kinds = {'x': _axis_kind(ax.xaxis), 'y': _axis_kind(ax.yaxis)}
    title, *more = [t for t in (ax.get_title(loc) for loc in ('left', 'center', 'right')) if t] or [None]
    p = {'title': title,
         'xlabel': ax.get_xlabel() or None, 'ylabel': ax.get_ylabel() or None,
         'xkind': kinds['x'][0], 'ykind': kinds['y'][0]}
    if more:
        p['more_titles'] = more
    for name, scale in (('xscale', ax.get_xscale()), ('yscale', ax.get_yscale())):
        if scale != 'linear':
            p[name] = scale
    if hasattr(ax, 'zaxis'):
        # Once drawn, its artists hold places on the page and no data.
        p |= {'zlabel': ax.get_zlabel() or None, 'zkind': _axis_kind(ax.zaxis)[0]}
        if ax.get_zscale() != 'linear':
            p['zscale'] = ax.get_zscale()
        return p | {'incomplete': ['a 3D panel; see the image']}
    # The axes inside this one are its insets, of the class `Axes`, and its secondary axes.
    second = [[a, label] for child in ax.child_axes
              if not isinstance(child, mpl.axes.Axes) and child.get_visible()
              for a, label in (('x', child.get_xlabel()), ('y', child.get_ylabel())) if label]
    if second:
        p['second_axes'] = second
    reading = _Reading(ax, kinds)

    _read_containers(reading)   # first, to claim the artists the axes lists again
    _read_lines(reading)
    _read_collections(reading)   # after the lines some of its bands are drawn around
    _read_images(reading)
    _read_patches(reading)
    beside = _read_texts(reading)   # after the rules and the spans, whose names it leaves out
    _read_boxes(reading)
    _read_legend(reading)   # after every series, whose labels it leaves out

    _name_rules(reading, beside)
    _name_by_look(reading)
    _name_by_key(reading)
    _name_bands(reading)   # last, as a line may owe its own name to the key
    return p | reading.found()


def _figure_notes(fig, panels):
    """The texts and legends a figure holds outside its panels, as notes, and
    those of its subfigures, their titles included. Left out are what its own
    title and shared axis labels say, which have a place of their own, and
    the legend entries that are names in its panels."""
    own = {id(getattr(fig, name, None)) for name in ('_suptitle', '_supxlabel', '_supylabel')}
    carried = _carried(e for p in panels for kind in ('series', 'rules', 'shades') for e in p.get(kind, ()))
    notes, figures = [], [fig]
    for f in figures:
        figures += [sub for sub in f.subfigs if sub.get_visible()]
        notes += [{'text': ' '.join(t.get_text().split()), 'color': _color(t.get_color())}
                  for t in f.texts if id(t) not in own and t.get_visible() and t.get_text().strip()]
        for a in (a for a in f.artists if a.get_visible()):
            # A legend packed from boxes, as plotnine's, says each name beside a sample in its colour.
            shown = ({e.text: e.look.color for part in _packed_entries(a) for e in part}
                     if isinstance(a, mpl.offsetbox.OffsetBox) else {})
            notes += [n | ({'color': shown[n['text']]} if n['text'] in shown else {})
                      for n in map(_line_note, _text_lines(a))
                      if n['text'] and not (n['text'] in shown and n['text'] in carried)]
        notes += [{key: v for key, v in n.items() if key != '_names'}
                  for leg in f.legends if leg.get_visible() for n in _legend_notes(leg, carried)]
    return notes


def _name_color_bars(bars, panels):
    """Write what each colour bar says it shows on the panels it was drawn
    for, or, when it was given an axes of its own, on that of the image or
    scatter it explains. `bars` holds each with the axes it is an inset of,
    or None, and `panels` the panels by the id of their axes."""
    for bar, parent in bars:
        ax = bar.ax
        said = [*(ax.get_title(loc) for loc in ('left', 'center', 'right')), ax.get_ylabel(), ax.get_xlabel()]
        text = '; '.join(' '.join(t.split()) for t in said if t.strip())
        owners = getattr(ax, '_colorbar_info', {}).get('parents') or [getattr(bar.mappable, 'axes', None) or parent]
        for p in (panels.get(id(owner)) for owner in owners):
            if text and p is not None:
                p.setdefault('color_bars', []).append(text)


def describe(fig):
    """The figure's plotted content as a dict of plain Python values, with
    every point (see the module doc)."""
    panels, seen, of_axes, bars = [], {}, {}, []
    d = {'size_in': [round(float(v), 3) for v in fig.get_size_inches()],
         'panels': panels}
    for key, name in (('title', '_suptitle'), ('xlabel', '_supxlabel'), ('ylabel', '_supylabel')):
        text = getattr(fig, name, None)
        if text is not None and text.get_text().strip():
            d[key] = ' '.join(text.get_text().split())
    axes = [(ax, None) for ax in fig.axes]
    for ax, parent in axes:   # which grows by the insets of each, after all the others
        if not ax.get_visible():
            continue
        bar = getattr(ax.get_axes_locator(), '_cbar', None)
        if ax.get_label() == '<colorbar>' or (bar is not None and parent is not None):
            bars += [(bar, parent)] if bar is not None else []
            continue
        p = of_axes[id(ax)] = _panel(ax)
        p['index'] = len(panels)
        panels.append(p)
        axes += [(child, ax) for child in ax.child_axes if isinstance(child, mpl.axes.Axes)]
        if parent is not None:
            p['inset_of'] = of_axes[id(parent)]['index']
            continue
        # Two axes in one place are two scales of one panel. An axes knows its
        # place in its subfigure, which is that of others in theirs. One with
        # a locator, such as those `axes_grid1` puts beside or inside a panel,
        # is where that panel is until it is drawn: only `twinx` or `twiny`
        # made it a second axis.
        place = ax.get_position().transformed(ax.figure.transSubfigure - fig.transFigure)
        key = tuple(round(float(v), 4) for v in place.bounds)
        under = seen.setdefault(key, ax)
        if under is not ax and (ax.get_axes_locator() is None or ax._twinned_axes.joined(under, ax)):
            p['twin_of'] = of_axes[id(under)]['index']
    _name_color_bars(bars, of_axes)
    notes = _figure_notes(fig, panels)
    if notes:
        d['notes'] = notes
    return d


def _holdings(fig):
    """What the companion of `fig` would hold, and what it could come to hold
    without another word from the code: everything in the figure, shown or
    not, with the data and the words it was given. Something to compare, by
    which to tell whether the figure was given anything since; drawing it, at
    any size, changes nothing of it. None for a figure that cannot be read,
    of which nothing can be told."""
    seal = hashlib.sha256()

    def add(v):
        v = np.ma.asarray(v)
        v = v.astype(float) if v.dtype == object else v
        for part in (np.ma.getdata(v), np.ma.getmaskarray(v)):
            seal.update(part.tobytes())

    # Whatever goes wrong in reading a half-made or a foreign figure, the code
    # that turned the digest off is to run on, and the values to stay out.
    with contextlib.suppress(Exception), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        seal.update(repr(describe(fig) | {'size_in': None}).encode())
        artists = [fig]
        for a in artists:   # which grows by what each holds
            if isinstance(a, mpl.axis.Axis):   # its ticks are made as it is drawn
                artists.append(a.label)
                names = _axis_kind(a)[1]
                seal.update(repr(names.ticks if isinstance(names, _Names) else None).encode())
                continue
            seal.update(repr(a.get_label()).encode())
            if hasattr(a, 'zaxis'):   # once drawn, what a 3D panel holds is places on the page
                continue
            artists += a.get_children()
            if isinstance(a, mpl.text.Text):   # broken into lines as it is placed
                seal.update(' '.join(a.get_text().split()).encode())
            elif isinstance(a, mpl.lines.Line2D):
                add(a.get_xydata())
            elif isinstance(a, mpl.patches.Rectangle) and not isinstance(a, mpl.table.Cell):   # sized as it is drawn
                add([*a.get_xy(), a.get_width(), a.get_height()])
            elif isinstance(a, (mpl.collections.Collection, mpl.image.AxesImage)):
                if a.get_array() is not None:
                    add(a.get_array())
                if isinstance(a, mpl.collections.Collection):
                    add(a.get_offsets())
                if isinstance(a, tuple(_PLACED)) and not isinstance(a, (mpl.quiver.Quiver, mpl.quiver.Barbs)):
                    for path in a.get_paths():
                        add(path.vertices)
        return [weakref.ref(a) for a in artists], seal.digest()
    return None


# --- the companion of a saved figure ------------------------------------------

def _plain(v):
    """One value as the companion writes it: a number to six significant
    digits, a missing value as NA, text on one line."""
    if v is None:
        return 'NA'
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return 'NA' if math.isnan(v) else f'{v:.6g}'
    return ' '.join(str(v).split())


# The value columns of each kind of series, in the companion's order, with
# the heading each takes.
_LINE_COLUMNS = (('x', 'x'), ('y', 'y'), ('lo', 'lo'), ('hi', 'hi'),
                 ('xlo', 'x lo'), ('xhi', 'x hi'))
_COLUMNS = {**dict.fromkeys(('line', 'points', 'errorbar', 'band'), _LINE_COLUMNS),
            'bars': (('category', 'category'), ('value', 'value'), ('base', 'base')),
            'intervals': (('at', 'at'), ('lo', 'from'), ('hi', 'to')),
            'contour': (('x', 'x'), ('y', 'y')), 'region': (('x', 'x'), ('y', 'y'))}
# The last columns of a series whose items differ in colour. They have a row
# per item, those of `segments` after the others.
_COLOR_COLUMNS = (('colors', 'colour'), ('color_values', 'colour value'))


def _series_name(s, series):
    if s.get('label'):
        return s['label']
    k = [t for t in series if not t.get('label')].index(s) + 1
    return f'unlabelled {s["kind"]} {k}'


def _series_text(s, j, series):
    bits = [s['kind']]
    if s.get('orientation'):
        bits.append(s['orientation'])
    if s['kind'] in ('contour', 'region'):
        bits.append(_levels_text(s))
    if s.get('role') == 'guide':
        bits.append('reference curve')
    if s.get('named_by') == 'key':
        bits.append('named by the key')
    if s.get('named_by') == 'label':
        bits.append('named in place')
    if s.get('color'):
        bits.append(s['color'])
    lines = [f'series {j}: {_plain(_series_name(s, series))} ({", ".join(bits)})']
    if s.get('note'):
        lines.append(f'note: {s["note"]}')
    cols = [(head, s[key]) for key, head in _COLUMNS.get(s['kind'], ()) if key in s]
    own = [(head, s[key]) for key, head in _COLOR_COLUMNS if key in s]
    n = len(cols[0][1]) if cols else 0
    if cols:
        lines.append('\t'.join(head for head, _ in cols + own))
        lines += ['\t'.join(_plain(v[i]) for _, v in cols + own) for i in range(n)]
    if s.get('segments'):
        lines.append('\t'.join(['x0', 'y0', 'x1', 'y1', *(head for head, _ in own)]))
        lines += ['\t'.join(_plain(v) for v in [*ends, *(c[n + i] for _, c in own)])
                  for i, ends in enumerate(s['segments'])]
    return lines


def _in_brackets(color):
    return f' ({color})' if color else ''


def _note_lines(notes):
    return [f'note: {_plain(n["text"])}{_in_brackets(n.get("color"))}' for n in notes]


def _panel_text(p, k):
    head = f'panel {k + 1}'
    if p.get('twin_of') is not None:
        head += f', a second axis over panel {p["twin_of"] + 1}'
    if p.get('inset_of') is not None:
        head += f', an inset in panel {p["inset_of"] + 1}'
    lines = [head]
    lines += [f'title: {_plain(title)}' for title in (p.get('title'), *p.get('more_titles', ())) if title]
    for a in ('x', 'y', 'z'):
        if f'{a}kind' not in p:
            continue
        kind = p[f'{a}kind'] + (f', {p[a + "scale"]} scale' if p.get(f'{a}scale') else '')
        label = f'{_plain(p[a + "label"])} ' if p.get(f'{a}label') else ''
        lines.append(f'{a}: {label}({kind})')
        if p.get(f'{a}ticks'):
            lines.append(f'{a} ticks: ' + ', '.join(f'{_plain(at)} "{_plain(name)}"'
                                                    for at, name in p[f'{a}ticks']))
    lines += [f'second {a} axis: {_plain(label)}' for a, label in p.get('second_axes', ())]
    lines += [f'colour bar: {_plain(text)}' for text in p.get('color_bars', ())]
    lines.append('')
    series = p.get('series', [])
    for j, s in enumerate(series, start=1):
        lines += _series_text(s, j, series) + ['']

    extra = [f'reference line: {r["axis"]} = {_plain(r["value"])}{_quoted(r.get("label"))}'
             for r in p.get('rules', [])]
    extra += [f'shaded: {s["axis"]} from {_plain(s["from"])} to {_plain(s["to"])}'
              f'{_quoted(s.get("label"))}' for s in p.get('shades', [])]
    extra += [f'point: {_plain(q["text"])} at {_plain(q["x"])}, {_plain(q["y"])}'
              f'{_in_brackets(q.get("color"))}' for q in p.get('points', [])]
    extra += _note_lines(p.get('notes', []))
    for im in p.get('images', []):
        span = f', first row at y = {_plain(im["first_row"])}' if 'first_row' in im else ''
        span += (f', values from {_plain(im["min"])} to {_plain(im["max"])}'
                 if 'min' in im else '')
        extra.append(f'image: grid {"x".join(str(v) for v in im["shape"])}, extent '
                     f'{" ".join(_plain(v) for v in im["extent"])}{span}')
        extra += ['\t'.join(_plain(v) for v in row) for row in im.get('values', [])]
    extra += [f'not digested: {_plain(m)}' for m in p.get('incomplete', [])]
    if extra:
        lines += extra + ['']
    return lines


def companion(name, source, files, d, created=None):
    """The text of the companion `save` writes for the figure saved as `name`.

    `source` is where `save` was called, `<file>:<line>`, or None when it is
    not known; `files` the files written, as (file name, width, height) in
    inches, with the resolution in dots per inch after them for a PNG;
    `d` the figure's digest, or None when the digest is off; `created` where
    the figure was created, `<file>:<line>`, or None when it is not known.
    The text holds nothing that changes between two runs of the same code:
    values keep six significant digits, and every list keeps the figure's
    own order.
    """
    lines = [f'figure: {name}']
    if source:
        lines.append(f'source: {source}')
    if created:
        lines.append(f'created: {created}')
    lines += [f'file: {f}, {_plain(round(w, 3))} x {_plain(round(h, 3))} in'
              + (f', {_plain(dpi[0])} dpi' if dpi else '')
              for f, w, h, *dpi in files]
    if d is None:
        lines.append('digest: off, so no values are recorded')
        return '\n'.join(lines) + '\n'
    lines += [('digest: every plotted value, one per line, to six significant digits; '
               'tab-separated columns'), '']
    own = [f'{head}: {_plain(d[key])}' for key, head in (('title', 'title'), ('xlabel', 'x'), ('ylabel', 'y'))
           if d.get(key)]
    own += _note_lines(d.get('notes', []))
    if own:
        lines += [*own, '']
    for k, p in enumerate(d['panels']):
        lines += _panel_text(p, k)
    return '\n'.join(lines).rstrip('\n') + '\n'


def companion_path(path):
    """The companion of `save(fig, path)`: `path` with `.digest.txt` added."""
    path = Path(path)
    return path.with_name(path.name + COMPANION)


# The lines naming a place in the code, whose line numbers the comparison in
# `write_companion` leaves out.
_CODE_LINE = re.compile(r'^((?:source|created): .*):\d+$', re.MULTILINE)
_FILE_LINE = re.compile(r'^file: (.+?), \S+ x \S+ in(?:, \S+ dpi)?$', re.MULTILINE)


def read_companion(path, errors='strict'):
    """A companion's text, its line ends read as `\\n` whatever they are on
    disk: git on Windows may check text files out with CRLF."""
    return Path(path).read_bytes().decode('utf-8', errors).replace('\r\n', '\n')


def _head(text):
    """A companion's lines before its first blank line: the name, the source,
    the creation, the files and the digest line."""
    return text.split('\n\n', 1)[0]


def _without_line_number(text):
    head, sep, body = text.partition('\n\n')
    return _CODE_LINE.sub(r'\1:', head) + sep + body


def _atomic_write(path, data):
    """Write the bytes `data` to `path` through a temporary file beside it,
    so a reader never finds half a file.

    The replace is retried for a moment while another program, such as a
    file sync, holds the file open, then raises.
    """
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def write_companion(path, text):
    """Write `text` to the companion at `path`, unless the file already holds
    it but for the line numbers of the call and of the creation and its line
    ends; return whether it wrote.

    Code moved within its file changes nothing else, so the file, and the
    version control tracking it, stay as they were; the line recorded is
    then where the call was when the figure last changed.
    """
    path = Path(path)
    try:
        old = read_companion(path)
    except FileNotFoundError:
        old = None
    if old is not None and _without_line_number(old) == _without_line_number(text):
        return False
    _atomic_write(path, text.encode('utf-8'))
    return True


def companion_files(text):
    """The file names a companion's text lists: the PDFs, and the PNGs
    written beside them."""
    return _FILE_LINE.findall(_head(text.replace('\r\n', '\n')))


def find_companion(figure):
    """The companion of a PDF or PNG `save` wrote, or None:
    `<name>.digest.txt` for `<name>.pdf` or `<name>.png`, and for a variant
    `<name>_<target>.pdf` the companion of `<name>`, found by dropping one
    `_` part of the file's name at a time. A companion counts only when it
    lists the file."""
    figure = Path(figure)
    stem = figure.stem
    while True:
        candidate = figure.with_name(stem + COMPANION)
        if candidate.is_file() and figure.name in companion_files(
                read_companion(candidate)):
            return candidate
        if '_' not in stem:
            return None
        stem = stem.rsplit('_', 1)[0]


if __name__ == '__main__':
    # The module is no command. Exiting without a word would let a build step
    # that runs it as one pass for a step that did something.
    sys.exit('figtools.digest is not a command: `save` writes the values a figure '
             'plots beside it, to <name>.digest.txt')
