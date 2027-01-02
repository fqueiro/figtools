"""The names of lines drawn without one, from the legend that gives them.

Matplotlib keeps a line's name on the line. Other packages keep it in the
legend alone: seaborn draws its lines unnamed, beside empty ones that carry
the names for the legend, and plotnine draws a legend of its own. There a
line is told by its look, as a reader tells it: by its colour, its dashes,
its marker or its width, whichever the entries of the legend differ in.
"""

import re
import warnings
from collections import Counter
from typing import NamedTuple

import matplotlib as mpl
import matplotlib.container
import matplotlib.offsetbox
import numpy as np

from ._measure import _data_lines, _joined, _marked, _plotted_lines


class _Look(NamedTuple):
    """What tells a line, or the sample of one in a legend, apart from
    others; None for what a sample does not show."""

    color: str | None
    dashes: tuple | None   # empty for an unbroken stroke
    marker: str | None
    width: float | None


class _Entry(NamedTuple):
    """An entry of a legend: its words, and the look of its sample."""

    text: str
    look: _Look


def _has_points(line):
    """Whether a line has any point to be drawn at."""
    return bool(np.isfinite(np.asarray(line.get_xydata(), float)).all(axis=1).any())


def _is_empty(artist):
    """Whether a line has no points, or a bar neither height nor width: one
    drawn for the legend alone."""
    if isinstance(artist, mpl.patches.Rectangle):
        return artist.get_width() == artist.get_height() == 0
    return isinstance(artist, mpl.lines.Line2D) and not _has_points(artist)


def _hex(color, alpha=None):
    """A colour as hex, or None for one that does not show. Of several, as a
    collection has, the first."""
    if color is None or (not isinstance(color, str) and not len(color)):
        return None
    rgba = mpl.colors.to_rgba_array(color, alpha)
    return mpl.colors.to_hex(rgba[0]) if len(rgba) and rgba[0][3] > 0 else None


def _look_of(artists):
    """The look of what `artists` draw together: a line, or the sample of a
    legend's entry, which may be a stroke, a dot over it and a ground behind.
    None when they draw nothing, as beside the title seaborn gives to a part
    of a legend, or nothing in one colour, as an image."""
    stroke = dot = fill = dashes = marker = width = None
    for a in artists:
        if isinstance(a, mpl.lines.Line2D):
            # One point alone draws no stroke, though the line has a style.
            if _joined(a) and len(a.get_xdata()) != 1 and (own := _hex(a.get_color())):
                stroke, dashes = own, tuple(a._unscaled_dash_pattern[1] or ())
                width = round(float(a.get_linewidth()), 3)
            if _marked(a) and (own := _hex(a.get_markerfacecolor()) or _hex(a.get_markeredgecolor())):
                dot, marker = own, str(a.get_marker())
        elif hasattr(a, 'get_facecolor') and (not isinstance(a, mpl.collections.PathCollection)
                                              or np.any(a.get_sizes())):
            edge = _hex(a.get_edgecolor()) if np.any(a.get_linewidth()) else None
            fill = _hex(a.get_facecolor()) or edge or fill   # the last is drawn over its ground
    color = stroke or dot or fill
    return None if color is None else _Look(color, dashes, marker, width)


def _parts(pairs):
    """The entries of a legend, given as (text, artists) in order, by the
    parts it falls into: one whose sample draws nothing is the title of the
    next, as where seaborn names the colours and then the dashes."""
    parts = [[]]
    for text, artists in pairs:
        text, look = ' '.join(text.split()), _look_of(artists)
        if look is None:
            parts.append([])
        elif text:
            parts[-1].append(_Entry(text, look))
    return [part for part in parts if part]


def _packed_entries(box):
    """The entries of a legend built from offset boxes, as plotnine's is, by
    its parts: each a box that packs one drawing and one text."""
    parts = {}

    def walk(a, holder, whole):
        kids = [c for c in a.get_children() if c.get_visible()]
        drawn, words = ([c for c in kids if isinstance(c, kind)]
                        for kind in (mpl.offsetbox.DrawingArea, mpl.offsetbox.TextArea))
        if len(drawn) == len(words) == 1:
            # The entries stand in columns, and the columns in the box of their part.
            parts.setdefault(id(whole), []).append(
                (words[0].get_text(), [c for c in drawn[0].get_children() if c.get_visible()]))
            return
        for c in kids:
            if isinstance(c, mpl.offsetbox.OffsetBox):
                walk(c, a, holder)

    walk(box, box, box)
    return [part for pairs in parts.values() for part in _parts(pairs)]


def _samples(legend):
    """The texts of a matplotlib legend, each with its sample. Of what it can
    draw no sample for, matplotlib writes no text, and lists None."""
    return list(zip(legend.get_texts(), (h for h in legend.legend_handles if h is not None), strict=False))


def _legend_entries(legend):
    """The entries of a matplotlib legend, by its parts."""
    return _parts((text.get_text(), [sample]) for text, sample in _samples(legend))


def _shared_entries(fig):
    """The entries of the legends that a figure draws outside its panels, as
    seaborn's grids, `fig.legend` and plotnine do."""
    parts, figures = [], [fig]
    for f in figures:
        figures += [sub for sub in f.subfigs if sub.get_visible()]
        for legend in f.legends:
            parts += _legend_entries(legend) if legend.get_visible() else []
        for a in f.artists:
            parts += _packed_entries(a) if a.get_visible() and isinstance(a, mpl.offsetbox.OffsetBox) else []
    return parts


def _entries(ax):
    """The entries that may name what `ax` draws, by the parts of their
    legend, from the first of these to have any: the empty lines and bars
    that carry names for a legend, the legend of the axes, those of the
    figure."""
    empty = _parts((a.get_label(), [a]) for a in (*ax.get_lines(), *ax.patches)
                   if a.get_label() and not str(a.get_label()).startswith('_') and _is_empty(a))
    legend = ax.get_legend()
    return (empty or (_legend_entries(legend) if legend is not None and legend.get_visible() else [])
            or _shared_entries(ax.figure.figure))


def _differ(part, alone):
    """In what the entries of one part of a legend differ. The one entry of a
    legend (`alone`) is told by its colour and its dashes, or its marker when
    it has no stroke; that of a part, by its colour, as the other parts may
    be of the dashes."""
    if len(part) > 1:
        return [name for name in _Look._fields if len({getattr(e.look, name) for e in part}) > 1]
    look = part[0].look
    return ['color', *(['dashes'] if look.dashes is not None else ['marker'] if look.marker else [])][:2 if alone else 1]


def _name_of_look(look, parts):
    """The name that the parts of a legend give a line of this look, None
    when they give none, or a tuple of the entries that fit it equally well.

    Where one part names the colours and another the dashes, the line has a
    name in both, as 'North, before'. Two parts that both name colours do not
    add up to a name: either may be meant. What names no colour names a line
    of the colour its samples have, when no part names colours."""
    told = [_differ(part, alone=len(parts) == 1) for part in parts]
    by_color = any('color' in names for names in told)
    found = []   # of each part that has the line, the entries that fit it and whether they name its colour
    for part, names in zip(parts, told):
        fits = [e.text for e in part if all(getattr(e.look, name) == getattr(look, name) for name in names)]
        if fits and (by_color or part[0].look.color == look.color):
            found.append((fits, 'color' in names))
    of_color = [text for fits, colors in found if colors for text in fits]
    if by_color and not of_color:
        return None
    several = of_color if len(of_color) > 1 else next((fits for fits, _ in found if len(fits) > 1), None)
    return tuple(several) if several else ', '.join(text for fits, _ in found for text in fits) or None


def _told(line):
    """A line as an error describes it, for its author to find it."""
    look = _look_of([line])
    return (look.color + (' dashed' if look.dashes else '') + (f' with {look.marker!r} markers' if look.marker else ''))


def _loose_lines(ax):
    """The lines drawn in data space that carry no name, in draw order, but
    for the caps of error bars."""
    caps = {id(cap) for c in ax.containers if isinstance(c, mpl.container.ErrorbarContainer) for cap in c.lines[1]}
    return [ln for ln in _data_lines(ax) if id(ln) not in caps and ln.get_visible() and _has_points(ln) and _look_of([ln])
            and (not ln.get_label() or ln.get_label().startswith('_'))]


def _known_names(ax, lines):
    """The names of `lines`, which carry none themselves, by their id: the
    one a helper found or was given before, that of the error bars a line is
    of, or its legend's. Beside them, what the legend leaves open, as an
    error would put it, and the lines it has nothing for.

    Of several lines an entry fits, as the estimates seaborn joins and the
    intervals it draws in the same colour, the one that has all of the
    entry's look is the series, when the others lack its marker alone."""
    bars = {id(c.lines[0]): c.get_label() for c in ax.containers
            if isinstance(c, mpl.container.ErrorbarContainer) and c.lines[0] is not None
            and c.get_label() and not str(c.get_label()).startswith('_')}
    names = {id(ln): getattr(ln, '_figtools_name', None) or bars.get(id(ln)) for ln in lines}
    parts, doubts, strange, fitting = _entries(ax), [], [], {}
    for ln in lines:
        if names[id(ln)] is None:
            look = _look_of([ln])
            found = _name_of_look(look, parts) if look else None
            if isinstance(found, tuple):
                doubts.append(f"{' and '.join(map(repr, found))} look alike in the legend, and either may be "
                              f'the {_told(ln)} line')
            elif found:
                fitting.setdefault(found, []).append(ln)
            else:
                strange.append(ln)
    markers = {e.text: e.look.marker for part in parts for e in part}
    for name, alike in fitting.items():
        looks = [_look_of([ln]) for ln in alike]
        whole = [ln for ln, look in zip(alike, looks) if look.marker == markers.get(name)] if len(alike) > 1 else alike
        rest = [look for look in looks if look.marker != markers.get(name)]
        if len(whole) == 1 and len({look.dashes for look in looks}) == 1 and not any(look.marker for look in rest):
            names[id(whole[0])] = name
        elif len(alike) == 1:
            names[id(alike[0])] = name
        else:
            doubts.append(f"{name!r} fits {len(alike)} lines ({', '.join(map(_told, alike[:4]))}"
                          + (', ...)' if len(alike) > 4 else ')'))
    return {i: name for i, name in names.items() if name}, doubts, strange


def _named_lines(ax, helper, texts=None):
    """The lines `helper` is to write names or `texts` beside, in draw order,
    and the name of each: those that carry one; and where none does, or some
    of them have no points, those the legend names too.

    With `texts` the lines may have no name at all, and take the texts for
    theirs. ValueError when a line has to be told which it is. An empty line
    whose name fits no other is returned as it is, a series without data."""
    own = _plotted_lines(ax)
    drawn, loose = [ln for ln in own if _has_points(ln)], _loose_lines(ax)
    if not own and not loose:
        instead = '; key(ax) writes the names its legend gives in a corner' if _entries(ax) else ''
        raise ValueError(f'{helper}: no labelled lines on this axes{instead}')
    names, doubts, strange = ({}, [], []) if own and len(drawn) == len(own) else _known_names(ax, loose)
    if own and not names and not doubts:
        return own, [ln.get_label() for ln in own]
    if names and not doubts:
        lines = [ln for ln in ax.get_lines() if ln in drawn or id(ln) in names]
        if strange:
            warnings.warn(f"{helper}: the legend has no name for {', '.join(map(_told, strange[:6]))}"
                          f"{', ...' if len(strange) > 6 else ''}, which {'is' if len(strange) == 1 else 'are'} left "
                          'without one', stacklevel=3)
        return lines, _remember(lines, [names.get(id(ln)) or ln.get_label() for ln in lines])
    lines = [ln for ln in ax.get_lines() if ln in drawn or ln in loose]
    shown = ', '.join(map(_told, lines[:6])) + (', ...' if len(lines) > 6 else '')
    instead = (f'pass texts=, a name for each of the {len(lines)} lines in the order they were drawn: {shown}'
               if len(lines) > 1 else f"pass texts=, the name of the {shown} line in a list")
    if texts is None:
        why = ('the legend does not say which line is which: ' + '; '.join(doubts) if doubts else
               'no labelled lines on this axes, nor a legend that names the ones it has')
        raise ValueError(f'{helper}: {why}; {instead}')
    if len(texts) != len(lines):
        raise ValueError(f'{helper}: {len(texts)} texts for {len(lines)} lines; {instead}')
    return lines, _remember(lines, [ln.get_label() if ln in drawn else str(t) for ln, t in zip(lines, texts)])


def _remember(lines, names):
    """Keep on each line the name found for it or given to it, so that the
    digest has it and a later helper needs no legend; return the names. A
    text that is a number, such as a line's last value, names nothing."""
    for ln, name in zip(lines, names):
        if ln.get_label() != name and re.search(r'[^\W\d_]', name):
            ln._figtools_name = name
    return names


def _series_entries(ax):
    """What `key` writes when told nothing: each name on `ax` with its
    colour. They are those of the lines that carry one, or else the entries
    of the legend that stand for what the panel draws."""
    own = [ln for ln in _plotted_lines(ax) if _has_points(ln)]
    found = ([(ln.get_label(), ln.get_color()) for ln in own]
             or [(e.text, e.look.color) for part in _entries(ax) for e in part])
    if not found:
        raise ValueError("key: no named series on this axes, and no legend; pass the entries, as [('North', 'C0')]")
    twice = [color for color, n in Counter(mpl.colors.to_hex(color) for _, color in found).items() if n > 1]
    if twice:
        alike = [text for text, color in found if mpl.colors.to_hex(color) == twice[0]]
        raise ValueError(f"key: {' and '.join(map(repr, alike))} have one colour, {twice[0]}, so a word in it "
                         'does not say which series it names; pass the entries, with words that tell them apart')
    return found
