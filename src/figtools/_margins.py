"""The margins that `fig.tight_layout()` fitted, at another size of the figure.

`tight_layout()` fits the margins once, at the size the figure has then, and
keeps them as shares of it. So do the grids of seaborn (`relplot`, `lmplot`,
`pairplot` and the others), and several figures of statsmodels, which call it
as they finish. Drawn smaller, such a figure leaves its labels a smaller
margin, though they are as large as before, and they run off it.
"""

from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib.layout_engine import PlaceHolderLayoutEngine

from ._check import _drawn_texts, _is_shown
from ._engine import _draw_quietly, _measurable, _own_style, _renderer

_SIDES = 'left', 'right', 'bottom', 'top'


def _fitted_once(fig):
    """Whether `tight_layout()` fitted the margins of a figure. It leaves an
    engine that does nothing, of the kind that goes with its own, as
    `_hold_layout` does for a figure made without one: that one is marked.

    Not of the package's own style, where constrained layout makes the room
    and the call is a mistake that matplotlib warns of: such a figure is
    drawn as it always was."""
    engine = fig.get_layout_engine()
    return (isinstance(engine, PlaceHolderLayoutEngine) and engine.adjust_compatible and engine.colorbar_gridspec
            and engine is not getattr(fig, '_figtools_held', None) and not _own_style(fig)
            and any(getattr(fig.subplotpars, side) != mpl.rcParams[f'figure.subplot.{side}'] for side in _SIDES))


class _Margins(NamedTuple):
    """The room around and between the panels of a figure, in inches."""

    left: float
    right: float
    bottom: float
    top: float
    between: tuple   # two columns, two rows
    panels: tuple    # columns, rows


def _margins(fig):
    """The `_Margins` of a figure at the size it has."""
    grids = [ax.get_subplotspec().get_topmost_subplotspec().get_gridspec().get_geometry()
             for ax in fig.axes if ax.get_subplotspec() is not None]
    rows, columns = np.max(grids, axis=0) if grids else (1, 1)
    at, (w, h) = fig.subplotpars, fig.get_size_inches()

    def between(size, share, n):   # matplotlib gives the gap as a share of a panel's side
        return share * size / (n + share * (n - 1))
    return _Margins(at.left * w, (1 - at.right) * w, at.bottom * h, (1 - at.top) * h,
                    (between((at.right - at.left) * w, at.wspace, columns),
                     between((at.top - at.bottom) * h, at.hspace, rows)), (columns, rows))


def _set_margins(fig, m, axes):
    """Give a figure the margins `m`, and the boxes that go with them to
    `axes`; return whether they leave its panels any room."""
    shares = []
    for size, first, last, gap, n in zip(fig.get_size_inches(), (m.left, m.bottom), (m.right, m.top), m.between,
                                         m.panels):
        side = (size - first - last - gap * (n - 1)) / n
        if side <= 0:
            return False
        shares.append((first / size, 1 - last / size, gap / side))
    (left, right, wspace), (bottom, top, hspace) = shares
    fig.subplotpars.update(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    for ax in axes:
        _put(ax, ax.get_subplotspec().get_position(fig))
    return True


def _put(ax, box):
    """Give an axes its box, without the mark matplotlib leaves on one that
    was placed by hand."""
    in_layout = ax.get_in_layout()
    ax.set_position(box)
    ax.set_in_layout(in_layout)


def _overhang(fig):
    """How far the texts of the panels run off each side of a figure, in
    inches: the left, the right, the foot and the top."""
    renderer, (w, h) = _renderer(fig), fig.bbox.size
    boxes = np.array([mpl.text.Text.get_window_extent(t, renderer).extents for n, t in _drawn_texts(fig)
                      if n >= 0 and _is_shown(t, renderer)]).reshape(-1, 4)
    off = [-boxes[:, 0], boxes[:, 2] - w, -boxes[:, 1], boxes[:, 3] - h]
    return [float(side.max(initial=0)) / fig.dpi for side in off]


def _margin_fitter(fig):
    """Two functions: one that fits the margins of `fig` to the size it has
    been given since, and one that gives it the margins it had. Neither does
    anything to a figure whose margins are not those of `tight_layout()`.

    The margins are as wide in inches as they were, whatever made them: the
    texts in them are as large at any size, and so is the legend for which
    seaborn leaves a margin, and a title for which one was widened by hand
    after the call. Where a text still runs off, as when the ticks at this
    size have longer numbers, or a name was written since the call, the
    margin there is widened by what it lacks."""
    if not _fitted_once(fig):
        return lambda: None, lambda: None
    first = _margins(fig)
    pars = {name: getattr(fig.subplotpars, name) for name in (*_SIDES, 'wspace', 'hspace')}
    boxes = [(ax, ax.get_position(original=True)) for ax in fig.axes]
    # Of those with a place in the grid, one may have been moved from it by hand.
    in_grid = [ax for ax, box in boxes if ax.get_subplotspec() is not None
               and np.allclose(box.bounds, ax.get_subplotspec().get_position(fig).bounds)]

    def fit():
        m = first
        for _ in range(4):
            if not _set_margins(fig, m, in_grid):
                return   # no room for the panels: the check says what is cut off
            with _measurable(fig):
                _draw_quietly(fig)
                off = _overhang(fig)
            if max(off) * fig.dpi <= 0.5:   # as the check lets pass
                return
            m = m._replace(**{side: getattr(m, side) + inches + 0.02 for side, inches in zip(_SIDES, off)
                              if inches > 0})

    def give_back():
        fig.subplotpars.update(**pars)
        for ax, box in boxes:
            _put(ax, box)
    return fit, give_back
