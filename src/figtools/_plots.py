"""Kinds of plot: `band`, `pointrange`, `dotplot`, `binscatter`,
`label_scatter` and `panels`.
"""

from typing import NamedTuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from ._engine import _make_room, _may_move, _set_lim, _styled, _whole_figure
from ._measure import _data_lines, _in_units
from ._rules import refcurve
from ._style import _Drawn, _grey, _has_grid, _series_color, _text_size, grid_axis


def _numbers(v, what):
    """`v` as floats, NaN where a value is missing or hidden by a mask;
    `what` says whose it is, for the errors.

    Dates are refused: NumPy turns a column of them into nanoseconds or days
    since 1970 without a word, and the figure shows those.
    """
    if np.asarray(v).dtype.kind in 'mM':
        raise TypeError(f'{what} must be numbers, not dates or times; pass a number '
                        'for each, such as the year')
    try:
        # A masked array converts to its data, what the mask hides included.
        return (np.ma.filled(np.ma.asarray(v, float), np.nan) if isinstance(v, np.ma.MaskedArray)
                else np.asarray(v, float))
    except (TypeError, ValueError) as e:
        raise type(e)(f'{what} must be numbers: {e}') from None


def _positions(axis, v, what):
    """`v` as the numbers it is plotted at on `axis`: dates and names take the
    axis's units, which they set as plotting them would when it has none."""
    if not axis.have_units():
        axis.update_units(v)
    return _numbers(_in_units(axis, v), what)


def dotplot(ax, labels: ArrayLike, values: ArrayLike,
            ci: tuple[ArrayLike, ArrayLike] | None = None, color=None,
            baseline=0.0, sort=True, stem=True, markersize=5.5):
    """Cleveland dot plot: one row per category, position encodes value.

    Prefer this to a horizontal bar chart when the quantity is a difference or
    a contribution. Bars anchor the eye at zero and spend ink proportional to
    magnitude, which misleads when the scale does not start at a meaningful
    origin; a dot marks the value and nothing else. `sort` orders rows by
    value, which is what makes a ranking readable, and should stay on unless
    the category order carries meaning of its own, or the rows are drawn by
    several calls: these share one set of names, so their rows must come in
    one order, sorted beforehand, with `sort=False` in each.

    `ci` is a (lo, hi) pair of sequences, one interval per row, which turns
    the figure into a horizontal coefficient plot: the interval is drawn
    through the dot in the dot's own colour and the stems are dropped, since
    the row is already carrying a line. Pair it with `refline(ax, 0,
    axis='x')` when zero is the hypothesis on trial: the values lie along x,
    so the zero rule is vertical.

    `ci` means an interval around the value the dot marks, so the dot
    belongs inside it. Two *alternative measurements* of the same quantity,
    a result at each of two prices or under each of two definitions, are not
    that: passing them as `ci` with the dot on one of them puts the mark on
    an endpoint of its own interval, and on whichever endpoint happens to be
    smaller, so the encoding flips between rows and reads as a plotting bug.
    Draw those as a dumbbell instead, one mark per measurement, named apart
    by fill rather than by position: `dotplot(..., ci=(minimum, maximum))`
    for the connector, the baseline mark on top of it, and the alternative
    as a hollow marker (`facecolor='white'`, `edgecolor=` the row's colour).
    The pair then reads the same way whichever value is larger, and
    collapses to one mark where the two measurements agree.

    `color` is one colour for every row (anything matplotlib reads as a
    colour, an RGB tuple included) or a sequence of one per row; left out, it
    is the first of the style in force.

    The grid, where the style draws one, is kept to the axis of the values.
    The names stand in the left margin, where the layout engine makes room
    for them, turned on and left alone as `label_lines` says.

    Returns the interval or stem collection, when either is drawn, followed
    by the markers.
    """
    labels, values = list(labels), _numbers(values, 'dotplot: values')
    if len(labels) != len(values):
        raise ValueError(f'dotplot: {len(labels)} labels for '
                         f'{len(values)} values; pass one label per row')
    # `color` may be one colour for every row or one per row; a per-row list
    # has to be reordered alongside the values when sorting.
    color = _series_color() if color is None else color
    colors = ([color] * len(values) if mpl.colors.is_color_like(color)
              else list(color))
    if len(colors) != len(values):
        raise ValueError(f'dotplot: {len(colors)} colours for '
                         f'{len(values)} values; pass one colour, or one '
                         'per row')
    if ci is not None:
        lo, hi = (_numbers(v, 'dotplot: the bounds in ci') for v in ci)
        if not (len(lo) == len(hi) == len(values)):
            raise ValueError(f'dotplot: ci has {len(lo)}/{len(hi)} bounds '
                             f'for {len(values)} values')
        if np.any(lo > hi):
            raise ValueError('dotplot: ci lower bound above upper bound')
    if sort:
        o = np.argsort(values, kind='stable')   # ties keep the order given
        labels = [labels[i] for i in o]
        colors = [colors[i] for i in o]
        values = values[o]
        if ci is not None:
            lo, hi = lo[o], hi[o]
    # The rows' names belong to the y-axis, which a second call here, or in a
    # panel sharing it, writes anew: in another order, the dots already drawn
    # would stand against the wrong names.
    for a in ax.get_shared_y_axes().get_siblings(ax):
        rows, dots = getattr(a, '_figtools_rows', (labels, None))
        if rows != labels and dots in a.collections:   # not cleared or taken off since
            raise ValueError(
                'dotplot: an earlier dotplot on this axes, or on one sharing its '
                'y-axis, has other rows or the same rows in another order, and '
                'they share one set of names; put the rows of every call in one '
                'order first and pass sort=False to each, or give the panels '
                'y-axes of their own')
    y = np.arange(len(values))
    drawn = _Drawn()
    if ci is not None:
        drawn.append(ax.hlines(y, lo, hi, color=colors, lw=1.4, alpha=0.85,
                               zorder=2))
    elif stem:
        drawn.append(ax.hlines(y, baseline, values, color=_grey(ax, 'grid'),
                               lw=1.2, zorder=1))
        drawn[-1]._figtools_stem = True   # furniture, which the digest leaves out
    drawn.append(ax.scatter(values, y, color=colors, s=markersize ** 2,
                            zorder=2))
    ax._figtools_rows = (labels, drawn[-1])
    ax.set_yticks(y, labels)
    if _may_move(ax, 'y'):   # rows fill the panel, unless the caller set it
        _set_lim(ax, 'y', -0.7, len(values) - 0.3, auto=False)
    if _styled() or _has_grid(ax.xaxis, ax.yaxis):
        grid_axis(ax, 'x')
    _make_room(_whole_figure(ax))
    return drawn


def band(ax, x: ArrayLike, lo: ArrayLike, hi: ArrayLike, color=None,
         alpha=0.18):
    """Confidence band around the series just drawn.

    Call straight after plotting the series and the band inherits its
    colour, which is what keeps it readable as "the uncertainty of that
    line" rather than a shape of its own; pass `color` to override. Drawn
    with no edge and behind the lines, so the point estimate stays the
    figure and the band stays context. `x` may hold dates or names.

    Returns the band, in a one-element list.
    """
    lo, hi = (_numbers(v, 'band: bounds') for v in (lo, hi))
    if np.any(lo > hi):
        raise ValueError('band: lower bound above upper bound')
    around = None
    if color is None:
        lines = _data_lines(ax)
        if not lines:
            raise ValueError('band: no plotted line to take a colour from; '
                             'pass color=')
        around = lines[-1]
        color = around.get_color()
    drawn = ax.fill_between(_in_units(ax.xaxis, x), lo, hi, color=color, alpha=alpha, lw=0, zorder=1.5)
    drawn._figtools_around = around   # whose uncertainty it is, for the digest
    return _Drawn([drawn])


def pointrange(ax, x: ArrayLike, y: ArrayLike, lo: ArrayLike, hi: ArrayLike,
               color=None, label=None, marker='o', markersize=4.5,
               connect=False):
    """Point estimates with their intervals: coefficient profiles over a
    running variable, event studies.

    A marker at each estimate and a vertical line through its interval,
    with no caps: an error bar's caps add ink at exactly the points of the
    interval that say no more than its ends already do. For an event study,
    add `refline(ax, 0)` and, at the treatment date,
    `refline(ax, date, axis='x')`. `connect` joins the estimates, for a
    profile read as a path. Give it `label` and `label_lines` treats the
    marker series like any other series. `x` may hold dates or names.

    Returns the marker series, followed by the interval collection.
    """
    y = _numbers(y, 'pointrange: y')
    lo, hi = (_numbers(v, 'pointrange: bounds') for v in (lo, hi))
    if not (len(x) == len(y) == len(lo) == len(hi)):
        raise ValueError(f'pointrange: {len(x)} x, {len(y)} y, '
                         f'{len(lo)}/{len(hi)} bounds')
    if np.any(lo > hi):
        raise ValueError('pointrange: lower bound above upper bound')
    x = _in_units(ax.xaxis, x)
    kw = {'label': label} if label is not None else {}
    if color is not None:
        kw['color'] = color
    ln, = ax.plot(x, y, marker=marker, ms=markersize,
                  lw=1.1 if connect else 0, **kw)
    bars = ax.vlines(x, lo, hi, color=ln.get_color(), lw=1.4, alpha=0.85,
                     zorder=ln.get_zorder())
    return _Drawn([ln, bars])


def _ols_line(x, y, helper):
    """Intercept and slope of y on x, plus the fit's R²; `helper` is who
    asks, for the errors.

    From deviations from the means, so that a regressor far from zero, as a
    year or a sum in euros is, costs no precision."""
    if len(x) < 2:
        raise ValueError(f'{helper}: a fit needs at least two observations')
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f'{helper}: non-finite values; drop missings first')
    # The values are asked, not their deviations: the mean of a repeated 0.1
    # is a digit off 0.1.
    if x.min() == x.max():
        raise ValueError(f'{helper}: x takes a single value, so no line can be '
                         'fitted; leave out the fit')
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(dx @ dx), float(dy @ dy), float(dx @ dy)
    b = sxy / sxx
    resid = dy - b * dx
    r2 = 1 - float(resid @ resid) / syy if syy > 0 else float('nan')
    return (float(y.mean() - b * x.mean()), b), r2


def _refuse_scales(ax, helper, what):
    """Raise ValueError when an axis of `ax` is not linear: a fit is a
    straight line in the values given, which another scale would bend."""
    for name, scale in (('x', ax.get_xscale()), ('y', ax.get_yscale())):
        if scale != 'linear':
            raise ValueError(
                f'{helper}: {what} a straight line in the values given, and the '
                f"{name}-axis is on a {scale} scale, where that line is not "
                'straight and is rarely the one meant. To fit in logs, pass the '
                'logs, such as np.log10(x), on a linear axis; otherwise leave '
                'the fit out')


def _partialled(v, controls):
    """`v` less its projection on `controls` and a constant, with its mean
    added back.

    Each control is centred and scaled to unit variance first. Solved in raw
    units, least squares drops as noise whatever is small beside the largest
    column, and more of it the more observations there are: with a year and
    its square, or assets in euros, that is the constant and the year
    themselves, and the slope comes out wrong with no warning."""
    dev = controls - controls.mean(axis=0)
    size = np.sqrt((dev ** 2).mean(axis=0))
    # Constant columns say nothing beside the intercept. Their deviations are
    # rounding, which dividing by its own size would turn into a regressor.
    keep = size > 1e-12 * np.abs(controls).max(axis=0)
    dv = v - v.mean()
    if keep.any():
        z = dev[:, keep] / size[keep]
        # The cutoff is fixed: the default grows with the observations.
        dv = dv - z @ np.linalg.lstsq(z, dv, rcond=1e-12)[0]
    return dv + v.mean()


def label_scatter(ax, x: ArrayLike, y: ArrayLike, labels: ArrayLike,
                  color=None, fontsize=None, fit=False, note=False):
    """Scatter in which the name is the mark.

    For a country- or industry-level scatter the reader wants to know which
    point is which more than they want a dot: printing the name at the data
    position gives every observation its identity with nothing to look up.
    The names sit exactly at their points and are never moved apart:
    position encodes value, and names overprinting each other in a cluster
    are overlapping observations, which the figure is supposed to show
    (`collisions` lets them overlap one another for the same reason, but
    reports any other label over a name). Use `label_points` when the marks
    should stay dots and the names annotate them. Where the style draws a
    frame, `ax.margins(0.1)` keeps the outermost names inside it.

    `fit` draws the OLS line through the observations as a background
    reference curve (`refcurve`); `note` writes N and that fit's R² in the
    top-left corner, at the running text size. Both describe a straight line
    in the values given, so on an axis that is not linear they are an error:
    pass the logs on a linear axis instead. The names print two points below
    the running size, as `label_points` does. `color` is one colour for every
    name (anything matplotlib reads as a colour, an RGB tuple included) or a
    sequence of one per name; left out, it is the first of the style in
    force. `x` and `y` may hold dates, and without a fit or a note names too.

    Returns the names, followed by the fit line and the note when drawn.
    """
    labels = list(labels)
    x, y = (v if hasattr(v, '__array__') else list(v) for v in (x, y))
    if not (len(x) == len(y) == len(labels)):
        raise ValueError(f'label_scatter: {len(x)} x, {len(y)} y, '
                         f'{len(labels)} labels')
    color = _series_color() if color is None else color
    colors = ([color] * len(labels) if mpl.colors.is_color_like(color)
              else list(color))
    if len(colors) != len(labels):
        raise ValueError(f'label_scatter: {len(colors)} colours for '
                         f'{len(labels)} labels')
    fontsize = _text_size() - 2 if fontsize is None else fontsize
    if fit or note:
        _refuse_scales(ax, 'label_scatter', 'fit and note describe')
        if any(isinstance(v, str) for v in (*x, *y)):
            raise ValueError('label_scatter: fit and note describe a line through '
                             'numbers or dates, and x or y holds names; leave them out')
    xa = _positions(ax.xaxis, x, 'label_scatter: x')
    ya = _positions(ax.yaxis, y, 'label_scatter: y')
    drawn = _Drawn()
    for xi, yi, text, c in zip(xa, ya, labels, colors):
        t = ax.annotate(str(text), xy=(xi, yi), ha='center', va='center',
                        color=c, fontsize=fontsize)
        t._figtools_mark = True
        drawn.append(t)
    # Text does not autoscale the axes the way plotted artists do, so feed
    # the points into the data limits by hand or the panel ignores them.
    ax.update_datalim(np.column_stack([xa, ya]))
    ax.autoscale_view()
    if fit or note:
        b, r2 = _ols_line(xa, ya, 'label_scatter')
        if fit:
            gx = np.array([xa.min(), xa.max()])
            drawn += refcurve(ax, gx, b[0] + b[1] * gx)
            drawn[-1]._figtools_fit = 'label_scatter'
        if note:
            drawn.append(ax.annotate(
                f'N = {len(x)}   R² = {r2:.2f}', xy=(0.02, 0.97),
                xycoords='axes fraction', ha='left', va='top',
                color=_grey(ax, 'text'), fontsize=_text_size()))
            drawn[-1]._figtools_fit = 'label_scatter'
    return drawn


class _Binned(NamedTuple):
    """What `binscatter` returns: the bin means of x and of y, and the fit's
    slope (None without a fit). Like `_Drawn`, a notebook displays it as
    nothing."""

    x: np.ndarray
    y: np.ndarray
    slope: float | None

    def _ipython_display_(self):
        pass


def binscatter(ax, x: ArrayLike, y: ArrayLike,
               controls: ArrayLike | None = None, bins=20, color=None,
               fit=True):
    """Binned scatter: the mean of y within quantile bins of x, with an OLS
    fit.

    The bins are cut at the quantiles of x, as Stata's `xtile` cuts them,
    and every observation with the same x falls in the same bin, so `bins`
    is a maximum: a mass point that spans several quantiles makes one bin,
    and the bins it empties are dropped. Where x takes at most `bins`
    distinct values, each value is its own bin. Splitting tied values
    across bins would draw sampling noise among identical x as if it were
    variation along x. The bins depend only on the data, not on the order
    of the rows.

    `controls`, call them w, residualises both x and y on w, with an
    intercept, before binning, and adds each variable's mean back so the
    panel stays in the units of the raw data. By Frisch-Waugh-Lovell the
    fitted slope is then the coefficient on x in the regression of y on x
    and w. The bin means trace E[y | x, w] only when it is linear in x:
    otherwise the residualised picture can misstate its shape, as
    Cattaneo, Crump, Farrell and Feng (2024), "On Binscatter", American
    Economic Review, show, along with a construction that avoids it.

    The fit line's slope comes from the underlying observations, not the
    bin means: the dots are the visual, the microdata are the estimate. The
    line runs from the first bin mean to the last, as Stata's `binscatter`
    draws it, so the panel frames the dots. On an axis that is not linear
    the fit is an error: pass the logs on a linear axis instead.
    Missing values are an error rather than silently dropped; filter them
    before calling.

    Returns the bin means of x, the bin means of y and the slope, as a
    named tuple (`x`, `y`, `slope`) that unpacks like a plain one.
    """
    x, y = _numbers(x, 'binscatter: x'), _numbers(y, 'binscatter: y')
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f'binscatter: x {x.shape} against y {y.shape}')
    if fit:
        _refuse_scales(ax, 'binscatter', 'the fit is')
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('binscatter: non-finite values; drop missings first')
    if controls is not None:
        C = _numbers(controls, 'binscatter: controls')
        if C.ndim == 1:
            C = C[:, None]
        if len(C) != len(x) or not np.isfinite(C).all():
            raise ValueError('binscatter: controls misshaped or non-finite')
        left = _partialled(x, C)
        # What the controls leave of an x they determine is rounding, and a
        # slope on it is noise.
        if fit and x.min() == x.max():
            raise ValueError('binscatter: x takes a single value, so no line can '
                             'be fitted; pass fit=False')
        if x.min() < x.max() and left.std() < 1e-6 * x.std():
            raise ValueError('binscatter: the controls determine x, so nothing of '
                             'it is left to vary; drop one of them')
        x, y = left, _partialled(y, C)
    if (not isinstance(bins, (int, np.integer)) or isinstance(bins, bool)
            or not 1 <= bins <= len(x)):
        raise ValueError(f'binscatter: bins must be a whole number from 1 to '
                         f'{len(x)} (the number of observations), not '
                         f'{bins!r}')
    # Sorted on y within tied x as well, so the rows reach every sum below
    # in one order whatever order they came in, and the means agree to the
    # last digit.
    order = np.lexsort((y, x))
    x, y = x[order], y[order]
    values = np.unique(x)
    if len(values) <= bins:
        cell = np.searchsorted(values, x)
    else:
        # Stata's default percentiles (`_pctile`, which `xtile` uses): with
        # P = n k / bins, cut k is the mean of the P-th and next order
        # statistics when P is whole, otherwise the order statistic just
        # above P. Integer arithmetic decides which, so no cut depends on
        # rounding. An observation goes in bin k when it is above cut k-1
        # and at most cut k, so tied values share a bin.
        nk = len(x) * np.arange(1, bins)
        j = nk // bins
        cuts = np.where(nk % bins == 0, (x[j - 1] + x[j]) / 2, x[j])
        cell = np.searchsorted(cuts, x, side='left')
    _, cell = np.unique(cell, return_inverse=True)   # empty bins dropped
    count = np.bincount(cell)
    xm = np.bincount(cell, weights=x) / count
    ym = np.bincount(cell, weights=y) / count
    ax.scatter(xm, ym, color=_series_color() if color is None else color,
               s=5.5 ** 2, zorder=2)
    slope = None
    if fit:
        b, _ = _ols_line(x, y, 'binscatter')
        # Across the dots, not the observations: with skewed x the largest
        # observations sit far beyond the last bin mean, and a line drawn
        # out to them would run where no dot is shown and set the panel's
        # width by the single most extreme one. The bin means are sorted.
        gx = np.array([xm[0], xm[-1]])
        refcurve(ax, gx, b[0] + b[1] * gx)[0]._figtools_fit = 'binscatter'
        slope = float(b[1])
    return _Binned(xm, ym, slope)


def panels(n=2, aspect=0.68, width=None, **kw):
    """A row of `n` panels sized as one document-width figure.

    The grid that recurs in practice is the side-by-side pair. Sizing the
    row from the running figure width keeps a pair the same width as a
    single figure, each panel proportionally narrower, rather than letting
    matplotlib pick something unrelated to the document. `aspect` is each
    panel's height over its own width. Keywords pass to `plt.subplots`.

    The row has matplotlib's constrained layout, which makes room for what
    stands between the panels and below them, unless the settings in force or
    a keyword, such as `layout='none'`, say otherwise.
    """
    w = float(plt.rcParams['figure.figsize'][0]) if width is None else width
    fig, axes = plt.subplots(1, n, figsize=(w, w / n * aspect), **kw)
    _make_room(fig)
    return fig, axes
