"""A figure style and plotting helpers for research documents.

One call to `setup()` at the top of a document, and every figure in it
matches every other figure drawn with the package. Beyond the style, the
package does four things: it keeps beside each saved figure the values it
plots and the place in the code that made it, so the figure leads back to
both; it names series with direct labels that place themselves clear of one
another and of the data; it measures a drawn figure for any label that
collides with something (`collisions`), and `save` refuses to write one that
does; and it exports each figure at the physical size of its destination,
the paper column and the slide. Helpers cover the plot types common in empirical work (time
series with bands, dot plots, pointranges, binned and labelled scatters).
`style()` applies the same inside a `with` block and undoes it on leaving,
for code that shares a process with other plotting.

The choices are inspired by Kieran Healy's *Data Visualization*:

  * Direct labelling in place of legends. A legend forces a reader to hold a
    colour in memory and hop between the key and the line; a label at the end
    of the line does not. `label_lines`, `label_points` and `label_last` do
    this, and `key` is the fallback for the figure that cannot. Line labels
    hang in the figure margin beyond the panel, the way ggplot draws them
    with clipping off: the panel stays the data region, and the layout
    engine reserves the space the labels need rather than the axis being
    stretched to hold them. Where that margin is wanted for the lines' end
    values, `label_lines_inside` puts the names in the plot, each beside its
    line.
  * Reference lines, shaded bands and filled areas annotated in place
    ("parity", "fragile data", the regions of a map) rather than left for
    the reader to infer.
  * No frame around the data at all: no spines, no tick marks. The grid and
    the floating tick labels carry every reference the reader needs; axis
    lines are frame ink.
  * Gridlines only on the axis carrying the measurement, drawn light and
    behind the data, so they support reading values without competing; they
    stop where the data stops instead of running on under the labels.
  * Ticks that name values the data can take: where everything plotted
    against an axis is a whole number, so are its ticks, since matplotlib's
    default steps would otherwise label a year axis 2007.5, 2010.0, 2012.5.
  * One colour-blind-safe categorical palette (Tol vibrant), seven colours
    assigned in a fixed order, so up to seven series in a panel each get a
    colour of their own; matplotlib's cycle gives the eighth the first
    colour again. Since a direct label names its series by colour,
    `label_lines` refuses to name two series drawn alike.
  * The caption names the quantity, its unit and its sign convention, and
    the reference rule is named on the line, so no axis label or panel
    title repeats them; an axis label stays only where the ticks alone
    would mislead, as on a scatter whose two axes are different variables,
    and a panel title (`ax.set_title`) names what tells the panels apart,
    such as a group or a scenario. Limits
    are left to autoscale, which includes the reference rule; a limit set
    by hand states its reason in a comment, and no helper moves it.
  * Two type sizes derived from one base (`setup(base=...)`): titles and
    axis labels at the base, every other piece of text half a point below.
    The one exception is the names `label_points` and `label_scatter` print
    at scatter points, two points smaller again so that many of them fit.
    One knob makes size drift between elements structurally impossible,
    and turns the slide version of a figure into a larger base rather than
    a retouching session.
  * Figures leave the document at the physical size of their destination
    (`save`): the paper column, the slide slot. Included at natural size,
    type lands on the page at its true point size; scaling at inclusion
    time is what un-sizes fonts.

Position encodes value throughout; where a comparison is of magnitudes
across categories, `dotplot` draws Cleveland dot plots instead of bars,
which spend ink on a length the reader does not need.

Direct labelling only works if the labels can be read, so the labels place
themselves: each is moved clear of the others, of the plotted lines and of
the markers, with a hairline leader once it has moved far enough that the
pairing stops being obvious, and a label too wide for the figure is broken
into two or three lines so the panel keeps its width. That has to happen
when the figure is drawn, because it depends on how big the panel turned
out to be, so it runs from a draw callback and recomputes on every draw
rather than being decided when the label is created. `collisions` measures
a drawn figure for what is left; it is the check to run on a figure rather
than squinting at it.

The drawing helpers return what they drew (the lines, labels, bands and
markers, for restyling), in a list that a notebook displays as nothing, so
a helper call ending a cell prints no output between the figure and its
caption. `binscatter` returns its bin means and slope the same way.

Every figure `save` writes has a digest of its plotted data (`digest`), so
a reader that cannot see the image, a program or a language model working
from the paper, can still read the figure: its series, values, rules and
annotations. `save` writes it, with the lines of code that created the
figure and that called `save`, into a plain-text companion beside the PDFs.
No figure file carries it, so neither does a paper or a page that includes
one. The digest holds the plotted values themselves, the observations of a
scatter included: `setup(digest=False)` turns it off, and
`save(..., digest=False)` leaves it out of one figure's companion.
"""

import contextlib
import copy
import hashlib
import importlib.metadata
import io
import itertools
import json
import linecache
import os
import pickle
import re
import sys
import sysconfig
import types
import warnings
import weakref
from functools import cache, partial
from itertools import combinations, pairwise
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from matplotlib.transforms import AffineDeltaTransform, Bbox, TransformNode
from numpy.typing import ArrayLike

__all__ = [
    'BASE_SIZE',
    'GREY',
    'PALETTE',
    'TARGET_WIDTHS',
    '__version__',
    'band',
    'binscatter',
    'collisions',
    'dotplot',
    'grid_axis',
    'key',
    'label_area',
    'label_last',
    'label_lines',
    'label_lines_inside',
    'label_points',
    'label_scatter',
    'panels',
    'pointrange',
    'refcurve',
    'refline',
    'save',
    'setup',
    'shade',
    'style',
]

__version__ = importlib.metadata.version('figtools')

# Neutral greys for non-data ink. Nothing structural is drawn in a palette
# colour, so colour always means "this is a data series".
GREY = {'rule': '0.45', 'grid': '0.88', 'text': '0.35', 'shade': '0.93'}

# Fixed categorical colour order (Paul Tol's vibrant scheme, CVD-safe): seven
# colours, assigned to series in this order, which is the colour cycle `setup`
# sets. The cycle starts again at the eighth series, which is drawn like the
# first; `label_lines` refuses to name two lines drawn alike, since a direct
# label names its series by colour.
# Up to four series the colours identify them on their own; past four,
# colour identifies less well and the direct labels carry the
# identification. Tol's grey is excluded because grey is the furniture
# channel here. Projects define their own semantic maps (which entity gets
# which colour) on top of these; the package owns only the colours and the
# fixed order.
PALETTE = ['#0077BB', '#CC3311', '#009988', '#EE7733',
           '#33BBEE', '#EE3377', '#000000']

# ggplot's theme base size. Titles and axis labels sit at the base and every
# other piece of text half a point below (see setup); matplotlib's own 10pt
# default reads small in a paper column or on a projected slide.
BASE_SIZE = 11.0

# Whether companions hold their figure's digest: the choice the last `setup`
# made, which `save` follows unless told otherwise.
_digest_on = True


class _Drawn(list):
    """The artists a helper drew, in a list that a notebook displays as
    nothing.

    IPython calls `_ipython_display_` in place of showing the repr, so a
    helper call ending a captioned notebook cell produces no output and
    cannot split the caption. Everywhere else it is an ordinary list.
    """

    def _ipython_display_(self):
        pass


def _merged(defaults, kw, cls):
    """A helper's `defaults` with the caller's keywords `kw` over them.

    Both are put under matplotlib's full property names for `cls` first, so
    an alias the caller passes (`c`, `lw`, `va`) overrides a default given
    by its full name or by another alias.
    """
    normalize = mpl.cbook.normalize_kwargs
    return {**normalize(defaults, cls), **normalize(kw, cls)}


def _text_size():
    """The running text size (ticks, labels, annotations), from the live
    rcParams, so helper defaults track whatever `setup(base=...)` set."""
    size = mpl.rcParams['xtick.labelsize']
    try:
        return float(size)
    except (TypeError, ValueError):
        raise RuntimeError('figtools helpers need setup() to have run '
                           f'(tick label size is {size!r})') from None


def _axis_data(axis):
    """Every value plotted against `axis`, artist by artist.

    Only artists drawn in data coordinates count. The rules from
    `axhline`/`axvline` are drawn in a blended transform (see `_data_lines`)
    and shaded bands are patches, so furniture at 2020.5 is not evidence
    that the axis carries halves. Lines and collections are what this reads;
    an axes built from anything else (bars, histograms) returns nothing and
    is left alone.
    """
    ax = axis.axes
    i = 0 if axis.axis_name == 'x' else 1
    out = []
    for ln in ax.lines:
        if ln.get_transform() is ax.transData:
            out.append(ln.get_xdata(orig=False) if i == 0
                       else ln.get_ydata(orig=False))
    for coll in ax.collections:
        if coll.get_offset_transform() is ax.transData:
            off = np.ma.getdata(coll.get_offsets())
            if np.ndim(off) == 2 and len(off):
                out.append(off[:, i])
        if coll.get_transform() is ax.transData:
            out += [p.vertices[:, i] for p in coll.get_paths() if len(p.vertices)]
    return out


def _all_whole(arrays):
    """True when every value in `arrays` is a whole number, and there is at
    least one to judge by."""
    seen = False
    for a in arrays:
        a = np.asarray(np.ma.getdata(a), float).ravel()
        a = a[np.isfinite(a)]
        if not a.size:
            continue
        if not np.array_equal(a, np.round(a)):
            return False
        seen = True
    return seen


class _WholeNumberLocator(mpl.ticker.AutoLocator):
    """Matplotlib's default tick locator, refusing fractional ticks on
    whole-number data.

    The default tick steps include 2.5, so a sixteen-year axis in a panel
    with room for seven ticks is labelled 2007.5, 2010.0, 2012.5: positions
    no observation can occupy. Which side of that a figure falls on is
    decided by how much margin the direct labels take, so one longer country
    name flips a panel into decimals. Where every value plotted against the
    axis is a whole number, so are its ticks: years, ages, counts, quintiles.

    The data are read only when the default ticks came out fractional, which
    is the rare case, so a figure that was never at risk pays nothing.
    """

    def tick_values(self, vmin, vmax):
        ticks = super().tick_values(vmin, vmax)
        if np.array_equal(ticks, np.round(ticks)):
            return ticks
        axis = getattr(self, 'axis', None)
        if axis is None or not _all_whole(_axis_data(axis)):
            return ticks
        self.set_params(integer=True)
        try:
            return super().tick_values(vmin, vmax)
        finally:
            self.set_params(integer=False)


class _LinearScale(mpl.scale.LinearScale):
    """The linear scale with `_WholeNumberLocator` for its default ticks.

    Registered under matplotlib's own name for the scale, which is what
    carries the rule to every axes a document draws, whether it came from
    `panels`, `plt.subplots` or a library plotting into an axes of its own,
    without anything having to ask for it. An axis given fixed ticks (a
    categorical axis) or a unit converter (dates) replaces the locator and
    is unaffected.
    """

    name = 'linear'

    # Matplotlib up to 3.10 hands every scale its axis on construction. From
    # 3.11 it reads the constructor's signature, leaves the axis out when the
    # constructor does not ask for it, and warns when it does (the argument
    # goes in 3.15), so the signature follows the installed version.
    if mpl.__version_info__[:2] >= (3, 11):
        def __init__(self):
            super().__init__()
    else:
        def __init__(self, axis):
            super().__init__(axis)

    def set_default_locators_and_formatters(self, axis):
        super().set_default_locators_and_formatters(axis)
        axis.set_major_locator(_WholeNumberLocator())


def _start_inline_backend():
    """In a notebook kernel, start matplotlib's inline backend if it is still
    pending, as it is until the first figure.

    Starting it applies the kernel's own rc settings and switches on
    interactive mode. `setup` has it done before the style is set, so that
    the style has the last word, and `style` before it opens its rc context,
    which would otherwise switch interactive mode off again on leaving, and
    the notebook would display no figure from then on. Does nothing in a
    script, in a shell with no kernel (terminal IPython, which keeps its
    window backend) or under a backend other than the inline one.
    """
    ipython = sys.modules.get('IPython')   # a running shell has imported it
    shell = ipython.get_ipython() if ipython is not None else None
    if getattr(shell, 'kernel', None) is None:
        return
    try:
        backend = mpl.get_backend(auto_select=False)
    except TypeError:   # matplotlib before 3.10
        backend = dict.__getitem__(mpl.rcParams, 'backend')
    # None: no backend chosen yet, which in a kernel means the inline one.
    if backend is not None and 'inline' not in str(backend):
        return
    from matplotlib_inline.backend_inline import configure_inline_support
    if getattr(configure_inline_support, 'current_backend', 'unset') != 'inline':
        shell.enable_matplotlib('inline')


def setup(base=BASE_SIZE, digest=True):
    """Apply the figure style. Call once per document.

    `base` is the one typographic parameter. Titles and axis labels are set
    at `base`; ticks, line labels, key entries and annotations all sit half
    a point below it, resolved from the live rcParams by every helper, so
    the two sizes move together and nothing can drift apart element by
    element. The one exception is the names `label_points` and
    `label_scatter` print at scatter points, two points below the running
    size, since many of them have to fit inside the panel. Scale a whole
    document (a slide deck, a poster) by changing `base`, never by touching
    individual elements.

    `digest` decides whether the companion `save` writes beside each figure
    holds the figure's digest, its plotted data (see `figtools.digest`). The
    digest holds the plotted values themselves, the observations of a
    scatter included, so pass `digest=False` for figures of confidential
    data; `save(..., digest=...)` decides for one figure's companion.

    The effects reach the whole process, not only the figures the calling
    code draws: the rcParams change globally; matplotlib's linear scale is
    replaced by one that refuses fractional ticks on whole-number data (see
    `_WholeNumberLocator`), and every axes any library creates afterwards
    gets it; and every figure pyplot creates has the place in the code that
    created it noted, through matplotlib's figure hooks, for the companion
    `save` writes. `style` applies the same inside a `with` block and undoes
    it on leaving.
    """
    global _digest_on
    if not isinstance(digest, bool):
        raise TypeError(f'setup: digest must be True or False, not {digest!r}')
    _digest_on = digest
    _start_inline_backend()
    # Whole-number ticks on whole-number data (see `_WholeNumberLocator`).
    # There is no rcParam for the default locator, so the rule travels on
    # the scale every axes is created with.
    mpl.scale.register_scale(_LinearScale)
    text = base - 0.5
    plt.rcParams.update({
        # Sizing. 110 dpi renders crisply in the HTML documents without
        # inflating them; savefig is higher for anything pulled into a paper.
        # A plain `savefig` crops to the drawn content, so text running past
        # the figure's edge is kept, since nothing checks for it there;
        # `save` checks and writes the exact size instead.
        'figure.dpi': 110,
        'savefig.dpi': 200,
        'savefig.bbox': 'tight',

        # Layout. Constrained: the direct labels hang beyond the panel, and
        # the layout engine measures the margin they need and shrinks the
        # axes to fit, so a figure leaves at its target width with every
        # label inside it (without an engine they would run off the figure).
        # It re-runs on every draw, so `save` re-solving at another size
        # still fits. A `tight_layout()` call on such a figure warns and
        # switches the engine off: drop the call instead.
        'figure.constrained_layout.use': True,

        # Type. One family, two sizes: the reader should not have to decode
        # a typographic hierarchy on top of the data.
        'font.size': base,
        'axes.titlesize': base,
        'axes.labelsize': base,
        'xtick.labelsize': text,
        'ytick.labelsize': text,
        'legend.fontsize': text,
        # Titles sit flush left, where reading starts, rather than centred
        # over the data.
        'axes.titlelocation': 'left',
        'axes.titlepad': 6.0,

        # Frame. None: the grid and the floating tick labels carry every
        # reference the reader needs, so spines are frame ink. The edge
        # colour stays set for the figure that turns a spine back on.
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': False,
        'axes.spines.bottom': False,
        'axes.edgecolor': GREY['rule'],
        'axes.linewidth': 0.8,
        'axes.labelcolor': 'black',

        # Grid. Horizontal only by default (these are time series, read
        # against the vertical scale); `grid_axis` flips it for ranked
        # horizontal bars and dot plots.
        'axes.grid': True,
        'axes.grid.axis': 'y',
        'axes.axisbelow': True,
        'grid.color': GREY['grid'],
        'grid.linewidth': 0.6,
        'grid.alpha': 1.0,

        # Ticks. No marks, only labels: with no spine to hang from, marks
        # would float. Colour stays set for the figure that turns them
        # back on.
        'xtick.color': GREY['rule'],
        'ytick.color': GREY['rule'],
        'xtick.labelcolor': 'black',
        'ytick.labelcolor': 'black',
        'xtick.major.size': 0.0,
        'ytick.major.size': 0.0,
        'xtick.minor.size': 0.0,
        'ytick.minor.size': 0.0,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,

        # Data ink.
        'lines.linewidth': 1.8,
        'lines.solid_capstyle': 'round',
        'patch.linewidth': 0,
        'axes.prop_cycle': mpl.cycler(color=PALETTE),

        # Legends, for the rare figure that still needs one, where neither
        # direct labels nor `key` suit.
        'legend.frameon': False,
        'legend.handlelength': 1.4,
        'legend.borderaxespad': 0.2,

        # Where each figure is created, for its companion's `created:` line
        # (`_note_creation`). Once, however often `setup` runs, and in a new
        # list: `rc_context` keeps a shallow copy, so an entry appended in
        # place would outlive `style`.
        'figure.hooks': [*(h for h in mpl.rcParams['figure.hooks'] if h != _CREATION_HOOK),
                         _CREATION_HOOK],
    })


@contextlib.contextmanager
def style(base=BASE_SIZE, digest=True):
    """Apply `setup` for the length of a `with` block, then undo it.

    For code that shares a process with other plotting. On leaving the
    block the rcParams are as they were on entering it, the linear scale is
    the one registered then (matplotlib's own unless `setup` had run), and
    `save` follows the digest choice made then. Draw and save the figures
    inside the block: settings read only when a figure is saved, such as the
    resolution of saved images, revert on leaving.
    """
    global _digest_on
    # matplotlib has no public way to read which class a scale name maps to,
    # and re-registering that class is the only way to put it back.
    scale = mpl.scale._scale_mapping['linear']
    choice = _digest_on
    _start_inline_backend()   # before the rc context, which would undo it
    try:
        with mpl.rc_context():
            setup(base, digest)
            yield
    finally:
        # The digest first: should putting the scale back raise, the choice
        # `save` follows is already as it was.
        _digest_on = choice
        # From matplotlib 3.11, registering a scale whose constructor takes
        # the axis, as matplotlib's own linear scale still does, emits a
        # PendingDeprecationWarning addressed to the scale's author; under
        # `-W error` it would turn leaving the block into a crash. Registering
        # rather than writing the class back into matplotlib's table also
        # restores the record of whether the constructor wants the axis,
        # without which new axes could not build the scale.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore', category=PendingDeprecationWarning,
                message=r".*uses an 'axis' parameter")
            mpl.scale.register_scale(scale)


def grid_axis(ax, axis):
    """Draw the grid on `axis` only ('x', 'y' or 'both')."""
    if axis not in ('x', 'y', 'both'):
        raise ValueError(f"grid_axis: axis must be 'x', 'y' or 'both', "
                         f'not {axis!r}')
    ax.grid(False)
    ax.grid(True, axis=axis, color=GREY['grid'], linewidth=0.6, alpha=1.0)
    ax.set_axisbelow(True)


def _plotted_lines(ax):
    """Data lines on `ax`: those given a label, in draw order.

    Reference lines from `axhline`/`axvline` and helper artists carry no
    label (matplotlib prefixes theirs with '_'), so labelling by opting in is
    what separates data from furniture.
    """
    return [ln for ln in ax.get_lines()
            if ln.get_label() and not ln.get_label().startswith('_')]


def _data_lines(ax):
    """Every line drawn in data space, whether or not it carries a label.

    What a label must not sit on is any plotted line, and a single-series
    panel never labels its line: there is nothing to tell it apart from. The
    rules from `axhline`/`axvline` are drawn in a blended transform instead,
    which is what separates data from furniture here.
    """
    return [ln for ln in ax.get_lines()
            if ln.get_transform() is ax.transData and len(ln.get_xdata()) > 1
            and not getattr(ln, '_figtools_refcurve', False)]


def _settled_texts(ax):
    """The texts on `ax` that a label being placed keeps clear of: all but
    the names `label_lines_inside` wrote.

    Those have the whole length of their line to choose from, where a rule's
    label, an area's name or a margin label has a few spots, so they are the
    ones that give way: they dodge every other text, and no other text
    dodges them. Were both to dodge, the two would chase each other from
    one draw to the next.
    """
    return [t for t in ax.texts if not getattr(t, '_figtools_beside', False)]


def refcurve(ax, x: ArrayLike, y: ArrayLike, lw=1.0, **kw):
    """Draw a background reference curve: a fit, a 45-degree line, a bound.

    Grey and behind the series, because it summarises or frames the data
    rather than being one of the series, and marked as furniture so the
    labelling machinery does not treat it as a line to dodge. A label may sit
    across it; that is what makes it a reference curve and not a series.
    Keywords pass to `ax.plot` and override the defaults.

    Returns the curve, in a one-element list.
    """
    ln, = ax.plot(x, y, **_merged({'color': GREY['rule'], 'linewidth': lw,
                                   'zorder': 1}, kw, mpl.lines.Line2D))
    ln._figtools_refcurve = True
    return _Drawn([ln])


def _spread(ys, gap, lo=0.0, hi=1.0):
    """Separate labels stacked too close, moving each as little as possible.

    Returns positions in the input order that keep the vertical order of the
    series, sit at least `gap` apart, and stay inside [lo, hi]. A label with
    clear space around it does not move at all: the crowded runs are found
    by pooling adjacent violators (isotonic regression on the slack
    y - k*gap), and each run spreads centred on its own members. The
    alternative, pushing collisions apart and re-centring the whole block,
    would drag every label in the margin off its line whenever a cluster
    anywhere in the panel needed spreading, sprouting leaders on labels
    whose own space is not contested.
    """
    ys = list(ys)
    if len(ys) == 1:
        return [min(hi, max(lo, ys[0]))]
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    # Fall back to an even split when the labels cannot all fit at `gap`.
    gap = min(gap, (hi - lo) / (len(ys) - 1))
    z = [ys[i] - k * gap for k, i in enumerate(order)]
    blocks = []   # [sum, count] per run, fitted means kept increasing
    for v in z:
        blocks.append([v, 1])
        while (len(blocks) > 1 and blocks[-2][0] / blocks[-2][1]
               >= blocks[-1][0] / blocks[-1][1]):
            s, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += n
    fit = [s / n for s, n in blocks for _ in range(n)]
    out = [f + k * gap for k, f in enumerate(fit)]
    # Slide back inside the panel from each end; the gap cap above means the
    # ladder fits, so neither pass can undo the other.
    out[0] = max(out[0], lo)
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + gap)
    out[-1] = min(out[-1], hi)
    for k in range(len(out) - 2, -1, -1):
        out[k] = min(out[k], out[k + 1] - gap)
    res = list(ys)
    for k, i in enumerate(order):
        res[i] = out[k]
    return res


def _to_axes(ax, pts):
    """Data coordinates -> axes fraction, honouring log and inverted scales."""
    pts = np.atleast_2d(np.asarray(pts, float))
    return ax.transAxes.inverted().transform(ax.transData.transform(pts))


def _plotted(ax, xy):
    """A point given in data units (numbers, category names, dates) as the
    numbers it is plotted at."""
    x, y = xy
    return (float(np.ravel(ax.convert_xunits(x))[0]),
            float(np.ravel(ax.convert_yunits(y))[0]))


def _to_data(ax, pts):
    """Axes fraction -> data coordinates."""
    pts = np.atleast_2d(np.asarray(pts, float))
    return ax.transData.inverted().transform(ax.transAxes.transform(pts))


def _curve(ax, line, step=0.004):
    """A line's path in axes fraction, resampled fine enough to test against.

    Testing a label box against the plotted points alone would miss a steep
    segment that crosses the box between two observations, which is exactly
    where a line and a label are most likely to collide. The points are
    read where they are plotted, so a line against category names or dates
    is measured at its positions on the axis, not at the names or dates.
    """
    xd = np.asarray(line.get_xdata(orig=False), float)
    yd = np.asarray(line.get_ydata(orig=False), float)
    ok = np.isfinite(xd) & np.isfinite(yd)
    if not ok.any():
        return np.empty((0, 2))
    pts = _to_axes(ax, np.column_stack([xd[ok], yd[ok]]))
    pts = pts[np.isfinite(pts).all(axis=1)]
    # A marker-only series (a scatter drawn through `plot`, or dotted
    # observations) occupies its markers and nothing between them. Joining
    # them up would invent segments that were never drawn and push labels
    # away from space that is in fact empty.
    if line.get_linestyle() in ('None', ' ', '') or not line.get_linewidth():
        return pts
    return _densify(pts, step)


def _densify(pts, step=0.004):
    """Resample a polyline (axes fraction) finely enough to test against:
    each segment cut into the fewest equal parts no longer than `step`.

    Computed for all segments at once. The fractions along a segment are
    those `np.linspace(0, 1, n + 1)` gives, k times 1/n with the last one
    exactly 1, so the points are the same to the bit as a segment-by-segment
    loop would give, and placements built on them do not move.
    """
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return pts
    d = np.diff(pts, axis=0)
    n = np.maximum(1, np.ceil(np.hypot(d[:, 0], d[:, 1]) / step).astype(int))
    seg = np.repeat(np.arange(len(d)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1
    t = k * (1.0 / n)[seg]
    t[k == n[seg]] = 1.0
    return np.vstack([pts[:1], pts[:-1][seg] + t[:, None] * d[seg]])


def _collection_curves(ax):
    """Strokes drawn as collections, in axes fraction: dot-plot stems and
    dumbbell connectors (`hlines`), pointrange intervals (`vlines`), contour
    lines (`contour`). They are data ink like any plotted line, but they
    live in `ax.collections`, which the Line2D-based obstacle tests do not
    see."""
    out = []
    inv = ax.transAxes.inverted()
    for coll in ax.collections:
        if isinstance(coll, mpl.contour.ContourSet):
            # One path per level, each holding the level's separate pieces.
            if coll.filled or not coll.get_visible():
                continue
            tr = coll.get_transform()
            for path in coll.get_paths():
                for piece in tr.transform_path(path).to_polygons(closed_only=False):
                    pts = inv.transform(piece)
                    pts = pts[np.isfinite(pts).all(axis=1)]
                    if len(pts) >= 2:
                        out.append(_densify(pts))
            continue
        if not isinstance(coll, mpl.collections.LineCollection):
            continue
        for seg in coll.get_segments():
            pts = _to_axes(ax, np.asarray(seg, float))
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) >= 2:
                out.append(_densify(pts))
    return out


def _rule_curves(ax):
    """Reference rules (`axhline`/`axvline`) as paths in axes fraction.

    Rules are furniture a short direct label may sit across, so the label
    placements ignore them; a key block parked across one reads as clutter,
    so the key's corner search does not."""
    inv = ax.transAxes.inverted()
    out = []
    for ln in ax.get_lines():
        if ln.get_transform() is ax.transData:
            continue
        xy = np.column_stack([np.asarray(ln.get_xdata(orig=False), float),
                              np.asarray(ln.get_ydata(orig=False), float)])
        if len(xy) < 2:
            continue
        pts = inv.transform(ln.get_transform().transform(xy))
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) >= 2:
            out.append(_densify(pts))
    return out


def _pad_box(box, pad):
    return Bbox.from_extents(box.x0 - pad, box.y0 - pad,
                             box.x1 + pad, box.y1 + pad)


def _name(artist):
    """An artist's label as the figure's reader would know it; 'unlabelled'
    for matplotlib's own '_'-prefixed ones."""
    lab = str(artist.get_label() or '')
    return 'unlabelled' if not lab or lab.startswith('_') else lab


def _markers(ax):
    """Scatter markers at their drawn size, one entry per scatter: (name,
    whether the axes clip it, centres (N, 2), boxes (N, 4) as x0, y0, x1,
    y1), all in axes fraction.

    Scatters and dot plots draw their data as a collection rather than a
    line, so testing lines alone would let a label land on a point. A
    marker's size is its area in points squared, and its path is drawn at
    the square root of that in points, so a large dot is measured large.
    """
    ap = ax.get_window_extent()
    unit = ax.figure.dpi / 72
    out = []
    for coll in ax.collections:
        if not isinstance(coll, mpl.collections.PathCollection) \
                or not coll.get_visible():
            continue
        off = np.asarray(coll.get_offsets(), float)
        if off.size == 0:
            continue
        k = np.arange(len(off))
        px = coll.get_offset_transform().transform(off)
        ext = np.array([p.get_extents().extents for p in coll.get_paths()])
        ext = ext[k % len(ext)]
        sizes = np.asarray(coll.get_sizes(), float)
        # With no sizes the paths are drawn as they are, in pixels.
        scale = (np.sqrt(sizes[k % len(sizes)]) * unit if len(sizes)
                 else np.ones(len(off)))[:, None]
        box = np.column_stack([px, px]) + ext * scale
        ok = np.isfinite(box).all(axis=1)
        origin = np.array([ap.x0, ap.y0, ap.x0, ap.y0])
        span = np.array([ap.width, ap.height, ap.width, ap.height])
        out.append((_name(coll), coll.get_clip_on(),
                    (px[ok] - origin[:2]) / span[:2],
                    (box[ok] - origin) / span))
    return out


def _marker_boxes(ax, size=3.0):
    """Boxes around plotted markers, in axes fraction, at their drawn size
    and reaching at least `size` points from each centre, for placement to
    dodge. The floor keeps small markers from being passed too closely;
    the drawn size keeps a large dot from being passed at all, which
    `collisions` would refuse."""
    ap = ax.get_window_extent()
    ux = size * ax.figure.dpi / 72 / ap.width
    uy = size * ax.figure.dpi / 72 / ap.height
    return [Bbox.from_extents(min(x0, cx - ux), min(y0, cy - uy),
                              max(x1, cx + ux), max(y1, cy + uy))
            for _, _, centres, boxes in _markers(ax)
            for (cx, cy), (x0, y0, x1, y1) in zip(centres, boxes)]


def _is_span(artist, ax):
    """Is the artist a shaded span (`shade`, `axvspan`, `axhspan`)? Spans
    are drawn in the axis-blended transforms, data along one axis and the
    full panel along the other."""
    tr = mpl.artist.Artist.get_transform(artist)
    return (tr is ax.get_xaxis_transform(which='grid')
            or tr is ax.get_yaxis_transform(which='grid'))


def _shapes(ax, arrows=True):
    """Filled shapes on `ax`, each as (name, whether the axes clip it,
    outline in axes fraction): patches (bars, arrows, rectangles, polygons)
    and polygon collections (`fill_between`, `band`). Without `arrows`,
    only what fills the panel with data: an arrow may come from another.

    The outline is the drawn path, so a diagonal arrow occupies its shaft
    and head and not the empty corners of its bounding box. Shaded spans
    are furniture a label may sit across, as rules are, and are left out;
    so is a collection repeating one shape at many offsets (`hexbin`), a
    grid of cells rather than a shape, and so are the layers of filled
    contours (`_contour_layers`).
    """
    inv = ax.transAxes.inverted()
    out = []
    for pa in ax.patches:
        if (pa.get_visible() and not _is_span(pa, ax)
                and (arrows or not isinstance(pa, mpl.patches.FancyArrowPatch))):
            path = pa.get_transform().transform_path(pa.get_path())
            out.append((_name(pa) if _name(pa) != 'unlabelled'
                        else type(pa).__name__, pa.get_clip_on(),
                        inv.transform_path(path)))
    for coll in ax.collections:
        if isinstance(coll, mpl.contour.ContourSet):
            continue
        if (not coll.get_visible() or len(coll.get_offsets()) > 1
                or not isinstance(coll, (mpl.collections.PolyCollection,
                                         mpl.collections.PatchCollection))):
            continue
        name = (_name(coll) if _name(coll) != 'unlabelled'
                else type(coll).__name__)
        tr = coll.get_transform()
        out += [(name, coll.get_clip_on(),
                 inv.transform_path(tr.transform_path(p)))
                for p in coll.get_paths()]
    return out


def _contour_layers(ax):
    """The layers of the filled contours on `ax` (`contourf`), each as a
    shape in `_shapes`' form.

    They are shapes only to an area's name (`label_area`), which belongs
    inside its own layer. To every other label a filled contour map is a
    field of colour, as heatmap cells are: on a continuous surface its
    layer edges run everywhere, so a key, a rule's label or a contour
    line's number could not sit anywhere at all.
    """
    inv = ax.transAxes.inverted()
    out = []
    for coll in ax.collections:
        if isinstance(coll, mpl.contour.ContourSet) and coll.filled and coll.get_visible():
            tr = coll.get_transform()
            out += [(f'contour layer {i + 1}', coll.get_clip_on(),
                     inv.transform_path(tr.transform_path(p)))
                    for i, p in enumerate(coll.get_paths()) if len(p.vertices)]
    return out


def _meets(box, shape):
    """Does a box (axes fraction) cross a shape's edge or cover the whole
    shape? A box wholly inside a shape is text written on it, which is
    allowed. Where the axes clip a shape, only the part of the box inside
    the panel can meet it."""
    _, clipped, outline = shape
    if clipped:
        box = Bbox.intersection(box, Bbox.unit())
        if box is None:
            return False
    return outline.intersects_bbox(box, filled=False)


def _holds(shape, point, tol=0.004):
    """Does a shape hold `point` (axes fraction), inside it or on its edge?
    A label anchored there belongs to the shape: a value written on its
    bar, a direct label at its line's end inside that line's band."""
    return shape[2].intersects_bbox(
        Bbox.from_bounds(point[0] - tol, point[1] - tol, 2 * tol, 2 * tol),
        filled=True)


def _crosses(rect, curve):
    """Does a sampled path enter `rect`? Both in axes fraction."""
    return len(curve) > 0 and bool(
        ((curve[:, 0] >= rect.x0) & (curve[:, 0] <= rect.x1)
         & (curve[:, 1] >= rect.y0) & (curve[:, 1] <= rect.y1)).any())


def _hits(box, boxes, curves, pad=0.006, shapes=()):
    """Does `box` (axes fraction) touch another label or a marker, cross a
    data line, or cross the edge of a filled shape?"""
    r = _pad_box(box, pad)
    return (any(r.overlaps(b) for b in boxes)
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
    words = text.split(' ')
    if '\n' in text or '$' in text or len(words) == 1:
        return text
    fp = ann.get_fontproperties()

    def width(s):
        return renderer.get_text_width_height_descent(s, fp, ismath=False)[0]

    if width(text) <= cap:
        return text
    best = None
    for n in range(2, min(3, len(words)) + 1):
        for cuts in combinations(range(1, len(words)), n - 1):
            lines = [' '.join(words[a:b])
                     for a, b in pairwise((0, *cuts, len(words)))]
            widths = [width(s) for s in lines]
            key = (max(widths), max(widths) - min(widths))
            if best is None or key < best[0]:
                best = (key, lines)
        if best[0][0] <= cap:
            break
    return '\n'.join(best[1])


def _place(renderer, ax, anns, ends, fixed, gap, wrap, side='right', x=None):
    """Position every direct label on one `side` of `ax`, at the lines'
    `ends` or all at `x`; return whether anything moved.

    Two things have to be true of a finished label: it does not sit on another
    label, and it does not sit on a plotted line. Both are properties of the
    drawn figure, not of the data, so this runs at draw time (when the axes box
    has its final size, after the layout engine has run) and recomputes from
    the anchors each pass, which makes it idempotent and safe to re-run on any
    later draw.
    """
    moved = _end_panel(ax, side)
    # The gap between a line's end and its label is a share of the panel on
    # screen, so where the label stands in the data follows the limits.
    out = 1 if side == 'right' else -1
    for ann, (xe, _) in zip(anns, ends):
        start = _x_frac(ax, xe if x is None else x) + out * _LABEL_GAP
        px, py = ann.get_position()
        if abs(_x_frac(ax, px) - start) > 1e-6:
            ann.set_position((_x_at(ax, start), py))
            moved = True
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
    inv = ax.transAxes.inverted()
    boxes = [_box(a, renderer, inv) for a in anns]
    heights = [b.height for b in boxes]

    anchors = _to_axes(ax, ends)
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
    # the same holds of the series' starts.
    if side == 'right':
        xmax = max(xf)
        at_edge = [i for i, v in enumerate(xf) if v >= xmax - 0.1]
    else:
        xmin = min(xf)
        at_edge = [i for i, v in enumerate(xf) if v <= xmin + 0.1]

    # The separation that actually clears is the height of the labels
    # themselves, which is measurable; `gap` only raises that floor. Deriving
    # it beats hand-tuning per figure, and is the only way two-line labels get
    # the room they need without starving single-line ones.
    tall = max(heights[i] for i in at_edge)
    inset = tall / 2 + 0.012
    # The separation must cover what the ladder's floor below demands (a
    # label height plus the collision pad), or the spread's own rungs trip
    # the floor and every label bumps a full dodge step, double-spacing the
    # ladder: 1.15*tall covers it at text sizes near the default,
    # tall + 0.007 keeps it covered at small ones.
    spread = _spread([want[i] for i in at_edge],
                     max(gap or 0.0, tall * 1.15, tall + 0.007),
                     lo=inset, hi=1 - inset)
    for i, f in zip(at_edge, spread):
        want[i] = f

    curves = [_curve(ax, ln) for ln in _data_lines(ax)] + _collection_curves(ax)
    blocked = ([_box(t, renderer, inv) for t in fixed if t.get_visible()]
               + _marker_boxes(ax))

    def rect(i, y):
        return Bbox.from_bounds(pos[i][0] + off[i][0], y + off[i][1],
                                boxes[i].width, heights[i])

    shapes = _shapes(ax)

    def obstacles(i):
        # The label's own line runs right up to the anchor it is placed
        # against, so that stretch is not something to dodge.
        a = anchors[i]
        return [c[np.hypot(c[:, 0] - a[0], c[:, 1] - a[1]) > 0.025]
                for c in curves]

    def walls(i):
        # Nor is a shape holding the line's end, such as the line's band.
        return [s for s in shapes if not _holds(s, anchors[i])]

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
        step = max(heights[i] * 1.05, 0.028)
        offsets = [0.0] + [s * k * step for k in range(1, 13) for s in (1, -1)]
        near, own = obstacles(i), walls(i)
        lo = max(floor, 0.005)
        final[i] = max(want[i], lo + heights[i] / 2)
        for dy in offsets:
            y = want[i] + dy
            if y - heights[i] / 2 < lo or y + heights[i] / 2 > 0.995:
                continue
            if not _hits(rect(i, y), blocked, near, shapes=own):
                final[i] = y
                break
        blocked.append(rect(i, final[i]))
        floor = final[i] + heights[i] / 2 + 0.006
    for i in range(len(anns)):
        if i in at_edge:
            continue
        step = max(heights[i] * 1.05, 0.028)
        offsets = [0.0] + [s * k * step for k in range(1, 13) for s in (1, -1)]
        near, own = obstacles(i), walls(i)
        for dy in offsets:
            y = want[i] + dy
            if y - heights[i] / 2 < 0.005 or y + heights[i] / 2 > 0.995:
                continue
            if not _hits(rect(i, y), blocked, near, shapes=own):
                final[i] = y
                break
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
        show = abs(final[i] - anchors[i][1]) > 1.5 * heights[i]
        if show != ann.arrow_patch.get_visible():
            moved = True
        ann.arrow_patch.set_visible(show)
    return moved or rewrapped


# Figures `save` is writing, whose labels stay where they are (`_on_draw`).
# Kept beside the figures, off them, so the fingerprint never sees it.
_writing = weakref.WeakSet()


def _on_draw(event):
    """Re-run every deferred placement on this figure.

    Placement depends on the size of the axes box, which is not settled until
    the figure is drawn: the layout engine sizes it at draw time, after the
    labels have been added and with room for them. Each job recomputes from
    its anchors, so running again is free when nothing has changed and
    self-correcting when something has.

    While `save` writes a figure's files nothing is placed: the files show
    the labels where the check just passed them. Text measures a little
    differently at a file's resolution, or in the PDF's renderer, and that
    little can break a label on another line and send the labels around it
    somewhere the check never saw.
    """
    fig = event.canvas.figure
    depth = getattr(fig, '_figtools_depth', 0)
    jobs = getattr(fig, '_figtools_jobs', None)
    if not jobs or depth >= 3 or fig in _writing:
        return
    global _reached
    outer, _reached = _reached, {}
    fig._figtools_depth = depth + 1
    try:
        # The list is deliberate: `any` over a generator would stop at the
        # first job that moved something, leaving the rest unplaced.
        moved = [job(event.renderer) for job in jobs]
        if any(moved):
            fig.canvas.draw()
    finally:
        fig._figtools_depth, _reached = depth, outer
    if depth == 0 and fig not in _quiet:
        _warn_astray(fig)


def _whole_figure(ax):
    """The figure an axes is in, not the subfigure."""
    return ax.figure.figure


def _defer(ax, job):
    """Run `job(renderer)` on every draw, and once now if we can.

    The job is kept on the whole figure, which is what is drawn: the axes may
    be in one of its subfigures. Asking for the limits has matplotlib apply an
    autoscale it has pending, without which the job would measure the panel
    as it was before the last series was plotted."""
    fig = _whole_figure(ax)
    ax.get_xlim(), ax.get_ylim()
    if not hasattr(fig, '_figtools_jobs'):
        fig._figtools_jobs = []
        fig.canvas.mpl_connect('draw_event', _on_draw)
    fig._figtools_jobs.append(job)
    # Place immediately as well, so positions are readable (and testable)
    # straight away rather than only once the figure has been drawn.
    r = _renderer(fig)
    if r is not None:
        job(r)


def _renderer(fig):
    try:
        return fig.canvas.get_renderer()
    except AttributeError:
        return None


# How far past the last point the panel ends, as a fraction of the data's
# x-span: enough to hold an end marker or a round line cap, which the panel
# edge would otherwise cut through the middle. A label starts `_LABEL_GAP` of
# the panel width past its line end, which puts a margin label just beyond
# the panel edge and an early-ending one just past where its line stops.
# Both are distances on screen (see `_x_frac`), so a log axis gets the same
# pad and gap as a linear one.
_END_PAD = 0.012
_LABEL_GAP = 0.018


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


def _may_move(ax, axis):
    """May a helper move the limits of `axis` ('x' or 'y')?

    Only while matplotlib still autoscales it, or while the limits there are
    ones a helper fixed (`dotplot`), which a later draw re-solves. A limit
    the code set by hand is the figure's decision, a common scale across
    figures for one, and no helper moves it.
    """
    auto = ax.get_autoscalex_on() if axis == 'x' else ax.get_autoscaley_on()
    now = ax.get_xlim() if axis == 'x' else ax.get_ylim()
    limits, fixed = getattr(ax, f'_figtools_{axis}lim', (None, False))
    return auto or (fixed and tuple(now) == limits)


def _stretched(ax):
    """Whether matplotlib widens the limits at each draw to keep an equal
    aspect, as after `ax.axis('equal')`."""
    return ax.get_aspect() != 'auto' and ax.get_adjustable() == 'datalim'


def _set_lim(ax, axis, lo, hi, auto=None):
    """Set the limits of `axis` as a helper, recording them on every axes
    sharing it, so `_may_move` can tell them from limits set by hand.

    The axis goes on autoscaling if it was (`auto` None), so a series drawn
    afterwards, here or in a panel sharing the axis, rescales it rather than
    being cut off. Whatever a helper needs of the limits it therefore asks
    for again at each draw; one that sets them once and for all passes
    `auto` False. So does every one where an equal aspect sets the limits
    in turn (`_stretched`), which would take the room made at one end from
    both, at each draw."""
    if _stretched(ax):
        auto = False
    if axis == 'x':
        ax.set_xlim(lo, hi, auto=auto)
    else:
        ax.set_ylim(lo, hi, auto=auto)
    shared = (ax.get_shared_x_axes() if axis == 'x'
              else ax.get_shared_y_axes()).get_siblings(ax)
    for a in shared:
        fixed = not (a.get_autoscalex_on() if axis == 'x' else a.get_autoscaley_on())
        setattr(a, f'_figtools_{axis}lim',
                (tuple(a.get_xlim() if axis == 'x' else a.get_ylim()), fixed))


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


def _in_data(transform, ax):
    """Whether an artist is drawn in the units of the data along both axes.
    A rule, a span or a stroke across the panel is so along one, or none."""
    return all(transform.contains_branch_seperately(ax.transData))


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


# What `_x_reach` found on each axes, kept while the jobs of one draw run: in a
# grid of panels sharing an axis, every labelled one asks about them all.
_reached = None


def _x_reach(ax):
    """The x values the data on `ax` reach, as plotted: the two ends of each
    line, scatter, band, bar, stroke and image, labelled or not, background
    curves included; and, apart, those of the labelled lines alone. Rules,
    shaded spans, strokes across the panel and arrows mark places on it
    rather than fill it with data, and are left out."""
    if _reached is not None and ax in _reached:
        return _reached[ax]
    out, named, labelled = [], [], _plotted_lines(ax)
    for ln in ax.get_lines():
        ends = _ends(ax, _line_x(ax, ln)) if ln.get_visible() else []
        out += ends
        named += ends if ln in labelled else []
    for coll in ax.collections:
        if not coll.get_visible():
            continue
        if _in_data(coll.get_offset_transform(), ax):   # markers, arrows
            at = np.ma.filled(np.ma.asarray(coll.get_offsets(), float), np.nan)
            out += _ends(ax, at[np.isfinite(at).all(axis=1), 0])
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
    found = _ends(ax, out), _ends(ax, named)
    if _reached is not None:
        _reached[ax] = found
    return found


def _end_panel(ax, side):
    """End the panel a hair past the data, or begin it a hair before them on
    the left `side`, unless the x-limit was set by hand; return whether the
    limit moved.

    Matplotlib's autoscale pads the data by 5% on each side, and a label hung
    past the last point would straddle that strip: gridlines under its first
    letters, the rest in the margin. So while the x-axis is still autoscaling
    the right-hand limit as drawn (the smaller value on an inverted axis)
    moves to the data end plus `_END_PAD` of the labelled lines' span,
    measured on screen, and the grid stops with the data. The data are
    everything plotted (`_x_reach`), so a scatter or an unlabelled line that
    runs past the labelled ones is not cut off with them. A limit set by
    hand is the figure's own decision (a horizon drawn past the data) and
    stays, and so do limits that an equal aspect stretches past the data and
    ends held by ticks the author chose (`_hold_ticks`). Shared x-axes are
    treated as one: every panel ends where the data of the longest do. The
    left side is the mirror image.

    Run at every draw, since the axis goes on autoscaling: what is plotted
    after the labels moves the end, and brings the padding back with it.
    """
    if _stretched(ax) or not _may_move(ax, 'x') or _widened_by_hand(ax):
        return False
    along = partial(_x_frac, ax)
    found = [_x_reach(a) for a in ax.get_shared_x_axes().get_siblings(ax)]
    reach, named = ([x for f in found for x in f[k]] for k in (0, 1))
    if not named:   # the lines were hidden or taken off after being labelled
        return False
    if side == 'right':
        end, out = max(reach, key=along), 1
        span = along(end) - along(min(named, key=along))
    else:
        end, out = min(reach, key=along), -1
        span = along(max(named, key=along)) - along(end)
    left, right = ax.get_xlim()
    edges = {'left': left, 'right': right, side: _x_at(ax, along(end) + out * _END_PAD * span)}
    for which, farther in (('left', min), ('right', max)):
        held = ax._figtools_held[which]
        if held is not None:
            edges[which] = farther(edges[which], held, key=along)
    if abs(along(edges['left'])) < 1e-6 and abs(along(edges['right']) - 1) < 1e-6:
        return False
    _set_lim(ax, 'x', edges['left'], edges['right'])
    return True


def _left_axis_texts(ax):
    """What the y-axis writes in the left margin: its tick labels in view,
    its label and its offset text, those with something to show."""
    axis = ax.yaxis
    if not ax.axison or not axis.get_visible():
        return []
    axis.get_majorticklabels()   # matplotlib writes the ticks' texts on asking
    lo, hi = sorted(axis.get_view_interval())
    texts = [tick.label1 for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]
             if tick.get_visible() and lo <= tick.get_loc() <= hi]
    if axis.get_label_position() == 'left':
        texts.append(axis.label)
    if axis.get_offset_text().get_ha() == 'left':
        texts.append(axis.get_offset_text())
    return [t for t in texts if t.get_visible() and t.get_text().strip()]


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


def _refuse_alike(lines, helper):
    """Raise ValueError when two of `lines` are drawn alike, since a name in
    a line's colour could then mean either; `helper` is who asks."""
    drawn = {}
    for ln in lines:
        look = _look(ln)
        if look in drawn:
            raise ValueError(
                f'{helper}: series {drawn[look].get_label()!r} and '
                f'{ln.get_label()!r} are drawn alike ({look[0]}, line style '
                f'{look[1]!r}, marker {look[3]!r}), so their labels cannot '
                'tell them apart; pass colours explicitly when plotting them '
                '(or a line style or marker that differs)')
        drawn[look] = ln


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
    reserves the space the labels need (see `setup`). While the x-axis is
    still autoscaling the panel is ended a hair past the data, whatever they
    are drawn as (lines, points, bars, bands), since autoscale's own padding
    would leave the labels straddling the panel edge; limits set by hand are
    kept, and if they run past the data the labels sit inside the panel at
    their line ends. Panels sharing the x-axis end at the data of the longest.
    The gap between a line end and its label is a fixed share of the panel
    width on screen, on a log axis as on a linear one.

    Labels are spread apart by their own measured height and moved clear of
    anything they would otherwise sit on: another label, a reference-line or
    shaded-band annotation, or a plotted line. The margin labels always read
    top-to-bottom in the order the lines end, so the ladder itself carries
    the pairing; a label moved clearly off its own line (beyond one and a
    half times its height) gets a hairline leader back to it. A series whose
    end the axes limits clip off is an error: its anchor sits outside the
    panel, and the figure's limits are what need fixing.

    A label wider than `wrap` of the figure width would take that width from
    the panel, so it is broken at spaces into the fewest lines (up to three)
    that fit, cut as evenly as possible. The decision is made at every draw,
    so the paper and slide renders each get their own answer. A label broken
    by hand (with a newline in it) is kept as written; `wrap=None` turns
    this off.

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

    # Said before anything is drawn. Limits set by hand may leave the labels
    # room inside the panel, so there it is left for `collisions` to see.
    if side == 'left' and _may_move(ax, 'x'):
        taken = [' '.join(t.get_text().split()) for t in _left_axis_texts(ax)]
        if taken:
            shown = ', '.join(repr(t) for t in taken[:3]) + (', ...' if len(taken) > 3 else '')
            raise ValueError(
                f'label_lines: the y-axis writes in the left margin ({shown}), where '
                "side='left' puts its labels. Hide the tick labels, which values at "
                "the lines' starts replace, with ax.tick_params(labelleft=False), or "
                'with ax.set_yticks([]) to drop the grid too, and leave out '
                'ax.set_ylabel; or keep the axis and make room for the labels between '
                'it and the lines with ax.set_xlim(left=...)')

    _hold_ticks(ax, side)
    _end_panel(ax, side)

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
        if side == 'left':
            ann._figtools_left = True   # shares the y-axis's margin (`collisions`)
        # The text as given: wrapping is re-decided from it at every draw,
        # so a label wrapped at one size can go back to one line at another.
        ann._figtools_text = ann.get_text()
        anns.append(ann)

    _defer(ax, partial(_place, ax=ax, anns=anns, ends=ends, fixed=fixed, gap=gap,
                       wrap=wrap, side=side, x=x))
    return _Drawn(anns)


# Where a point label may sit, in order of preference: beside the point
# first, because a label level with its point is the easiest to pair up.
_SPOTS = [('left', 'center', 1.0, 0.0), ('right', 'center', -1.0, 0.0),
          ('left', 'bottom', 0.7, 0.7), ('left', 'top', 0.7, -0.7),
          ('right', 'bottom', -0.7, 0.7), ('right', 'top', -0.7, -0.7),
          ('center', 'bottom', 0.0, 1.0), ('center', 'top', 0.0, -1.0)]


def _place_points(renderer, ax, anns, pts, cloud, fixed, offset):
    """Find each point label a spot clear of the other labels, the points
    and the plotted lines."""
    inv = ax.transAxes.inverted()
    ap = ax.get_window_extent()
    # Offsets are given in points so they do not change with the data; the
    # geometry is done in axes fractions, so convert once.
    unit = ax.figure.dpi / 72
    ux, uy = unit / ap.width, unit / ap.height
    sizes = [_box(a, renderer, inv).size for a in anns]
    at = _to_axes(ax, pts)

    # A label must not cover a point either, its own or an unlabelled one,
    # nor a scatter's marker at its drawn size.
    marks = [Bbox.from_bounds(p[0] - 2.5 * ux, p[1] - 2.5 * uy,
                              5 * ux, 5 * uy)
             for p in _to_axes(ax, list(pts) + list(cloud))]
    marks += _marker_boxes(ax, 2.5)
    blocked = [_box(t, renderer, inv) for t in fixed if t.get_visible()]
    shapes = _shapes(ax)
    # Lines and strokes (dumbbell connectors, stems, intervals) are data ink
    # that `collisions` measures, so a label must not rest on one either.
    # The stretch next to the point is left out, as `collisions` leaves it
    # out, since a line through a point necessarily reaches it.
    curves = [_curve(ax, ln) for ln in _data_lines(ax)] + _collection_curves(ax)

    # Greedy placement gives whoever goes first the closest spot, so let the
    # points in a cluster choose before the isolated ones, which still have
    # somewhere to go afterwards.
    near = [sum(abs(p[0] - q[0]) < 0.12 and abs(p[1] - q[1]) < 0.12
                for q in at) for p in at]
    moved = False
    for i in sorted(range(len(anns)), key=lambda i: -near[i]):
        ann = anns[i]
        w, h = sizes[i]
        best = None
        # a shape holding the point (the bar or band it belongs to) is its own
        own = [s for s in shapes if not _holds(s, at[i])]
        near = [c[np.hypot(c[:, 0] - at[i][0], c[:, 1] - at[i][1]) > 0.025]
                for c in curves]
        for k in (1.0, 2.0, 3.4, 5.0, 7.0, 9.5, 12.0, 15.0):
            for ha, va, sx, sy in _SPOTS:
                dx, dy = sx * k * offset * ux, sy * k * offset * uy
                x0 = at[i][0] + dx - (w if ha == 'right' else
                                      w / 2 if ha == 'center' else 0)
                y0 = at[i][1] + dy - (h if va == 'top' else
                                      h / 2 if va == 'center' else 0)
                box = Bbox.from_bounds(x0, y0, w, h)
                if box.x0 < 0.002 or box.x1 > 0.998 or \
                        box.y0 < 0.002 or box.y1 > 0.998:
                    continue
                if not _hits(box, blocked + marks, near, pad=0.005, shapes=own):
                    best = (ha, va, sx * k * offset, sy * k * offset, k)
                    break
            if best:
                break
        if best is None:
            best = (*_SPOTS[0][:2], offset, 0.0, 1.0)
        ha, va, dx, dy, k = best
        if (ann.get_ha(), ann.get_va()) != (ha, va) or \
                tuple(np.round(ann.xyann, 3)) != (round(dx, 3), round(dy, 3)):
            moved = True
        ann.set_ha(ha)
        ann.set_va(va)
        ann.xyann = (dx, dy)
        # Once a label has been pushed away from its point, the pairing needs
        # saying; next to the point it is already obvious.
        ann.arrow_patch.set_visible(k > 1.0)
        blocked.append(Bbox.from_bounds(
            at[i][0] + dx * ux - (w if ha == 'right' else
                                  w / 2 if ha == 'center' else 0),
            at[i][1] + dy * uy - (h if va == 'top' else
                                  h / 2 if va == 'center' else 0), w, h))
    return moved


def label_points(ax, x: ArrayLike, y: ArrayLike, labels: ArrayLike,
                 fontsize=None, color='black', offset=5, avoid=()):
    """Label scattered points, each moved clear of the others.

    These labels default two points below the running text size, the one
    deliberate exception to the two-size scheme: many names have to fit
    inside the panel, and they annotate marks rather than carry them.

    A fixed offset per label works only until two points come close, and in a
    cluster the names overprint one another. This tries spots around each
    point at growing distance and takes the first clear of the other labels,
    of the points themselves and of the plotted lines and strokes (dumbbell
    connectors, dot-plot stems, intervals), adding a hairline leader once a
    label has been pushed far enough that which point it names stops being
    obvious.

    `color` is one colour for every label (anything matplotlib reads as a
    colour, an RGB tuple included) or a sequence of one per label. `avoid`
    takes the remaining (x, y) of a scatter when only some of its points are
    named, so a label does not land on an unlabelled one.

    Returns the labels.
    """
    fontsize = _text_size() - 2 if fontsize is None else fontsize
    x, y, labels = list(x), list(y), list(labels)
    if not (len(x) == len(y) == len(labels)):
        raise ValueError(f'label_points: {len(x)} x, {len(y)} y, '
                         f'{len(labels)} labels')
    colors = ([color] * len(labels) if mpl.colors.is_color_like(color)
              else list(color))
    if len(colors) != len(labels):
        raise ValueError(f'label_points: {len(colors)} colours for '
                         f'{len(labels)} labels')

    fixed = _settled_texts(ax)
    anns = []
    for xi, yi, text, c in zip(x, y, labels, colors):
        ann = ax.annotate(
            text, xy=(xi, yi), xytext=(offset, 0), textcoords='offset points',
            fontsize=fontsize, color=c, ha='left', va='center',
            annotation_clip=False,
            arrowprops={'arrowstyle': '-', 'color': GREY['rule'], 'lw': 0.5,
                        'alpha': 0.6, 'shrinkA': 0, 'shrinkB': 2},
        )
        ann.arrow_patch.set_visible(False)
        anns.append(ann)
    _defer(ax, partial(_place_points, ax=ax, anns=anns,
                       pts=[_plotted(ax, p) for p in zip(x, y)],
                       cloud=[_plotted(ax, p) for p in avoid], fixed=fixed, offset=offset))
    return _Drawn(anns)


_CORNERS = ['upper left', 'upper right', 'lower right', 'lower left']


def _corner(loc, w, h, lineheight, n):
    """Anchor and step for a key block of size (w, h) in the named corner."""
    ha, x0 = ('left', 0.03) if loc.endswith('left') else ('right', 0.97)
    if loc.startswith('upper'):
        va, y0 = 'top', 0.95
    else:
        va, y0 = 'bottom', 0.05 + lineheight * (n - 1)
    return ha, va, x0, y0, -lineheight


def _place_key(renderer, ax, anns, entries, lineheight, order, fixed):
    """Put a key block in the first corner the data leaves free."""
    inv = ax.transAxes.inverted()
    boxes = [_box(a, renderer, inv) for a in anns]
    if lineheight is None:
        # The step that clears is the entries' own measured height. A fixed
        # fraction of the panel overlaps as soon as the panel is small or
        # the type is big; measuring tracks both. The floor is what
        # `collisions` demands (its pad, with clearance): in a tall panel
        # the entries are small in axes fraction, and 15% of their height
        # alone leaves less than the pad between them.
        tall = max(b.height for b in boxes)
        lineheight = max(1.15 * tall, tall + 0.007)
    w = max(b.width for b in boxes)
    h = lineheight * (len(anns) - 1) + max(b.height for b in boxes)
    curves = ([_curve(ax, ln) for ln in _data_lines(ax)]
              + _collection_curves(ax) + _rule_curves(ax))
    others = ([_box(t, renderer, inv) for t in fixed if t.get_visible()]
              + _marker_boxes(ax))
    shapes = _shapes(ax)

    for loc in order:
        ha, va, x0, y0, step = _corner(loc, w, h, lineheight, len(anns))
        left = x0 if ha == 'left' else x0 - w
        top = y0 if va == 'top' else y0 + max(b.height for b in boxes)
        if not _hits(Bbox.from_bounds(left, top - h, w, h), others, curves,
                     shapes=shapes):
            break
    else:
        loc = order[0]
        ha, va, x0, y0, step = _corner(loc, w, h, lineheight, len(anns))

    moved = False
    for i, ann in enumerate(anns):
        want = (x0, y0 + i * step)
        if ann.xy != want or ann.get_ha() != ha or ann.get_va() != va:
            moved = True
        ann.xy = want
        ann.set_ha(ha)
        ann.set_va(va)
    return moved


def key(ax, entries, loc='auto', fontsize=None, lineheight=None):
    """Stack coloured labels in a corner, with no box and no swatches.

    The fallback where labels cannot sit at the line ends: in a grid of small
    multiples (name the series once, in the first panel) or where series
    finish on top of one another. Still better than a legend, because the
    colour of the word is the key, so there is nothing to look up.

    `entries` is a sequence of (text, colour) pairs. `loc` names a corner, or
    'auto' (the default) to use the first corner clear of the data: plotted
    lines, collection strokes (dot-plot stems, dumbbell connectors,
    pointrange intervals), markers, the edges of filled shapes (bars,
    arrows, bands), and reference rules, which a short direct label may sit
    across but a key block may not. The line step is
    measured from the drawn entries, so it tracks the font and panel size;
    `lineheight` (axes fraction per entry) overrides it.

    The colour of each word ties it to its series. Entries may share a
    colour when their words tell them apart, as in a key that names line
    styles ('WCDE, solid'; 'census rounds, dashed').

    Returns the labels it placed, one per entry.
    """
    fontsize = _text_size() if fontsize is None else fontsize
    if loc != 'auto' and loc not in _CORNERS:
        raise ValueError(f"key: loc must be 'auto' or one of {_CORNERS}, "
                         f'not {loc!r}')
    entries = list(entries)
    auto = loc == 'auto'
    order = _CORNERS if auto else [loc]
    fixed = _settled_texts(ax)
    # Provisional step for the pre-draw positions; the deferred placement
    # re-derives it from the measured text on every draw.
    ha, va, x0, y0, step = _corner(order[0], 0, 0, lineheight or 0.075,
                                   len(entries))
    anns = [ax.annotate(text, xy=(x0, y0 + i * step), xycoords='axes fraction',
                        xytext=(0, 0), textcoords='offset points',
                        color=color, fontsize=fontsize, ha=ha, va=va)
            for i, (text, color) in enumerate(entries)]
    # The digest reads these as names for the series drawn in their colours.
    for ann in anns:
        ann._figtools_key = True
    _defer(ax, partial(_place_key, ax=ax, anns=anns, entries=entries,
                       lineheight=lineheight, order=order, fixed=fixed))
    return _Drawn(anns)


def label_last(ax, x, y, text, color, dx=4, dy=0, fontsize=None, **kw):
    """Place one direct label at (x, y), for series drawn without a Line2D.

    Past the panel's right edge it hangs in the margin like a `label_lines`
    label, and the layout engine makes room for it; end the panel at the
    data with `ax.set_xlim` so the grid stops where the labels start.
    `dx` and `dy` offset the label from (x, y) in points. Keywords pass to
    `ax.annotate` and override the defaults, the offset included: `xytext`
    and `textcoords` replace `dx`, `dy` and the offset points.

    Returns the label, in a one-element list.
    """
    fontsize = _text_size() if fontsize is None else fontsize
    ann = ax.annotate(text, xy=(x, y),
                      **_merged({'xytext': (dx, dy),
                                 'textcoords': 'offset points',
                                 'color': color, 'fontsize': fontsize,
                                 'va': 'center', 'clip_on': False},
                                kw, mpl.text.Text))
    return _Drawn([ann])


def _headroom(ax, box, curves, want):
    """Raise the top of the panel until `want` of it is free above the data.

    Only used where a label that must sit at a fixed x has no clear height
    left to occupy: the alternative is printing it over a line. The data are
    the curves in the label's column, and then any bar, area or marker the
    label would still stand on above them. A top set by hand stays, and the
    label stays on the data for `collisions` to report. Returns whether the
    limit moved.
    """
    if not _may_move(ax, 'y'):
        return False

    def height(points):
        inside = (points[:, 0] >= box.x0 - 0.01) & (points[:, 0] <= box.x1 + 0.01)
        return float(points[inside, 1].max(initial=0.0))

    shapes, markers = _shapes(ax, arrows=False), _marker_boxes(ax)
    top = max([1 - want, *map(height, curves)])
    while True:
        # Where the label will be, in the panel as it is now.
        place = Bbox.from_extents(box.x0, top, box.x1, top / (1 - want))
        on = [b.y1 for b in markers if b.overlaps(place)]
        on += [height(_densify(p)) for s in shapes if _meets(place, s)
               for p in s[2].to_polygons(closed_only=False)]
        if max(on, default=0.0) <= top + 1e-9:
            break
        top = max(on)
    if top <= 1 - want:
        return False
    # Measured on the panel, so that a log axis gets the same room.
    _set_lim(ax, 'y', ax.get_ylim()[0], float(_to_data(ax, [(0.0, top / (1 - want))])[0][1]))
    return True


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
    inv = ax.transAxes.inverted()
    grows = axis == 'y' and _may_move(ax, 'y')
    flipped = rule and _rule_side(renderer, ax, ann, axis, raise_top=grows)
    box = _box(ann, renderer, inv)
    curves = [_curve(ax, ln) for ln in _data_lines(ax)] + _collection_curves(ax)
    others = ([_box(t, renderer, inv) for t in fixed if t.get_visible()]
              + _marker_boxes(ax))
    shapes = _shapes(ax)
    j = 0 if axis == 'y' else 1
    here = ann.xy[j]
    for w in order:
        d = [0.0, 0.0]
        d[j] = w - here
        cand = Bbox.from_bounds(box.x0 + d[0], box.y0 + d[1], box.width, box.height)
        # a rule's label stays inside the panel along its rule
        lo, hi = (cand.x0, cand.x1) if axis == 'y' else (cand.y0, cand.y1)
        if rule and (lo < 0 or hi > 1):
            continue
        if not _hits(cand, others, curves, shapes=shapes):
            break
    else:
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
            # At least down to the foot of the label in its first place.
            want = max(box.height + 0.04, 1 - (box.y0 + order[0] - here) + 0.01)
            if times < 2 and _headroom(ax, box, curves, want):
                grown[size] = (times + 1, ax.get_ylim()[1])
                return True
        w = order[0]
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
    the panel to fit while the y-axis autoscales. A limit set by hand is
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
    rule = draw(value, **_merged({'color': GREY['rule'], 'linewidth': lw,
                                  'linestyle': ls, 'zorder': 0.5},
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
                          color=GREY['text'], fontsize=fontsize,
                          ha='left', va='bottom')
    else:
        ann = ax.annotate(label, xy=(value, start),
                          xycoords=('data', 'axes fraction'),
                          xytext=(_RULE_GAP, 0), textcoords='offset points',
                          color=GREY['text'], fontsize=fontsize,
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
    autoscales, and a top set by hand stays. Keywords pass to `ax.axvspan`
    and override the defaults.

    Returns the span, followed by its label when there is one.
    """
    fontsize = _text_size() if fontsize is None else fontsize
    defaults = {'linewidth': 0, 'zorder': 0}
    # `color` sets both face and edge, and matplotlib warns when it comes
    # with either; a face or edge colour the caller gives replaces it.
    if not {'facecolor', 'edgecolor', 'fc', 'ec'} & kw.keys():
        defaults['color'] = GREY['shade']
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
                      color=GREY['text'], fontsize=fontsize,
                      ha='center', va='top')
    span._figtools_named = ann   # its name in the digest
    if auto:
        # A band label reads as a heading for the band, so it stays near the
        # top of it: a small slide to clear the data, and headroom rather than
        # a long slide that would leave it floating among the series.
        _defer(ax, partial(_slide, ax=ax, ann=ann, axis='x', fixed=fixed,
                           order=np.arange(0.97, 0.83, -0.035), grow=True))
    return _Drawn([span, ann])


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
    Where the text fits nowhere it is broken into two or three lines. Where
    it still fits nowhere, as in a thin wedge between two curves, it goes
    outside the area, as near as it has room, with a hairline leader to a
    point inside. Where even that fails it is left where it comes closest,
    across an edge, for `collisions` to report and `save` to refuse: the
    check does not let an area's name cross its own area's edge, as it
    lets a value written on a bar.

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
    defaults = {'color': GREY['text'], 'fontsize': fontsize, 'ha': 'center', 'va': 'center'}
    # An annotation, so that a name moved outside its area can carry a
    # leader back into it; inside, the leader stays hidden.
    label = ax.annotate(text, xy=(x0, y0), xytext=(x0, y0), annotation_clip=False,
                        arrowprops={'arrowstyle': '-', 'color': GREY['rule'], 'lw': 0.5,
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
    other labels, keys and markers. `scale` takes display pixels to points.

    Returned as a summed-area table, with the point its first cell stands
    for, so that `_clear` counts the obstacles in any window in four
    lookups, however many points the edges hold. Drawn in points rather
    than pixels, the grid is the same for every render of a figure at one
    size, the check's on screen and the PDF's and PNG's at their own
    resolutions, so all of them place a name alike.
    """
    panel = ax.get_window_extent(renderer)
    x0, y0 = int(np.floor(panel.x0 * scale)) - reach, int(np.floor(panel.y0 * scale)) - reach
    cols = int(np.ceil(panel.x1 * scale)) + reach - x0 + 1
    rows = int(np.ceil(panel.y1 * scale)) + reach - y0 + 1
    grid = np.zeros((rows, cols), bool)
    curves = [_curve(ax, ln) for ln in _data_lines(ax)] + _collection_curves(ax)
    for _, _, outline in _shapes(ax) + _contour_layers(ax):
        curves += [_densify(ring) for ring in outline.to_polygons(closed_only=False)]
    for c in curves:
        if len(c):
            _mark_points(grid, ax.transAxes.transform(c) * scale, x0, y0)
    pixels = mpl.transforms.IdentityTransform()
    boxes = [_box(t, renderer, pixels).extents for t in _settled_texts(ax)
             if t is not label and t.get_visible() and t.get_text().strip()]
    boxes += [Bbox.union([mpl.text.Text.get_window_extent(t, renderer) for t in parts]).extents
              for _, parts in _text_blocks(ax.get_children())]
    boxes += [b.transformed(ax.transAxes).extents for b in _marker_boxes(ax)]
    _mark_boxes(grid, np.array(boxes, float).reshape(-1, 4) * scale, x0, y0)
    return _counts(grid), x0, y0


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
    for bx0, by0, bx1, by1 in boxes:
        a, b = max(int(np.floor(bx0)) - x0, 0), min(int(np.ceil(bx1)) - x0, cols - 1)
        c, d = max(int(np.floor(by0)) - y0, 0), min(int(np.ceil(by1)) - y0, rows - 1)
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


def _room(cx, cy, w, h, outlines, field, panel, cap):
    """For each candidate centre (cx, cy), in points, the margin by which a
    w x h box there clears every obstacle of `field` and the panel's edges,
    in whole points up to `cap`, the most any caller asks for; minus
    infinity where the centre lies outside the area."""
    edges = np.minimum.reduce([cx - w / 2 - panel.x0, panel.x1 - cx - w / 2,
                               cy - h / 2 - panel.y0, panel.y1 - cy - h / 2])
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


def _roomiest(w, h, outlines, field, panel):
    """(room, x, y): the centre, in points, for a w x h box inside the area,
    by the room `_room` measures; None when no centre tried lies inside.

    Each centre scores its room, less a point for every 20 points it lies
    from the middle of the area's visible part. Room is counted up to the
    box's own height, and no more: a name with that much space around it
    reads as sitting in its area, and more would only pull it towards
    wherever the area bulges, so among roomy centres the one nearest the
    middle wins, midway along a strip and in the middle of a broad area,
    while a cramped middle loses to a roomy spot further out. The score
    moves smoothly with the geometry, so a layout a point larger or smaller
    (each renderer lays a figure out by its own measure of the text) moves
    the name a little, never across the area. A coarse grid over the
    visible extent samples the area and finds the best few centres, and a
    finer grid around each settles the spot.
    """
    ext = Bbox.union([o.get_extents() for o in outlines])
    ext = Bbox.intersection(ext, panel)
    if ext is None or ext.width <= 0 or ext.height <= 0:
        return None
    n = 24
    sx, sy = ext.width / n, ext.height / n
    gx, gy = np.meshgrid(ext.x0 + sx * (np.arange(n) + 0.5), ext.y0 + sy * (np.arange(n) + 0.5))
    cx, cy = gx.ravel(), gy.ravel()
    room = _room(cx, cy, w, h, outlines, field, panel, h)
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
        room = _room(cx, cy, w, h, outlines, field, panel, h)
    inside = np.isfinite(room)
    mx, my = cx[inside].mean(), cy[inside].mean()

    def score(x, y, r):
        return r - np.hypot(x - mx, y - my) / 20

    fine = np.linspace(-1, 1, 9)
    tries = [(cx, cy, room)]
    for i in np.argsort(-score(cx, cy, room), kind='stable')[:3]:
        if not np.isfinite(room[i]):
            continue
        fx, fy = np.meshgrid(cx[i] + sx * fine, cy[i] + sy * fine)
        fx, fy = fx.ravel(), fy.ravel()
        tries.append((fx, fy, _room(fx, fy, w, h, outlines, field, panel, h)))
    x, y, room = (np.concatenate(v) for v in zip(*tries))
    j = int(np.argmax(score(x, y, room)))
    return float(room[j]), float(x[j]), float(y[j])


def _wordings(renderer, label, words):
    """The ways to set an area's name: whole, then on two and on three
    lines, each as (text, width, height) in pixels."""
    label.set_text(words)
    full = mpl.text.Text.get_window_extent(label, renderer).width
    out = []
    for lines in (1, 2, 3):
        text = words if lines == 1 else _wrapped(renderer, label, words, full / lines * 1.05)
        if lines > 1 and text.count('\n') + 1 != lines:
            continue
        label.set_text(text)
        ext = mpl.text.Text.get_window_extent(label, renderer)
        out.append((text, ext.width, ext.height))
    return out


def _callout(w, h, anchor, outlines, field, panel, clear):
    """(room, x, y): the centre, in points, for a w x h name outside its
    area, as near the point `anchor` inside it as the name has `clear`
    room, by `_room`; where no centre has that room, the roomiest; None when
    no centre tried lies in the panel outside the area.

    A coarse grid over the panel finds the nearest roomy centre and a finer
    grid around it settles the spot. Nearness is the gap between the anchor
    and the name's box, which the leader spans.
    """
    edge = mpl.path.Path([(panel.x0, panel.y0), (panel.x1, panel.y0), (panel.x1, panel.y1),
                          (panel.x0, panel.y1), (panel.x0, panel.y0)], closed=True)

    def rate(cx, cy):
        room = _room(cx, cy, w, h, [edge], field, panel, clear)
        room[_inside(outlines, np.column_stack([cx, cy]))] = -np.inf
        gap = np.hypot(np.maximum(np.abs(cx - anchor[0]) - w / 2, 0),
                       np.maximum(np.abs(cy - anchor[1]) - h / 2, 0))
        return room, gap

    n = 32
    sx, sy = panel.width / n, panel.height / n
    gx, gy = np.meshgrid(panel.x0 + sx * (np.arange(n) + 0.5), panel.y0 + sy * (np.arange(n) + 0.5))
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
    # Everything below is in points, not in the render's pixels, so the
    # check's render and the files' renders all find the same spot.
    scale = 1 / renderer.points_to_pixels(1.0)
    tr = area.get_transform()
    paths = area.get_paths() if layer is None else [area.get_paths()[layer]]
    # The outline as its separate rings, for the even-odd test (`_inside`).
    outlines = [mpl.path.Path(ring * scale) for p in paths if len(p.vertices)
                for ring in tr.transform_path(p).to_polygons()]
    panel = Bbox(ax.get_window_extent(renderer).get_points() * scale)
    clear = 3.0   # the room a name wants, in points
    # The least room that passes the check, whose padding is 0.004 of the
    # panel, with a little over for the resampled edges.
    least = 0.006 * max(panel.width, panel.height)
    # Text measures a little differently in each renderer; whole points
    # keep that from moving the name.
    wordings = [(text, float(np.ceil(w * scale)), float(np.ceil(h * scale)))
                for text, w, h in _wordings(renderer, label, words)]
    # The grid reaches as far past the panel as any window tried can.
    reach = int(np.ceil(max(w for _, w, _ in wordings) + max(h for _, _, h in wordings)
                        + 4 * clear)) + 2
    field = _area_obstacles(ax, renderer, label, reach, scale)
    best = None   # ((room, x, y), text, anchor or None)
    for text, w, h in wordings:
        found = _roomiest(w, h, outlines, field, panel)
        if found is not None and (best is None or found[0] > best[0][0]):
            best = (found, text, None)
        if best is not None and best[0][0] >= clear:
            break
    if best is None or best[0][0] < least:
        # Nowhere inside: outside, as near as there is room, the leader
        # running to the point inside with the most room around it.
        spot = _roomiest(2 * clear, 2 * clear, outlines, field, panel)
        if spot is not None:
            anchor = spot[1:]
            for text, w, h in wordings:
                found = _callout(w, h, anchor, outlines, field, panel, clear)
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
        best = ((-np.inf, (panel.x0 + panel.x1) / 2, (panel.y0 + panel.y1) / 2), words, None)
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
    since the author has looked, but not over anything `collisions` measures. `texts` overrides the names, one per line in the order
    plotted.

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
    _defer(ax, partial(_place_beside, ax=ax, names=names, lines=lines, places=places))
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
        pair = place if isinstance(place, tuple) else (
            (None, place) if place in ('above', 'below') else (place, None))
        if len(pair) != 2 or pair[1] not in (None, 'above', 'below'):
            raise ValueError(f"label_lines_inside: the place of {label!r} is an x, "
                             f"'above' or 'below', or both as (x, 'below'), not "
                             f'{place!r}')
        x, side = pair
        if x is not None:
            try:
                x = float(np.ravel(ax.convert_xunits(x))[0])
            except (TypeError, ValueError) as e:
                raise ValueError(f'label_lines_inside: {x!r}, the place of {label!r}, '
                                 f'is no position on the x-axis') from e
        out.append((x, side))
    return out


def _line_ink(ax, line, w, h):
    """What a line draws inside a panel `w` by `h` points: a list of (points,
    radius), its stroke and then its markers, each point standing for a disc
    of that radius. In points from the panel's lower left corner.

    Read from the drawn path, so a step is a step and a gap left by a missing
    value is a gap, where `_curve` runs straight across both.
    """
    to_points = (line.get_transform() + ax.transAxes.inverted()
                 + mpl.transforms.Affine2D().scale(w, h)).transform
    pts = to_points(np.asarray(line.get_path().vertices, float))
    out = []
    if line.get_linestyle() not in ('None', ' ', '') and line.get_linewidth():
        ok = np.isfinite(pts).all(axis=1).astype(int)
        turns = np.flatnonzero(np.diff(np.concatenate([[0], ok, [0]])))
        runs = [_densify(pts[a:b], 0.5) for a, b in zip(turns[::2], turns[1::2]) if b - a > 1]
        if runs:
            out.append((np.vstack(runs), line.get_linewidth() / 2))
    if line.get_marker() not in (None, '', ' ', 'None', 'none'):
        out.append((to_points(np.asarray(line.get_xydata(), float)),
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
    near: dict           # the distance to each line's edge, or its band's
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


def _ground(renderer, ax, names, lines, size, spare):
    """The `_Ground` of a panel, its own names left out."""
    scale = 1 / renderer.points_to_pixels(1.0)
    extent = ax.get_window_extent(renderer)
    w, h = extent.width * scale, extent.height * scale
    inv = ax.transAxes.inverted()
    # Past the panel's edge by enough to see the tick labels.
    x0, y0 = -4, -max(spare, 16)
    shape = (int(np.ceil(h)) - 2 * y0 + 1, int(np.ceil(w)) - 2 * x0 + 1)

    def outline(path):
        return [_densify(ring) for ring in path.to_polygons(closed_only=False)]

    def grid(curves=(), boxes=()):
        out = np.zeros(shape, bool)
        for c in curves:
            if len(c):
                _mark_points(out, c * (w, h), x0, y0)
        _mark_boxes(out, [(b.x0 * w, b.y0 * h, b.x1 * w, b.y1 * h) for b in boxes], x0, y0)
        return out

    def filled(path):
        return _filled([ring * (w, h) - (x0, y0) for ring in path.to_polygons()], shape)

    drawn_lines = _data_lines(ax)
    every = {id(ln): ln for ln in [*drawn_lines, *lines]}
    ink = {k: _line_ink(ax, ln, w, h) for k, ln in every.items()}
    reach = int(np.ceil(3 * size))

    def distance(parts):
        out = np.full(shape, reach, np.float32)
        for p, r in parts:
            out = np.minimum(out, _distances(p - (x0, y0), shape, reach) - r)
        return np.maximum(out, 0)

    near = {k: distance(parts) for k, parts in ink.items()}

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
    for c in ax.collections:
        if (not isinstance(c, mpl.collections.PolyCollection) or not c.get_visible()
                or not len(c.get_facecolor())):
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
    for k, (parts, inside) in band.items():
        near[k] = np.where(inside, near[k], distance(parts))
    # Shaded ground is a cost to stand on, a filled shape more so: a name
    # in its line's colour reads best on white.
    tint = np.zeros(shape, np.float32)
    for _, _, path in _shapes(ax):
        tint = np.maximum(tint, 8.0 * filled(path))
    for _, inside in band.values():
        tint = np.where(inside, 3.0, tint)
    spans = [inv.transform_path(pa.get_transform().transform_path(pa.get_path()))
             for pa in ax.patches if pa.get_visible() and _is_span(pa, ax)]
    for path in spans:
        tint = np.maximum(tint, 3.0 * filled(path))

    texts = [_box(t, renderer, inv) for t in _settled_texts(ax)
             if t.get_visible() and t.get_text().strip()]
    texts += [Bbox.union([mpl.text.Text.get_window_extent(t, renderer) for t in parts]
                         ).transformed(inv) for _, parts in _text_blocks(ax.get_children())]
    shapes = grid([c for _, _, path in _shapes(ax) for c in outline(path)])
    marks = shapes | grid(_collection_curves(ax), texts + _marker_boxes(ax))
    # The lines themselves are kept clear of by the distance to the letters.
    # `collisions` reads a line as running straight across a missing value
    # and from step to step, so there its reading is kept clear of as well.
    marks |= grid([_curve(ax, ln) for ln in drawn_lines
                   if ln.get_drawstyle() != 'default'
                   or not np.isfinite(np.asarray(ln.get_xydata(), float)).all()])
    ruled = grid(_rule_curves(ax) + [c for path in spans for c in outline(path)]
                 + [_curve(ax, ln) for ln in ax.get_lines()
                    if getattr(ln, '_figtools_refcurve', False)],
                 [_box(t, renderer, inv) for t in _axis_texts(ax)
                  if t.get_visible() and t.get_text().strip()])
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


def _place_beside(renderer, ax, names, lines, places):
    """Put each line's name beside its line (`label_lines_inside`); return
    whether a name moved or the panel's limits did.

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
    ground = _ground(renderer, ax, names, lines, size, spare)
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


# Figures being drawn by a caller that reports the names left without a place
# itself, so that the drawing does not warn of them as well.
_quiet = weakref.WeakSet()


def _draw_quietly(fig):
    """Draw `fig` without the warnings of `_warn_astray`.

    A figure outside pyplot has a bare canvas, which draws nothing and has
    no renderer to measure text with. One made without pyplot starts so, and
    from matplotlib 3.11 one that is closed becomes so, as a notebook closes
    each figure once it has shown it. It gets the Agg canvas, matplotlib's
    own for images."""
    if type(fig.canvas) is FigureCanvasBase:
        FigureCanvasAgg(fig)   # sets itself as the figure's canvas
    _quiet.add(fig)
    try:
        fig.canvas.draw()
    finally:
        _quiet.discard(fig)


def _warn_astray(fig):
    """Warn about each name `label_lines_inside` found no acceptable place
    for, so that a figure shown without being saved or checked does not pass
    for a good one."""
    for ax in fig.axes:
        for t in ax.texts:
            astray = getattr(t, '_figtools_astray', None)
            if astray and t.get_visible():
                warnings.warn(f'label_lines_inside: {t._figtools_text!r} {astray}, so it is '
                              f'drawn where it comes closest. Name the lines at their ends '
                              f'(label_lines) or in a key, make the figure larger, or place '
                              f'this name by hand with at=.', stacklevel=2)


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
    colour, an RGB tuple included) or a sequence of one per row.

    Returns the interval or stem collection, when either is drawn, followed
    by the markers.
    """
    labels, values = list(labels), np.asarray(values, float)
    if len(labels) != len(values):
        raise ValueError(f'dotplot: {len(labels)} labels for '
                         f'{len(values)} values; pass one label per row')
    # `color` may be one colour for every row or one per row; a per-row list
    # has to be reordered alongside the values when sorting.
    color = PALETTE[0] if color is None else color
    colors = ([color] * len(values) if mpl.colors.is_color_like(color)
              else list(color))
    if len(colors) != len(values):
        raise ValueError(f'dotplot: {len(colors)} colours for '
                         f'{len(values)} values; pass one colour, or one '
                         'per row')
    if ci is not None:
        lo, hi = (np.asarray(v, float) for v in ci)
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
        drawn.append(ax.hlines(y, baseline, values, color=GREY['grid'],
                               lw=1.2, zorder=1))
    drawn.append(ax.scatter(values, y, color=colors, s=markersize ** 2,
                            zorder=2))
    ax._figtools_rows = (labels, drawn[-1])
    ax.set_yticks(y, labels)
    if _may_move(ax, 'y'):   # rows fill the panel, unless the caller set it
        _set_lim(ax, 'y', -0.7, len(values) - 0.3, auto=False)
    grid_axis(ax, 'x')
    return drawn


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
    in more than one row and one column: letters that touch may share one,
    text being drawn at whole pixels."""
    top, left = max(a[0], b[0]), max(a[1], b[1])
    bottom = min(a[0] + a[2].shape[0], b[0] + b[2].shape[0])
    right = min(a[1] + a[2].shape[1], b[1] + b[2].shape[1])
    if bottom <= top or right <= left:
        return False
    one, other = (m[top - r:bottom - r, left - c:right - c] for r, c, m in (a, b))
    both = one & other
    return bool(both.sum() > least and min(both.any(axis=0).sum(), both.any(axis=1).sum()) > 1)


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


def _overprinted(fig, renderer):
    """The pairs of texts printed over each other, or run together on one
    line, that `collisions` does not find panel by panel: tick labels, axis
    labels, titles and figure-level text, among themselves, with the labels
    in the panels and across panels. Each as (panel, one text, the other).

    The same words in the same place read as one, and are left out: an axes
    laid over another for a second scale prints the shared axis again. So
    are the pieces of one key or legend, which it sets out itself."""
    seen, drawn = set(), []
    for n, t in _drawn_texts(fig):
        if id(t) not in seen and _is_shown(t, renderer):
            seen.add(id(t))
            drawn.append((n, t))
    # What the panel's own test compares: its annotations and boxed keys, and
    # the y-axis with the labels that share its margin.
    inside, margin = {}, {}
    for n, ax in enumerate(fig.axes):
        for t in [*ax.texts, *(t for _, ts in _text_blocks(ax.get_children()) for t in ts)]:
            inside[id(t)] = n
        if any(getattr(t, '_figtools_left', False) for t in ax.texts):
            margin |= {id(t): n for t in _left_axis_texts(ax)}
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
            out.append((n, *(' '.join(t.get_text().split()) for t in (a, b))))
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


def collisions(fig, pad=0.004):
    """Report labels that overlap another label, sit on a plotted line or
    marker, or cross the edge of a filled shape, any other text printed over
    text, and text that runs off the figure.

    Direct labelling fails silently: a label landing on a line, or on another
    label, still renders and still raises nothing, so it survives until
    somebody looks at the picture. So does text past the figure's edge: the
    tight bounding box grows for most of it, which quietly breaks the
    figure's physical size, but never for an axis label's height, so a
    y-axis label taller than the panel is simply cut. This measures the drawn
    figure instead. Call it on any figure, not only ones built with
    `label_lines`.

    A key assembled from offset boxes (`TextArea`s packed in an
    `AnchoredOffsetbox`, `AnchoredText`) or a legend counts as one label,
    measured as the union of its texts: its pieces abut by construction, so
    only the block they make can collide with anything.

    Filled shapes are measured by their drawn outline: bars, arrows,
    rectangles and polygons, and bands (`fill_between`, `band`); contour
    lines (`contour`) count as plotted lines. A label may sit wholly inside
    a shape, which is text written on it, or clear of it, but not across its
    edge. A label pinned inside a shape or on its edge (an annotation's
    anchor or a plain text's position in data coordinates) belongs to that
    shape, and may cross that shape's edge: a value written at its bar's
    end, a direct label at its line's end inside the line's own band. An
    area's name (`label_area`) belongs wholly inside its area, so it has no
    such allowance, and to it alone each layer of a filled contour map
    (`contourf`) is a shape; to other labels the layers are a field of
    colour, as heatmap cells are. Shaded spans (`shade`, `axvspan`) are furniture a label may cross,
    as reference rules are. Scatter markers are measured at their drawn
    size, with the same allowance near a label's own anchor as lines.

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
    tick labels and its label.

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

    Returns a list of (panel, kind, description) tuples, empty when clean.
    `kind` is 'label/label', 'label/line', 'label/shape', 'label/marker',
    'label/outside', 'label/area' (an area's name that found no spot, its
    area showing nowhere in the panel), 'label/place' (a line's name that
    `label_lines_inside` found no acceptable place for), 'text/text',
    'text/edge' or 'fit/scale'.
    """
    _draw_quietly(fig)
    r = _renderer(fig)
    if r is None:
        raise RuntimeError('collisions: this backend exposes no renderer')

    found = []
    W, H = fig.bbox.width, fig.bbox.height
    for n, t in _drawn_texts(fig):
        if not _is_shown(t, r):
            continue
        b = mpl.text.Text.get_window_extent(t, r)
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5:
            found.append((n, 'text/edge',
                          (f'{" ".join(t.get_text().split())!r} runs off '
                           'the figure')))
    found += [(n, 'text/text', f'{a!r} over {b!r}') for n, a, b in _overprinted(fig, r)]
    for n, ax in enumerate(fig.axes):
        # The helpers refuse a fit on such an axis; its scale may be set later.
        for scale in {ax.get_xscale(), ax.get_yscale()} - {'linear'}:
            for helper in {a._figtools_fit for a in [*ax.get_lines(), *ax.texts]
                           if hasattr(a, '_figtools_fit') and a.get_visible()}:
                found.append((n, 'fit/scale', (f"{helper}'s fit is a straight line in the "
                                               f'values given, drawn on a {scale} scale')))
        inv = ax.transAxes.inverted()
        texts = [t for t in ax.texts if _is_shown(t, r)]
        # Names that are the marks themselves (`label_scatter`) are data:
        # two of them overlapping are overlapping observations, which the
        # figure is supposed to show, and a name sits on lines and markers
        # as a dot would. Any other label over a name hides an observation.
        named = [getattr(t, '_figtools_mark', False) for t in texts]
        boxes = [_box(t, r, inv) for t in texts]
        flat = [' '.join(t.get_text().split()) for t in texts]
        # A direct label is anchored to a point on its own line, so the line
        # necessarily reaches it. Only an intrusion away from that anchor is
        # a collision. An area's name (`label_area`) is anchored in its
        # area, not on a line, so no line is excused near it.
        areas = [getattr(t, '_figtools_area', False) for t in texts]
        letters = [_letter_boxes(t, r, inv) if getattr(t, '_figtools_beside', False) else None
                   for t in texts]
        anchors = [_to_axes(ax, [_plotted(ax, t.xy)])[0]
                   if isinstance(t, mpl.text.Annotation) and t.xycoords == 'data'
                   and not area else None for t, area in zip(texts, areas)]
        # Where a text is pinned in the data, which decides the shape it
        # belongs to: an annotation's anchor, or a plain text's position. An
        # area's name (`label_area`) belongs inside its area, so it gets no
        # home there, and crossing the area's edge is reported.
        homes = [None if area
                 else a if a is not None
                 else _to_axes(ax, [_plotted(ax, t.get_position())])[0]
                 if t.get_transform() is ax.transData else None
                 for t, a, area in zip(texts, anchors, areas)]
        for _, parts in _text_blocks(ax.get_children()):
            boxes.append(Bbox.union(
                [mpl.text.Text.get_window_extent(t, r) for t in parts]
            ).transformed(inv))
            flat.append(' '.join(' '.join(t.get_text().split()) for t in parts))
            anchors.append(None)
            homes.append(None)
            named.append(False)
            areas.append(False)
            letters.append(None)

        for i, j in combinations(range(len(boxes)), 2):
            if named[i] and named[j]:
                continue
            if _pad_box(boxes[i], pad).overlaps(boxes[j]):
                found.append((n, 'label/label', f'{flat[i]!r} over {flat[j]!r}'))
        # Labels at the lines' starts share the left margin with the y-axis,
        # which other labels have no cause to reach.
        left = [i for i, t in enumerate(texts) if getattr(t, '_figtools_left', False)]
        for t in _left_axis_texts(ax) if left else ():
            axis_box = _box(t, r, inv)
            for i in left:
                if _pad_box(boxes[i], pad).overlaps(axis_box):
                    what = ' '.join(t.get_text().split())
                    found.append((n, 'label/label', f"{flat[i]!r} over the y-axis's {what!r}"))
        # A label naming a rule in place hovers over nothing outside the panel.
        for t, b, name in zip(texts, boxes, flat):
            if getattr(t, '_figtools_inside', False) and (
                    b.x0 < -0.005 or b.y0 < -0.005 or b.x1 > 1.005 or b.y1 > 1.005):
                found.append((n, 'label/outside', f'{name!r} sits outside its panel'))
            if getattr(t, '_figtools_unplaced', False):
                found.append((n, 'label/area', f'{name!r} found no spot in or beside '
                              f'its area, nothing of which shows in the panel'))
            if getattr(t, '_figtools_astray', None):
                found.append((n, 'label/place', f'{name!r} {t._figtools_astray}'))

        curves = [(ln.get_label() if not ln.get_label().startswith('_')
                   else 'unlabelled', _curve(ax, ln))
                  for ln in _data_lines(ax)]
        curves += [('unlabelled stroke', c) for c in _collection_curves(ax)]
        for i, anchor in enumerate(anchors):
            if named[i]:
                continue
            for name, c in curves:
                away = c if anchor is None else c[
                    np.hypot(c[:, 0] - anchor[0], c[:, 1] - anchor[1]) > 0.025]
                # A name placed by its letters (`label_lines_inside`) is
                # checked by them: on a slope the line may pass the empty
                # corner of its box, under a short letter's end.
                if _crosses(_pad_box(boxes[i], pad), away) and (
                        letters[i] is None
                        or any(_crosses(_pad_box(b, pad), away) for b in letters[i])):
                    found.append((n, 'label/line',
                                  f'{flat[i]!r} over the {name!r} line'))

        shapes, layers, markers = _shapes(ax), _contour_layers(ax), _markers(ax)
        for i, (anchor, home) in enumerate(zip(anchors, homes)):
            if named[i]:
                continue
            box = _pad_box(boxes[i], pad)
            for s in shapes + (layers if areas[i] else []):
                if (home is None or not _holds(s, home)) and _meets(box, s):
                    what = f'{flat[i]!r} across the edge of the {s[0]!r} shape'
                    found.append((n, 'label/shape', what))
            inside = Bbox.intersection(box, Bbox.unit())
            for name, clipped, centres, marks in markers:
                b = inside if clipped else box
                if b is None:
                    continue
                hit = ((marks[:, 0] < b.x1) & (marks[:, 2] > b.x0)
                       & (marks[:, 1] < b.y1) & (marks[:, 3] > b.y0))
                if anchor is not None:
                    hit &= np.hypot(centres[:, 0] - anchor[0],
                                    centres[:, 1] - anchor[1]) > 0.025
                if hit.any():
                    found.append((n, 'label/marker',
                                  f'{flat[i]!r} over the {name!r} markers'))
    return found


def band(ax, x: ArrayLike, lo: ArrayLike, hi: ArrayLike, color=None,
         alpha=0.18):
    """Confidence band around the series just drawn.

    Call straight after plotting the series and the band inherits its
    colour, which is what keeps it readable as "the uncertainty of that
    line" rather than a shape of its own; pass `color` to override. Drawn
    with no edge and behind the lines, so the point estimate stays the
    figure and the band stays context.

    Returns the band, in a one-element list.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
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
    drawn = ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, zorder=1.5)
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
    marker series like any other series.

    Returns the marker series, followed by the interval collection.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if not (len(x) == len(y) == len(lo) == len(hi)):
        raise ValueError(f'pointrange: {len(x)} x, {len(y)} y, '
                         f'{len(lo)}/{len(hi)} bounds')
    if np.any(lo > hi):
        raise ValueError('pointrange: lower bound above upper bound')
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
    should stay dots and the names annotate them.

    `fit` draws the OLS line through the observations as a background
    reference curve (`refcurve`); `note` writes N and that fit's R² in the
    top-left corner, at the running text size. Both describe a straight line
    in the values given, so on an axis that is not linear they are an error:
    pass the logs on a linear axis instead. The names print two points below
    the running size, as `label_points` does. `color` is one colour for every name (anything
    matplotlib reads as a colour, an RGB tuple included) or a sequence of
    one per name.

    Returns the names, followed by the fit line and the note when drawn.
    """
    x, y, labels = list(x), list(y), list(labels)
    if not (len(x) == len(y) == len(labels)):
        raise ValueError(f'label_scatter: {len(x)} x, {len(y)} y, '
                         f'{len(labels)} labels')
    color = PALETTE[0] if color is None else color
    colors = ([color] * len(labels) if mpl.colors.is_color_like(color)
              else list(color))
    if len(colors) != len(labels):
        raise ValueError(f'label_scatter: {len(colors)} colours for '
                         f'{len(labels)} labels')
    fontsize = _text_size() - 2 if fontsize is None else fontsize
    if fit or note:
        _refuse_scales(ax, 'label_scatter', 'fit and note describe')
    drawn = _Drawn()
    for xi, yi, text, c in zip(x, y, labels, colors):
        t = ax.annotate(str(text), xy=(xi, yi), ha='center', va='center',
                        color=c, fontsize=fontsize)
        t._figtools_mark = True
        drawn.append(t)
    # Text does not autoscale the axes the way plotted artists do, so feed
    # the points into the data limits by hand or the panel ignores them.
    xa, ya = np.asarray(x, float), np.asarray(y, float)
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
                color=GREY['text'], fontsize=_text_size()))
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
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f'binscatter: x {x.shape} against y {y.shape}')
    if fit:
        _refuse_scales(ax, 'binscatter', 'the fit is')
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('binscatter: non-finite values; drop missings first')
    if controls is not None:
        C = np.asarray(controls, float)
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
    ax.scatter(xm, ym, color=PALETTE[0] if color is None else color,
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
    panel's height over its own width.
    """
    w = float(plt.rcParams['figure.figsize'][0]) if width is None else width
    return plt.subplots(1, n, figsize=(w, w / n * aspect), **kw)


# Physical widths, in inches, that `save` renders at, one per destination;
# defaults, which `save(..., widths=...)` adjusts or extends. 5.9in sits
# inside a 6 to 6.5 inch text column, the usual one of a 12pt article, with
# a little room to spare. 4.1in is the slot a figure usually gets on a 16:9
# beamer frame 6.3in wide, about two thirds of it, leaving room for a title
# and a line of text. Saved at final size and included at natural size
# (\includegraphics with no width option), type lands on the page at the
# exact point size `setup` chose; scaling at inclusion time is what
# un-sizes fonts.
TARGET_WIDTHS = {'paper': 5.9, 'slides': 4.1}


def _image_suffixes():
    """Extensions of the formats other than PDF that matplotlib saves to,
    which `save` refuses in a path: it writes PDFs, and would otherwise
    write `fig.png.pdf`.

    Read from matplotlib at each call rather than listed here, so a format
    a matplotlib release or a backend adds is refused too.
    """
    types = mpl.backend_bases.FigureCanvasBase.get_supported_filetypes()
    return {f'.{t.lower()}' for t in types} - {'.pdf'}


# The key under which each PDF `save` writes carries the fingerprint of what
# it was drawn from; a later `save` that would draw the same thing finds the
# file current and leaves it as it is. It is the one entry figtools writes
# into a PDF, and it goes in the document catalog: pdfLaTeX, LuaLaTeX and
# XeLaTeX never copy an included PDF's catalog into the document that
# includes it, while pdfLaTeX and LuaLaTeX copy its document information.
_FINGERPRINT_KEY = 'figtools-fingerprint'
_FINGERPRINT_ENTRY = re.compile(rb'/' + _FINGERPRINT_KEY.encode() + rb'\s*\(([0-9a-f]{64})\)')
_STARTXREF = re.compile(rb'startxref\s+(\d+)\s+%%EOF')
_XREF_SUBSECTION = re.compile(rb'[ \t\r\n]*(\d+)[ \t]+(\d+)[ \t]*(?:\r\n|\r|\n)')
_XREF_ENTRY = re.compile(rb'(\d{10}) (\d{5}) ([nf])')

# A fixed protocol, so the pickle's bytes do not move with the default of the
# Python running the document.
_PICKLE_PROTOCOL = 5


# What goes into a pickle by name alone: classes, functions and functions
# behind functools' caches.
_BY_NAME = (type, types.FunctionType, type(cache(len)))


@cache
def _is_installed(obj):
    """Whether a function or class comes with Python or an installed package,
    figtools included, rather than from code the user may be editing."""
    name = obj.__module__ or ''
    if name.split('.')[0] in (__name__, 'matplotlib', 'mpl_toolkits'):
        return True
    file = getattr(sys.modules.get(name), '__file__', None)
    return name in sys.builtin_module_names if file is None else _is_library_file(file)


class _CanonicalPickler(pickle.Pickler):
    """Pickles a figure to the same bytes in every process that draws it,
    and every time.

    A transform keeps `_parents`, the transforms to invalidate when it
    changes, keyed by their memory addresses: bookkeeping for redrawing that
    says nothing about the picture, and the part of a figure's pickle that
    differs between two runs of the same code. It goes out empty. A
    callback registry pickles the next callback id it would hand out, and
    takes it from its counter as it does, so each pickle of the same figure
    would differ from the last and the fingerprint would depend on how often
    the figure had been pickled; the id goes out as 0. So does the counter
    behind an axis of categories, which from Python 3.14 does not pickle.

    A function or a class goes into a pickle by name alone, so a tick
    formatter whose code changed would leave the fingerprint, and the figure
    on disk, as they were. Library code changes when the library is
    upgraded; the user's own changes at any time, and with it whatever it
    reads, so a figure that carries some is refused.
    """

    def reducer_override(self, obj):
        if isinstance(obj, _BY_NAME) and not _is_installed(obj):
            raise pickle.PicklingError(f'{obj.__qualname__} is not library code')
        if isinstance(obj, itertools.count):
            return itertools.count, (0,)
        if isinstance(obj, TransformNode):
            reduced = obj.__reduce_ex__(_PICKLE_PROTOCOL)
            if len(reduced) > 2 and isinstance(reduced[2], dict) and '_parents' in reduced[2]:
                return (*reduced[:2], {**reduced[2], '_parents': {}}, *reduced[3:])
        if isinstance(obj, mpl.cbook.CallbackRegistry):
            # It pickles without what it calls, which may set what the figure
            # shows, as a second scale that follows the limits of the first.
            for call in [ref() for calls in obj.callbacks.values() for ref in calls.values()]:
                while isinstance(call, partial):   # matplotlib's own among them
                    call = call.func
                call = getattr(call, '__func__', call)
                call = call if isinstance(call, _BY_NAME) else type(call)
                if not _is_installed(call):
                    raise pickle.PicklingError(f'{call.__qualname__} is not library code')
            reduced = obj.__reduce_ex__(_PICKLE_PROTOCOL)
            if len(reduced) > 2 and isinstance(reduced[2], dict) and '_cid_gen' in reduced[2]:
                return (*reduced[:2], {**reduced[2], '_cid_gen': 0}, *reduced[3:])
        return NotImplemented


def _figure_fingerprint(fig):
    """The sha256 of the figure's canonical pickle: every artist, data
    array, colour, font setting and size it holds. None for a figure that
    does not pickle, as one with a tick formatter written by the user, which
    `save` then writes every time.
    """
    buffer = io.BytesIO()
    try:
        _CanonicalPickler(buffer, protocol=_PICKLE_PROTOCOL).dump(fig)
    except (pickle.PicklingError, TypeError, AttributeError):
        return None
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _write_context():
    """What a PDF depends on besides the figure, as text: the rcParams, which
    savefig and the PDF backend read as they write (the interactive
    backend's name left out, since it only says where figures show, and it
    differs between a notebook and a script); the fonts matplotlib can find;
    and the versions of the code that draws and writes.
    """
    from matplotlib import font_manager
    fonts = font_manager.fontManager
    return json.dumps({
        'rc': sorted((k, repr(v)) for k, v in mpl.rcParams.items()
                     if k not in ('backend', 'backend_fallback')),
        'fonts': sorted((f.fname, f.name, f.style, str(f.weight), str(f.stretch), f.variant)
                        for f in fonts.ttflist + fonts.afmlist),
        'matplotlib': mpl.__version__,
        'figtools': __version__,
    })


def _pdf_key(fingerprint, context, target, width, keep_digest, source):
    """The fingerprint one PDF carries: the figure's, with everything else
    that decides the file's bytes but the line of the call to `save`.
    `source` is the calling file as the PDF records it, or None."""
    fields = [fingerprint, context, target, width, keep_digest, source]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def _pdf_dict_end(data, i):
    """The index just past the PDF dictionary that opens at `data[i]`.

    Strings and comments inside it are skipped, so a `>>` or `)` they hold
    ends nothing.
    """
    depth, n = 0, len(data)
    while i < n:
        pair = data[i:i + 2]
        if pair == b'<<':
            depth += 1
            i += 2
            continue
        if pair == b'>>':
            depth -= 1
            i += 2
            if depth == 0:
                return i
            continue
        c = data[i]
        if c == 0x28:   # '(': a literal string, balanced, with backslash escapes
            level = 0
            while i < n:
                c = data[i]
                if c == 0x5C:
                    i += 2
                    continue
                level += (c == 0x28) - (c == 0x29)
                i += 1
                if level == 0:
                    break
            continue
        if c == 0x3C:   # '<' alone: a hexadecimal string
            i = data.index(b'>', i) + 1
            continue
        if c == 0x25:   # '%': a comment, to the end of its line
            while i < n and data[i] not in b'\r\n':
                i += 1
            continue
        i += 1
    raise ValueError('a PDF dictionary does not end')


def _pdf_trailer(data, xref):
    """The trailer dictionary that closes the cross-reference table at `xref`."""
    at = data.find(b'trailer', xref)
    if at < 0:
        raise ValueError('a cross-reference table has no trailer')
    at = data.index(b'<<', at)
    return data[at:_pdf_dict_end(data, at)]


def _pdf_object_offset(data, xref, number):
    """Where object `number` starts, from the classic cross-reference table
    at `xref` and those its trailers point back to; None when it is free or
    in none of them."""
    seen = set()
    while xref is not None and xref not in seen:
        seen.add(xref)
        if data[xref:xref + 4] != b'xref':
            raise ValueError('no classic cross-reference table where one should be')
        i = xref + 4
        while (m := _XREF_SUBSECTION.match(data, i)) is not None:
            first, count = int(m[1]), int(m[2])
            i = m.end()
            if first <= number < first + count:
                entry = _XREF_ENTRY.match(data, i + 20 * (number - first))
                if entry is None:
                    raise ValueError('a cross-reference entry is malformed')
                return int(entry[1]) if entry[3] == b'n' else None
            i += 20 * count
        prev = re.search(rb'/Prev\s+(\d+)', _pdf_trailer(data, xref))
        xref = int(prev[1]) if prev else None
    return None


def _pdf_catalog(data):
    """(the last trailer, the catalog's object number and generation, the
    start and end of the catalog's dictionary, the offset of the last
    cross-reference table) of a PDF with classic cross-reference tables, as
    matplotlib writes. ValueError for any other file, such as one whose
    cross-references are compressed streams."""
    if not data.startswith(b'%PDF-'):
        raise ValueError('not a PDF')
    ends = list(_STARTXREF.finditer(data))
    if not ends:
        raise ValueError('a PDF without startxref')
    xref = int(ends[-1][1])
    trailer = _pdf_trailer(data, xref)
    if b'/Encrypt' in trailer:
        raise ValueError('an encrypted PDF')
    root = re.search(rb'/Root\s+(\d+)\s+(\d+)\s+R', trailer)
    if root is None:
        raise ValueError('a PDF trailer without /Root')
    number, generation = int(root[1]), int(root[2])
    at = _pdf_object_offset(data, xref, number)
    head = re.compile(rb'%d\s+%d\s+obj\s*' % (number, generation)).match(data, at or 0)
    if at is None or head is None or data[head.end():head.end() + 2] != b'<<':
        raise ValueError('the catalog is not where the cross-reference table says')
    return trailer, number, generation, head.end(), _pdf_dict_end(data, head.end()), xref


def _mark_current(pdf, key):
    """Write the fingerprint `key` into the catalog of the PDF matplotlib
    just wrote at `pdf`.

    matplotlib offers no way to add a key to the catalog, so this appends
    an incremental update, as the PDF standard provides for changing a file
    without rewriting it: a new version of the catalog object, a
    cross-reference table holding that one object, and a trailer pointing
    back to the table before it. Readers take the newest version.
    """
    data = pdf.read_bytes()
    trailer, number, generation, start, end, xref = _pdf_catalog(data)
    catalog = data[start:end]
    if _FINGERPRINT_ENTRY.search(catalog):
        raise ValueError(f'save: {pdf} already carries a fingerprint')
    catalog = (catalog[:-2].rstrip()
               + b' /%s (%s) >>' % (_FINGERPRINT_KEY.encode(), key.encode('ascii')))
    trailer = re.sub(rb'\s*/Prev\s+\d+', b'', trailer)
    trailer = trailer[:-2].rstrip() + b' /Prev %d >>' % xref
    gap = b'' if data.endswith((b'\n', b'\r')) else b'\n'
    offset = len(data) + len(gap)
    obj = b'%d %d obj\n%s\nendobj\n' % (number, generation, catalog)
    # Each entry of the table is 20 bytes: offset, generation, `n`, and a
    # space before the newline that makes up the two-byte line end.
    table = b'xref\n%d 1\n%010d %05d n \n' % (number, offset, generation)
    with open(pdf, 'ab') as f:
        f.write(gap + obj + table + b'trailer\n' + trailer
                + b'\nstartxref\n%d\n%%%%EOF\n' % (offset + len(obj)))


def _stored_key(pdf):
    """The fingerprint a PDF written by `save` carries in its catalog, or
    None: for a file that is missing, was written another way (an earlier
    figtools kept the key in the document information), or carries the key
    more than once, none of which can be taken as current."""
    try:
        data = pdf.read_bytes()
    except FileNotFoundError:
        return None
    if len(_FINGERPRINT_ENTRY.findall(data)) != 1:
        return None
    try:
        _, _, _, start, end, _ = _pdf_catalog(data)
    except ValueError:
        return None
    found = _FINGERPRINT_ENTRY.search(data, start, end)
    return found[1].decode('ascii') if found else None


def _png_key(key, dpi):
    """The fingerprint of the PNG drawn with its PDF, whose fingerprint is
    `key`, at `dpi` dots per inch."""
    return hashlib.sha256(json.dumps([key, 'png', float(dpi)]).encode()).hexdigest()


_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def _stored_png_key(png):
    """The fingerprint a PNG written by `save` carries in a text chunk under
    the PDF's key, or None for a file that is missing, is no PNG, carries
    none or carries it more than once. The text chunks matplotlib writes
    come before the image data, where the reading stops."""
    try:
        data = png.read_bytes()
    except FileNotFoundError:
        return None
    if not data.startswith(_PNG_SIGNATURE):
        return None
    found, i = [], len(_PNG_SIGNATURE)
    while i + 8 <= len(data):
        size, kind = int.from_bytes(data[i:i + 4], 'big'), data[i + 4:i + 8]
        if kind in (b'IDAT', b'IEND'):
            break
        if kind == b'tEXt':
            keyword, _, text = data[i + 8:i + 8 + size].partition(b'\0')
            if keyword == _FINGERPRINT_KEY.encode():
                found.append(text)
        i += 12 + size   # length, type, data and checksum
    if len(found) != 1 or not re.fullmatch(rb'[0-9a-f]{64}', found[0]):
        return None
    return found[0].decode('ascii')


# The files of the working directory a notebook cell's code is looked for in:
# scripts an editor runs cell by cell, and documents holding Python chunks.
_DOCUMENT_SUFFIXES = ('.py', '.qmd')


def _in_package(frame):
    """Whether a stack frame runs figtools' own code."""
    name = frame.f_globals.get('__name__', '')
    return name == __name__ or name.startswith(__name__ + '.')


def _origin(frame):
    """Where `frame` runs, for `_resolve` to place: ('file', path, line) for
    a script or module, ('cell', the cell's lines, line) for a notebook
    cell, or None for code with no file, such as a string run by `exec`.

    A notebook cell is compiled from text under a temporary file's name, its
    lines counted from the top of the cell, so its place in the document it
    came from is looked up later, by `_resolve`.
    """
    if frame is None or frame.f_lineno is None:
        return None
    name, line = frame.f_code.co_filename, frame.f_lineno
    entry = linecache.cache.get(name)
    if entry is not None and len(entry) == 4 and entry[1] is None:
        # Source registered as text with no modification time, as IPython
        # registers each cell it runs, whether or not a file of that name
        # exists: the debugger writes cells out under the same name.
        return 'cell', entry[2], line
    if os.path.isabs(name) and os.path.isfile(name):
        return 'file', Path(name), line
    return None


def _resolve(origin):
    """An `_origin` as an absolute path and a 1-based line, or None when they
    cannot be known for certain, since a wrong record is worse than none: a
    cell is placed in its document by `_cell_source`."""
    if origin is None:
        return None
    kind, where, line = origin
    return _cell_source(where, line) if kind == 'cell' else (where, line)


def _caller():
    """The file and line that called `save`, from the first stack frame
    outside figtools (see `_resolve`)."""
    frame = sys._getframe(1)
    while frame is not None and _in_package(frame):
        frame = frame.f_back
    return _resolve(_origin(frame))


# The figure hook `setup` adds to matplotlib's, which pyplot calls with every
# figure it creates (`plt.figure`, `plt.subplots`, `panels`).
_CREATION_HOOK = f'{__name__}:_note_creation'

# Where each figure was created, as `_origin` gives it, for the `created:`
# line of its companion. Kept beside the figures rather than on them: the
# fingerprint pickles the figure, so a line number stored on it would rewrite
# the figure's PDFs whenever code above the figure moved.
_created = weakref.WeakKeyDictionary()


@cache
def _library_roots():
    """The folders of Python's standard library, resolved, as `_in_library`
    compares them."""
    paths = sysconfig.get_paths()
    return {os.path.normcase(os.path.realpath(paths[k])) for k in ('stdlib', 'platstdlib')
            if paths.get(k)}


def _in_library(frame):
    """Whether a stack frame runs library code rather than the user's:
    figtools, matplotlib, any installed package, Python's standard library
    or a frozen module."""
    if _in_package(frame):
        return True
    if frame.f_globals.get('__name__', '').split('.')[0] in ('matplotlib', 'mpl_toolkits'):
        return True
    name = frame.f_code.co_filename
    return name.startswith('<frozen ') or _is_library_file(name)


def _is_library_file(name):
    """Whether a file belongs to an installed package, told by a
    `site-packages` or `dist-packages` folder in its path, which holds
    however the environment is reached, as through a link to a shared cache;
    or to the standard library, told by its folder, both resolved."""
    if {'site-packages', 'dist-packages'} & {p.lower() for p in Path(name).parts}:
        return True
    real = os.path.normcase(os.path.realpath(name))
    return any(real.startswith(root + os.sep) for root in _library_roots())


def _hold_layout(fig):
    """Have a figure without a layout engine keep the axes boxes placed by
    hand (`layout='none'`), by giving it the engine that does nothing.

    Writing an image of a figure, by `save`, `savefig` or a notebook
    displaying it, switches the engine off and then puts it back. Matplotlib
    puts "none" back by reading the default, which `setup` points at
    constrained layout, so every later draw would lay the boxes out anew.
    An engine is put back as itself.
    """
    if fig.get_layout_engine() is None:
        fig.set_layout_engine(PlaceHolderLayoutEngine(adjust_compatible=True,
                                                      colorbar_gridspec=True))


def _note_creation(fig):
    """Note where `fig` is being created: the innermost frame of the user's
    code, past figtools, matplotlib and every other library, so that a
    figure `panels` or a library such as pandas creates for the user is
    placed at the user's call. Run by pyplot through matplotlib's figure
    hooks (`setup` adds it). Only the frame's place is kept; `save` looks a
    notebook cell up in its document when it writes the companion.

    The figure's layout is held here too (`_hold_layout`), since a notebook
    may display the figure, or the code write it with `savefig`, before
    `save` is called."""
    _hold_layout(fig)
    frame = sys._getframe(1)
    while frame is not None and _in_library(frame):
        frame = frame.f_back
    origin = _origin(frame)
    if origin is not None:
        _created[fig] = origin


def _source_lines(text):
    """A file's lines as Python numbers them, which `str.splitlines` does
    not: it also breaks at form feeds and other characters a string may
    hold. Trailing whitespace is dropped, so that it decides no match."""
    return [line.rstrip() for line in re.split(r'\r\n|\r|\n', text)]


def _cell_source(cell, line):
    """The document and line of line `line` of a notebook cell whose source
    is `cell`, a list of lines: where the cell's lines appear as one
    contiguous block in a script or document of the working directory
    (`_DOCUMENT_SUFFIXES`). None unless they appear exactly once, in a
    single file, since a block found twice, or in a file that could not be
    read, could be either copy."""
    block = _source_lines(''.join(cell))
    while block and not block[-1]:
        block.pop()
    if not block or not 1 <= line <= len(block):
        return None
    found = []
    for doc in Path.cwd().iterdir():
        if doc.suffix not in _DOCUMENT_SUFFIXES or not doc.is_file():
            continue
        try:
            lines = _source_lines(doc.read_text(encoding='utf-8', errors='replace'))
        except OSError:
            return None
        found += [(doc, i + line) for i in range(len(lines) - len(block) + 1)
                  if lines[i] == block[0] and lines[i:i + len(block)] == block]
        if len(found) > 1:
            return None
    return found[0] if found else None


def _recorded_path(source, folder):
    """`source` as a companion in `folder` records it: relative to that folder,
    with forward slashes, or absolute where no relative path exists, as on
    another drive. Both are resolved first, so that a folder reached
    through a junction or link and a file reached by its real path still
    give the path between them that holds from either spelling."""
    source, folder = os.path.realpath(source), os.path.realpath(folder)
    try:
        path = os.path.relpath(source, folder)
    except ValueError:
        path = source
    return Path(path).as_posix()


def save(fig, path, targets=None, widths=None, digest=None, png=None):
    """Write `path`.pdf for the paper and `path`_<target>.pdf for the rest.

    Each PDF is exactly its target's physical width, its height keeping the
    figure's aspect ratio. The figure is re-rendered at that size, letting
    the deferred label placement re-solve for it, and written whole rather
    than cropped to its content, so figures built alike come out the same
    size. `save` refuses to write any variant whose labels collide or whose
    text runs off the figure: a bad figure on disk outlives the session
    that could have noticed it. The figure is restored to its on-screen size
    afterwards.

    `path` names the files without an extension. A final '.pdf' is dropped;
    the extension of any other format matplotlib saves to ('.png', '.pgf',
    '.svgz') is an error, since PDFs are written, and PNGs beside them only
    through `png`; any other suffix ('fig.v2') is part of the name.

    `png`, a resolution in dots per inch such as 150, also writes a PNG
    beside each PDF, `path`.png and `path`_<target>.png, drawn with it at
    the same size, for a page that shows images rather than PDFs: a
    Markdown note, a web page, a slide program. None, the default, writes
    none. A PNG carries in a text chunk a fingerprint like its PDF's, the
    resolution included, and is left as it is when current, as a PDF is.

    `targets` names the destinations to write. None, the default, writes
    paper and slides, then every other target `widths` names, in the order
    given. `widths` maps targets to widths in inches: a new name adds a
    target, as {'poster': 9.0} adds `path`_poster.pdf, and 'paper' or
    'slides' overrides its width in `TARGET_WIDTHS`. With `targets` given,
    each target `widths` names must be among them, so a width passed for
    a file that is not written is an error rather than ignored.

    Beside the PDFs, `save` writes a plain-text companion, `path`.digest.txt
    (see `figtools.digest.companion`): the figure's name; a line
    `source: <file>:<line>` giving where `save` was called, and one
    `created: <file>:<line>` giving where the figure was created; a line per PDF
    with its size; and the figure's digest, its plotted data, with every
    value, one per line. The PDFs and PNGs carry none of it, only their
    fingerprint (below), so a paper or a page that includes a figure
    carries none of its data, and the
    companion can be tracked in version control, where a change to the
    figure shows as a diff, while the PDFs are ignored. `digest` decides
    whether the companion holds the digest: None follows `setup`'s choice,
    on unless `setup(digest=False)`; True or False decides for this figure
    alone. Without it the companion holds the source line and says the
    digest is off.

    The source line's file is relative to the companion's folder, with
    forward slashes (absolute where no relative path exists, as on another
    drive), and the line is the 1-based line of the call; the caller is the
    first stack frame outside figtools. Code run in a notebook kernel, as an
    editor runs a script cell by cell, is placed in the `.py` or `.qmd` file
    of the working directory whose lines hold the calling cell's lines as
    one contiguous block. When the caller cannot be placed with certainty (a
    cell found in no file or more than once, code run from a string), the
    line is left out.

    After it, a line `created: <file>:<line>` gives where the figure was
    created, written the same way: the innermost line of the calling code,
    past figtools, matplotlib and other libraries, that was running when
    pyplot created the figure (`plt.figure`, `plt.subplots`, `panels`), so
    a figure drawn in a function of its own and saved in a loop is placed
    in that function. It is noted through matplotlib's figure hooks, which
    `setup` arms, so a figure created before `setup`, or other than through
    pyplot, has no such line, nor has one whose place is not known for
    certain.

    The companion is written on every call, through a temporary file, and
    only when its text differs from what the file holds other than in the
    line numbers of the call and of the creation, so rerunning unchanged
    code leaves it as it is, and so does code moved within its file: its
    lines are where the code was when the figure last changed.

    Each PDF carries, in its document catalog, which the LaTeX engines do
    not copy into a document that includes it, a fingerprint of what it was
    drawn from: the figure itself (its pickle, every artist, value, colour,
    font setting and size in it), the rcParams, the fonts matplotlib can
    find, the matplotlib and figtools versions, the target, its width, the
    digest choice and the calling file. A PDF whose fingerprint equals the
    one this call would write is current, and is left as it is, neither
    checked again nor rewritten, so rerunning a document writes only the
    figures that changed. The line of the call is not in the fingerprint,
    so code moved within its file leaves the PDF as it was, while a script
    moved or renamed rewrites it. A figure that carries code of your own, as
    one with a tick formatter you wrote does, has no fingerprint and is
    written every time, since the code may have changed; matplotlib's own
    formatters (`PercentFormatter`, a format string) leave it one. A font file
    replaced on disk under the same name is the one change to how a figure
    is drawn that the fingerprint misses. The fingerprint depends on the
    fonts of the machine that drew the figure, which is why it stays in the
    PDF and out of the companion.

    Returns the paths of the PDFs, each followed by its PNG when `png` is
    given, written now or found current; the companion's path is
    `path`.digest.txt.
    """
    # Imported here, not at the top, since the module reads GREY from this one.
    from . import digest as _digest
    if digest is not None and not isinstance(digest, bool):
        raise TypeError(f'save: digest must be None, True or False, '
                        f'not {digest!r}')
    keep_digest = _digest_on if digest is None else digest
    # A bool is an int to Python, and png=True would otherwise mean 1 dpi.
    if png is not None and (isinstance(png, bool) or not isinstance(png, (int, float))):
        raise TypeError(f'save: png is the resolution of the PNGs in dots per '
                        f'inch, such as png=150, or None for no PNG, not {png!r}')
    if png is not None and not (np.isfinite(png) and png > 0):
        raise ValueError(f'save: png must be a positive resolution in dots per '
                         f'inch, such as png=150, not {png!r}')
    path = Path(path)
    if path.suffix.lower() == '.pdf':
        path = path.with_suffix('')
    elif path.suffix.lower() in _image_suffixes():
        raise ValueError(f'save: writes PDFs, and PNGs beside them with png=, '
                         f'so give the path without an extension: '
                         f'{path.with_suffix("")} rather than {path}')
    if not path.parent.is_dir():
        raise FileNotFoundError(f'save: no such directory {path.parent}')
    widths = dict(widths or {})
    sizes = TARGET_WIDTHS | widths
    if targets is None:
        targets = ['paper', 'slides',
                   *(t for t in widths if t not in ('paper', 'slides'))]
    elif isinstance(targets, str):
        raise ValueError(f'save: targets is a sequence of names, such as '
                         f'({targets!r},), not the string {targets!r}')
    else:
        # A list, since the checks below and the writing each pass over it,
        # and a generator would be spent after the first.
        targets = list(targets)
    if not targets:
        raise ValueError('save: targets is empty, so nothing would be written')
    unknown = [t for t in targets if t not in sizes]
    if unknown:
        raise ValueError(f'save: unknown targets {unknown}; '
                         f'known: {sorted(sizes)}')
    left_out = [t for t in widths if t not in targets]
    if left_out:
        raise ValueError(f'save: widths names {left_out}, which targets '
                         f'{list(targets)} leaves out, so nothing would use '
                         f'those widths; add them to targets, or leave '
                         f'targets out to write paper, slides and every '
                         f'target widths names')
    w0, h0 = fig.get_size_inches()
    _hold_layout(fig)   # before the fingerprint, which the engine is part of
    # Taken before any resizing, from the figure as the document left it. The
    # digest is read once, from the figure as handed over, so the companion
    # is the same whether or not the PDFs were current; nothing it holds
    # depends on the size the figure is drawn at.
    fingerprint = _figure_fingerprint(fig)
    context = _write_context() if fingerprint else None
    caller = _caller()
    source = _recorded_path(caller[0], path.parent) if caller else None
    creator = _resolve(_created.get(fig))
    described = _digest.describe(fig) if keep_digest else None
    written, files = [], []
    resized = False
    try:
        for t in targets:
            w = sizes[t]
            stem = path.name + ('' if t == 'paper' else f'_{t}')
            out = path.with_name(stem + '.pdf')
            image = path.with_name(stem + '.png') if png else None
            outs = [out] + ([image] if image else [])
            files.append((out.name, w, w * h0 / w0))
            if image:
                files.append((image.name, w, w * h0 / w0, png))
            key = (_pdf_key(fingerprint, context, t, w, keep_digest, source)
                   if fingerprint else None)
            image_key = _png_key(key, png) if key and image else None
            pdf_current = key is not None and _stored_key(out) == key
            image_current = image is None or (
                image_key is not None and _stored_png_key(image) == image_key)
            if pdf_current and image_current:
                # Drawn from this same figure at this size, and checked
                # then: drawing and checking it again would give the same.
                written += outs
                continue
            resized = True
            fig.set_size_inches(w, w * h0 / w0)
            hits = collisions(fig)  # draws first, so placement re-solves
            if hits:
                what = '\n'.join(f'  panel {p} {kind:12} {msg}'
                                 for p, kind, msg in hits)
                raise RuntimeError(f'save: labels overlap or text runs off '
                                   f'the figure at the {t} size, nothing '
                                   f'written for it:\n{what}')
            # The whole figure, not the tight box `setup` sets for other
            # saves: that box crops to the drawn content and pads it, so
            # each file would miss its target width by its own amount.
            # There is nothing here for cropping to keep, since the check
            # above refuses text past the figure's edge. Passing
            # bbox_inches=None would not do: savefig reads None as the
            # rcParam. A file already current is left as it is; the PNG,
            # which carries its fingerprint as it is written, goes first.
            # The labels are held where the check above placed them (see
            # `_on_draw`), so the files show what passed.
            _writing.add(fig)
            try:
                with mpl.rc_context({'savefig.bbox': 'standard'}):
                    if not image_current:
                        fig.savefig(image, dpi=png, metadata=(
                            {_FINGERPRINT_KEY: image_key} if image_key else None))
                    if not pdf_current:
                        fig.savefig(out)
            finally:
                _writing.discard(fig)
            if key and not pdf_current:
                _mark_current(out, key)
            written += outs
    finally:
        # A figure every target found current was never resized or drawn
        # here, and is left as the document handed it over.
        if resized:
            fig.set_size_inches(w0, h0)
            _draw_quietly(fig)
    record = f'{source}:{caller[1]}' if source else None
    created = (f'{_recorded_path(creator[0], path.parent)}:{creator[1]}'
               if creator else None)
    _digest.write_companion(_digest.companion_path(path),
                            _digest.companion(path.name, record, files, described,
                                              created=created))
    return _Drawn(written)
