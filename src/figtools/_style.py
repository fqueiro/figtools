"""The package's own style, and what a helper takes from any other.

The palette, the greys, the type sizes and the ticks, which `setup` and
`style` turn on; the size, the greys and the colour a helper draws in, read
from the style in force; the choice of whether companions hold their
figure's digest; and the hook that notes where each figure is created.
"""

import contextlib
import gc
import importlib.metadata
import sys
import warnings
import weakref

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from ._engine import _STYLE_HOOK, _note_layout, _styled
from ._measure import _background, _same_place
from ._origin import _note_creation

__version__ = importlib.metadata.version('figtools')


# Neutral greys for non-data ink. Nothing structural is drawn in a palette
# colour, so colour always means "this is a data series". They are for a
# white background; `_grey` gives those for another.
GREY = {'rule': '0.45', 'grid': '0.88', 'text': '0.35', 'shade': '0.93'}


# The greys as the package has them, to tell an entry its user changed.
_OWN_GREY = dict(GREY)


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


# Whether companions hold their figure's digest: the last choice made, by
# `setup` or `set_digest`, which `save` follows unless told otherwise.
_digest_on = True


# The figure hook the package adds to matplotlib's as it is imported, which
# pyplot calls with every figure it creates (`plt.figure`, `plt.subplots`,
# `panels`).
_CREATION_HOOK = f'{__name__}:_on_creation'


def _on_creation(fig):
    """Take note of a figure pyplot is creating: where in the code, for its
    companion's `created:` line, whether it is to have no layout engine, and
    that the digest is off, if it is. A note that cannot be taken is left
    out with a warning that says which, why and what follows from it."""
    if not _digest_on:
        _keep_values_out(fig)
    frame = sys._getframe(1)
    for take, what, then in (
            (_note_layout, "whether this figure was made with layout='none'",
             'a label helper or save may turn constrained layout on for it'),
            (_note_creation, 'where in the code this figure was created',
             'its companion will have no created: line')):
        # Run for every figure of the process, most of which may have nothing
        # to do with the package, so an error here must not stop one from
        # being drawn, whatever it is.
        try:
            take(fig, frame)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f'figtools could not note {what} ({type(e).__name__}: {e}), so {then}; '
                          'the figure is drawn as it would be', stacklevel=3)


def _arm_creation_hook():
    """Add `_CREATION_HOOK` to matplotlib's figure hooks, once: to those in
    force, and to the two sets of defaults that `plt.rcdefaults()`,
    `plt.style.use('default')` and `mpl.rc_file_defaults()` go back to, which
    would otherwise take it away. In new lists: `rc_context` keeps a shallow
    copy, so an entry appended in place would show in what it puts back."""
    for params in (mpl.rcParams, mpl.rcParamsDefault, mpl.rcParamsOrig):
        if _CREATION_HOOK not in params['figure.hooks']:
            params['figure.hooks'] = [*params['figure.hooks'], _CREATION_HOOK]


def _keep_values_out(fig):
    """Mark `fig` as one that may hold confidential data, which `save` heeds
    wherever it saves it: the block or the cell that drew them may be over by
    then. The mark is on the figure, not beside it, so a copy and a figure
    sent back by another process carry it too."""
    fig._figtools_digest_off = True


# The figures there were when the digest was turned off, each with what it
# held then (`_holdings`).
_held_before = weakref.WeakKeyDictionary()


def _figures():
    """Every figure in memory, whoever made it. Pyplot knows only those still
    open, and a notebook closes each once it has shown it; a figure made by
    matplotlib's own class, unpickled or copied it never knew."""
    return [o for o in gc.get_objects() if issubclass(type(o), mpl.figure.Figure)]


def _turn_digest(on):
    """Set whether companions hold the digest. Of the figures there are while
    it is off, those left as they were lose nothing, and any other is marked
    as one that may hold confidential data (`_keep_values_out`).

    All are marked at first, and the mark is taken off in the end from those
    found unchanged, so whatever leaves the process or is copied meanwhile
    carries it, and so does a figure that could not be read."""
    global _digest_on
    if on == _digest_on:
        return
    # Imported here for the reason `save` gives.
    from .digest import _holdings
    if not on:
        _digest_on = False
        for fig in _figures():
            if not getattr(fig, '_figtools_digest_off', False):
                _held_before[fig] = _holdings(fig)
                _keep_values_out(fig)
        return
    for fig in _figures():
        before = _held_before.get(fig)
        if before is not None and before == _holdings(fig):
            del fig._figtools_digest_off
        else:
            _keep_values_out(fig)
    _held_before.clear()
    _digest_on = True


def set_digest(on):
    """Choose whether the companion `save` writes beside each figure holds the
    figure's digest, its plotted data (see `figtools.digest`), under any
    style: `set_digest(False)` before creating figures of confidential data,
    `set_digest(True)` for the values again.

    It is the choice `setup(digest=...)` makes, without the style, and as
    strict: a figure created while the digest is off, or given anything then,
    is saved without its values also after it is turned on again. `setup` says
    what goes unseen. The digest is on until a choice is made, and the last
    one made holds, by `set_digest` or by `setup(digest=...)`: a `setup()`
    that says nothing of the digest keeps it. So the values come back by
    `set_digest(True)` or `setup(digest=True)` alone. `save(..., digest=...)`
    decides for one figure. Either keeps the values out of the companion
    alone: the PDF still draws each point at its exact place.
    """
    if not isinstance(on, bool):
        raise TypeError(f'set_digest: on must be True or False, not {on!r}')
    _turn_digest(on)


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
    """The running text size, that of the tick labels, in points: from the
    live rcParams, so that what the helpers write follows the style in force,
    `setup(base=...)` or any other. One given as a word ('medium'), as
    matplotlib's own is, is a share of `font.size`."""
    size = mpl.rcParams['xtick.labelsize']
    return float(mpl.font_manager.FontProperties(size=size).get_size_in_points())


def _on_dark(background):
    """Whether a background, as `_background` gives it, is nearer black than
    white to the eye, which sees more light in green than in red or blue."""
    return bool(background @ (0.299, 0.587, 0.114) < 0.5)


def _grey(ax, name):
    """The entry of `GREY` under `name`, as it is to be drawn on `ax`.

    The entries are for a white panel, each a share of the way from white to
    black. On another panel it is that share of the way from the panel's
    colour to black, and from a dark one to white, so that a shaded period
    shows on a grey panel and a rule's name reads on a black one. An entry is
    drawn as it stands under the package's own style, which is a white one,
    and where its user has changed it."""
    grey = GREY[name]
    if _styled() or grey != _OWN_GREY[name]:
        return grey
    back = _background(_same_place(ax))
    if (back == 1).all():
        return grey
    share, end = 1 - float(grey), 0.0
    if _on_dark(back):
        # A little more, above all for the faintest: screens and projectors
        # show less between two dark tones than between two light ones.
        share, end = share ** 0.8, 1.0
    return mpl.colors.to_hex(back + (end - back) * share)


def _ink(ax):
    """The colour of words on `ax` that belong to no series: black, or white
    on a dark panel. Black under the package's own style, as in `_grey`."""
    return 'white' if not _styled() and _on_dark(_background(_same_place(ax))) else 'black'


def _series_color():
    """The colour of a single series whose caller names none: the first of
    the style in force, which for the package's own is the palette's."""
    return PALETTE[0] if _styled() else mpl.colors.to_hex('C0')


def _whole(a):
    """Whether each value of `a` is a whole number, but for the rounding left
    by the sums that place a bar. Near 0 none is allowed: a value is small
    there, not rounded."""
    return np.isclose(a, np.round(a), rtol=1e-11, atol=0)


def _bar_numbers(calls):
    """The numbers the bars of each call of `bar` stand for, from their edges
    along the axis they stand on, a (left, right) pair per call.

    That is the middle of a bar, or an edge where the edges are whole and the
    middles are not: a histogram's bins, bars drawn with `align='edge'`. Bars
    of several calls side by side stand for the number they are grouped at,
    though few of them, or none, stand on it: each call steps by whole
    numbers, and they differ in how far off them they stand. Calls that do
    not differ in it are no group, as bars at the middle of each class of
    five, 2.5 and 7.5, stacked.
    """
    middles = [(left + right) / 2 for left, right in calls]
    offs = [m[0] % 1 if len(m) > 1 and _whole(m - m[0]).all() else None for m in middles]
    steps = [off for off in offs if off is not None]
    grouped = len(steps) > 1 and np.ptp(steps) > 1e-6
    for (left, right), middle, off in zip(calls, middles, offs, strict=True):
        whole = next((v for v in (middle, left, right) if _whole(v).all()), None)
        if whole is not None:
            yield np.round(whole)
        else:
            yield np.round(middle) if grouped and off is not None else middle


def _axis_data(axis):
    """Every value plotted against `axis`, artist by artist, in each of the
    axes that share it, which show one set of ticks.

    Only artists drawn in data coordinates count. The rules from
    `axhline`/`axvline` are drawn in a blended transform (see `_data_lines`)
    and shaded bands are loose patches, so furniture at 2020.5 is not evidence
    that the axis carries halves. Read are the lines, the collections, the
    names of `label_scatter` and the bars: their base and end along the one
    axis, and along the other the numbers they stand for (`_bar_numbers`),
    which also places what is drawn on a bar, such as its error bar. An
    outline (`fill`, a step histogram) counts when it is whole, and may be
    furniture when it is not. An axes built from anything else says nothing.
    """
    i = 0 if axis.axis_name == 'x' else 1
    shared = axis.axes.get_shared_x_axes() if i == 0 else axis.axes.get_shared_y_axes()
    sharing = shared.get_siblings(axis.axes)
    standing = []   # in any of them, as bars may be grouped across twin axes
    for c in [c for ax in sharing for c in ax.containers]:
        # A bar drawn on 3D axes is no rectangle, and has no edges to read.
        bars = [r for r in c if isinstance(r, mpl.patches.Rectangle)]
        if not isinstance(c, mpl.container.BarContainer) or not bars:
            continue
        start, length = np.array([(r.get_x(), r.get_width()) if i == 0 else
                                  (r.get_y(), r.get_height()) for r in bars], float).T
        if c.orientation == ('vertical', 'horizontal')[i]:
            drawn = np.isfinite(start + length)
            if drawn.any():
                standing.append((start[drawn], (start + length)[drawn]))
        else:
            yield start
            yield start + length
    yield from _bar_numbers(standing)
    on_bars = np.round([m for a, b in standing for m in (a + b) / 2], 6)

    def off_bars(v):
        return v[~np.isin(np.round(v, 6), on_bars)] if len(on_bars) else v

    for ax in sharing:
        for ln in ax.lines:
            if ln.get_transform() is ax.transData:
                xy = ln.get_xdata(orig=False), ln.get_ydata(orig=False)
                yield off_bars(np.asarray(xy[i], float))
        for coll in ax.collections:
            if coll.get_offset_transform() is ax.transData:
                off = np.ma.filled(np.ma.asarray(coll.get_offsets(), float), np.nan)
                if off.ndim == 2 and len(off):
                    yield off_bars(off[:, i])
            if coll.get_transform() is ax.transData:
                for p in coll.get_paths():
                    if len(p.vertices):
                        yield off_bars(p.vertices[:, i])
        yield np.array([t.xy[i] for t in ax.texts if getattr(t, '_figtools_mark', False)], float)
        for pa in ax.patches:
            if (type(pa) is mpl.patches.Polygon and pa.get_data_transform() is ax.transData
                    and _all_whole([pa.get_xy()[:, i]])):
                yield pa.get_xy()[:, i]


def _all_whole(arrays):
    """True when every value in `arrays` is a whole number, and there is at
    least one to judge by."""
    seen = False
    for a in arrays:
        a = np.asarray(a, float)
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


def setup(base=BASE_SIZE, digest=None):
    """Apply the package's own style, inspired by Kieran Healy's *Data
    Visualization*. Call once per document, before any figure.

    Nothing else in the package needs it: without it the helpers, the check
    and `save` work under whatever style is in force, matplotlib's default,
    one of `plt.style.use` or settings of your own, and take their type size,
    greys and colours from it. What is described here is this style's alone,
    the ticks and the missing outlines below included.

    `base` is the one typographic parameter. Titles and axis labels, those
    of the whole figure included, are set at `base`; ticks, line labels, key
    entries and the notes a helper writes all sit half a point below it,
    resolved from the live rcParams by every helper, so the two sizes move
    together and nothing can drift apart element by element. Text written
    with matplotlib's own `ax.text` or `ax.annotate` comes out at `base`.
    The one exception is the names `label_points` and
    `label_scatter` print at scatter points, two points below the running
    size, since many of them have to fit inside the panel. Scale a whole
    document (a slide deck, a poster) by changing `base`, never by touching
    individual elements.

    Bars, areas and the dots of a scatter are drawn without an outline. What
    is an outline and nothing else (a hollow dot or bar, `histtype='step'`,
    the '->' arrow of an annotation) therefore needs its width given, `lw=1`,
    or `'lw': 1` in `arrowprops`; without one nothing of it shows, and
    `collisions` and `save` say so.

    `digest` decides whether the companion `save` writes beside each figure
    holds the figure's digest, its plotted data (see `figtools.digest`). The
    digest holds the plotted values themselves, the observations of a
    scatter included, so pass `digest=False` before creating figures of
    confidential data (`set_digest(False)` under another style). Left out,
    it stays as it was: on, unless it was turned off before, here or by
    `set_digest`, so that running `setup()` again, as in a later cell of a
    notebook, writes no confidential values. `digest=True` turns it on again.

    A figure created while it is off is saved without its values, also once
    it is on again or outside the `style` block that drew it, and so is one
    created before and given anything then: a series, in an inset too, other
    data for a line, a title, a name on a tick. It may be closed by then, as
    a notebook closes each figure it has shown. A figure left alone keeps its
    values, though it was drawn or saved meanwhile.
    `save(..., digest=...)` decides for one figure, and `digest=False` is
    needed there for what goes unseen: data read while the digest is off and
    plotted later, a figure drawn by another process in which it was on, and
    one made without pyplot (`matplotlib.figure.Figure()`), or opened from a
    pickle, that is pickled while it is off and opened after.
    Either keeps the values out of the companion alone: the PDF still draws
    each point at its exact place, where a program can read it back. For
    observations that must not be published, plot means of bins
    (`binscatter`), pass `rasterized=True` to the scatter, or publish the
    PNG alone.

    The effects reach the whole process, not only the figures the calling
    code draws: the rcParams change globally, constrained layout among them,
    which makes the room the labels in the margins need; and matplotlib's
    linear scale is replaced by one that refuses fractional ticks on
    whole-number data (see `_WholeNumberLocator`), and every axes any library
    creates afterwards gets it. `style` applies the same inside a `with`
    block and undoes it on leaving.

    The greys and the palette are made for a white background. Under this
    style they are drawn as they stand on any other, such as that of
    `plt.style.use('dark_background')` or a panel coloured by hand; for
    figures on a dark ground leave the style out.
    """
    if digest is not None:
        if not isinstance(digest, bool):
            raise TypeError(f'setup: digest must be True, False or None, which keeps it as it is, not {digest!r}')
        _turn_digest(digest)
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
        'figure.titlesize': base,
        'figure.labelsize': base,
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
        # No outline on bars, areas and dots, which their fill already ends.
        # One that has no fill needs a width of its own (`lw=1`), and so does
        # an arrow drawn as a line: without it nothing of it shows, which
        # `collisions` reports.
        'patch.linewidth': 0,
        'axes.prop_cycle': mpl.cycler(color=PALETTE),

        # Legends, for the rare figure that still needs one, where neither
        # direct labels nor `key` suit.
        'legend.frameon': False,
        'legend.handlelength': 1.4,
        'legend.borderaxespad': 0.2,

        # What is noted of each figure as it is created (`_on_creation`),
        # which importing the package armed and other settings may have taken
        # away; and that it is of this style, with its layout held if it was
        # made without one (`_take_style`), since a notebook may display the
        # figure, or the code write it with `savefig`, before `save` is
        # called. Once, however often `setup` runs, and in a new list:
        # `rc_context` keeps a shallow copy, so an entry appended in place
        # would outlive `style`.
        'figure.hooks': [*(h for h in mpl.rcParams['figure.hooks']
                           if h not in (_CREATION_HOOK, _STYLE_HOOK)),
                         _CREATION_HOOK, _STYLE_HOOK],
    })


@contextlib.contextmanager
def style(base=BASE_SIZE, digest=None):
    """Apply `setup` for the length of a `with` block, then undo it.

    For code that shares a process with other plotting. On leaving the
    block the rcParams are as they were on entering it, the linear scale is
    the one registered then (matplotlib's own unless `setup` had run), and
    `save` follows the digest choice made then, except for the figures
    created in a block with `digest=False`, or given anything there, whose
    values it leaves out. `setup` says what goes unseen, such as a figure
    made by `matplotlib.figure.Figure()` that is pickled in the block and
    opened after it. Left out, `digest` stays as it is where the block opens,
    as with `setup`, so that a block that only changes the size of the type
    writes no confidential values; `digest=True` turns it on within the
    block. Draw and save the figures inside the block: settings read only
    when a figure is saved, such as the resolution of saved images, revert on
    leaving.
    """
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
        _turn_digest(choice)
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
    """Draw the grid on `axis` only ('x', 'y' or 'both'): the light one of
    `setup` under the package's own style, and under another that style's,
    with its colour and dashes."""
    if axis not in ('x', 'y', 'both'):
        raise ValueError(f"grid_axis: axis must be 'x', 'y' or 'both', "
                         f'not {axis!r}')
    ax.grid(False)
    if _styled():
        ax.grid(True, axis=axis, color=GREY['grid'], linewidth=0.6, alpha=1.0)
        ax.set_axisbelow(True)
    else:
        ax.grid(True, axis=axis)


def _has_grid(*axes):
    """Whether one of the axes given, an x-axis or a y-axis, draws its grid."""
    return any(axis.get_tick_params().get('gridOn') for axis in axes)


def _rule_layer(axis):
    """The `zorder` of a reference rule at a value of `axis`: behind the data
    and, under a style other than the package's own, over the grid lines of
    that axis, one of which would hide a rule drawn at the same value."""
    under = 0.5
    return under if _styled() or not _has_grid(axis) else max(under, axis.get_zorder()) + 0.01
