"""Placing labels when the figure is drawn.

Where a label goes depends on how large the panel turned out to be, so a
helper leaves a job with the figure (`_defer`), which every draw runs
again, and a job may move an axis limit (`_set_lim`) that is still free to
move (`_may_move`). The room in the margins is the layout engine's to make,
which a helper turns on where nobody chose a layout (`_make_room`).
"""

import warnings
import weakref
from contextlib import contextmanager

import matplotlib as mpl
import numpy as np
from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.layout_engine import PlaceHolderLayoutEngine

# Figures `save` is writing or `_layouts` is measuring, whose labels stay
# where they are (`_on_draw`). Kept beside the figures, off them, so the
# fingerprint never sees it.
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


# What `_x_reach` found on each axes, kept while the jobs of one draw run: in a
# grid of panels sharing an axis, every labelled one asks about them all.
_reached = None


# Figures being drawn by a caller that reports the names left without a place
# itself, so that the drawing does not warn of them as well.
_quiet = weakref.WeakSet()


@contextmanager
def _measurable(fig):
    """Put the Agg canvas on a figure for the length of a block when its own
    has no renderer to measure text with, as those of matplotlib's backends
    for PDF, SVG and PostScript have none.

    It gets its own back, since `savefig` without an extension writes that
    backend's format. The canvas of a window is never taken from it, and a
    bare one is `_draw_quietly`'s to replace."""
    canvas = fig.canvas
    swap = not (hasattr(canvas, 'get_renderer') or canvas.required_interactive_framework
                or type(canvas) is FigureCanvasBase)
    if swap:
        FigureCanvasAgg(fig)   # sets itself as the figure's canvas
    try:
        yield
    finally:
        if swap:
            fig.set_canvas(canvas)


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


def _layouts(fig):
    """The layouts `fig` may be drawn in, each drawn without warnings for the
    caller to measure: those it goes through as it settles (`_settling`),
    and, where the package turned its layout on (`_make_room`), those it goes
    through from the start.

    Where constrained layout settles depends on where it starts. Drawn at one
    size and then at another, as `save` draws it, a figure may keep more tick
    labels than there is room for, the last of which runs off it, where the
    same figure drawn at that size alone has fewer and is clean."""
    yield from _settling(fig)
    own = getattr(fig, '_figtools_layout', None)
    if own is not None and fig.get_layout_engine() is own:
        for ax in fig.axes:
            spec = ax.get_subplotspec()
            if spec is not None and ax.get_in_layout():
                ax.set_position(spec.get_position(ax.figure))
                ax.set_in_layout(True)   # which `set_position` takes it out of
        yield from _settling(fig)


def _settling(fig):
    """Draw `fig` without warnings, and again for as long as that moves its
    panels or their labels, pausing after each draw.

    Constrained layout measures what stands around the panels as the last
    draw left it. Where that depends on the panel's own size, as beside one
    with an equal aspect (a heatmap, a map, a 3D panel), each draw brings it
    nearer, in up to nine: read after the first, a row's name ran off the
    figure that the file showed whole. Elsewhere the first is the good one
    and the row's name creeps off the edge, or the layout swings for good. Any
    will do, as `save` holds the one that passed.

    Every other draw only measures: nothing is rendered, which for a large
    scatter takes most of the time, and no label placed."""
    _draw_quietly(fig)
    yield
    renderer = _renderer(fig)

    def places():
        """Where the panels and their texts are, in pixels."""
        return np.array([box.extents for ax in fig.axes
                         for box in (ax.bbox, *(t.get_window_extent(renderer) for t in ax.texts if t.get_visible()))])

    for _ in range(6):
        before = places()
        _writing.add(fig)
        try:
            with renderer._draw_disabled():
                fig.draw(renderer)
        finally:
            _writing.discard(fig)
        _draw_quietly(fig)
        after = places()
        if after.shape == before.shape and not np.nanmax(np.abs(after - before), initial=0) > 0.1:
            return
        yield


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


# The figure hook `setup` adds to matplotlib's, which pyplot calls with every
# figure it creates.
_STYLE_HOOK = f'{__name__}:_take_style'


def _take_style(fig):
    """Mark a figure as one created under the package's own style, for the
    check to know it by once the block that drew it is over (`_own_style`),
    and hold its layout if it was made without one (`_hold_layout`)."""
    fig._figtools_styled = True
    _hold_layout(fig)


def _styled():
    """Whether the package's own style is in force: `setup` has run, or a
    `style` block is open. The hook it arms says so, since it comes and goes
    with the style's other settings: `plt.rcdefaults()` and leaving a block
    take both away, and a style put on top of it leaves both."""
    return _STYLE_HOOK in mpl.rcParams['figure.hooks']


def _own_style(fig):
    """Whether a figure is of the package's own style: created under it, or
    read under it, as one made without pyplot, which no hook sees."""
    return getattr(fig, '_figtools_styled', False) or _styled()


def _make_room(fig):
    """Turn on matplotlib's constrained layout for a figure nobody chose a
    layout for, so that what stands in its margins fits at every size it is
    drawn at: under matplotlib's own settings there is no layout engine, and
    the margins are shares of the figure, whatever stands in them.

    Left alone is a figure with an engine of its own, one made without
    (`_note_layout`) and one whose boxes were placed by hand
    (`_placed_by_hand`). So is one without an engine where the settings in
    force give every figure one, as those of `setup` do: it was made so on
    purpose."""
    chosen = (fig.get_layout_engine() is not None or getattr(fig, '_figtools_no_layout', False)
              or mpl.rcParams['figure.constrained_layout.use'] or mpl.rcParams['figure.autolayout'])
    if not (chosen or _styled() or _placed_by_hand(fig)):
        _free_color_bars(fig)
        fig.set_layout_engine('constrained')
        fig._figtools_layout = fig.get_layout_engine()   # the package's, for `_layouts`


def _free_color_bars(fig):
    """Take each colour bar out of the grid of panels, where matplotlib puts
    it in a figure without a layout engine: it cuts the panel's place in two,
    and gives the bar a row between two of no height, by which constrained
    layout divides. Left are a panel with its place whole and a bar that says
    which panel it is of, as where the bar is drawn under constrained layout,
    which puts it past whatever hangs in the panel's margin."""
    bars = [ax for ax in fig.axes if hasattr(ax, '_colorbar_info') and ax.get_subplotspec() is not None]
    for bar in bars:
        (panel,) = bar._colorbar_info['parents']
        if bar not in panel._colorbars:   # matplotlib 3.9 tells the panel of those outside the grid alone
            panel._colorbars.append(bar)
    for bar in reversed(bars):   # of two beside one panel, the last cut what the first had left
        (panel,) = bar._colorbar_info['parents']
        panel.set_subplotspec(bar.get_subplotspec().get_gridspec()._subplot_spec)
        bar._subplotspec = None


def _note_layout(fig, frame):
    """Mark a figure created with `layout='none'`, of which matplotlib keeps
    no record: it has no engine, as one for which nothing was said. What was
    said is read from `frame`, that of the `plt.figure` creating it."""
    given = frame.f_locals['kwargs']
    if given.get('layout') == 'none' or (given.get('layout') is None and given.get('constrained_layout') is False):
        fig._figtools_no_layout = True


def _placed_by_hand(fig):
    """Whether the boxes of a figure's axes were placed by hand: one of them
    was given its box (`fig.add_axes`, `ax.set_position`), or the margins were
    set, those of the figure (`subplots_adjust`) or of a grid (`gridspec_kw`).
    A colour bar, and what `axes_grid1` puts beside a panel, say nothing: the
    code that made them placed them."""
    sides = 'left', 'right', 'bottom', 'top'
    for ax in fig.axes:
        if hasattr(ax, '_colorbar_info') or ax.get_axes_locator() is not None:
            continue
        spec = ax.get_subplotspec()
        if spec is None or not ax.get_in_layout():   # which `set_position` takes it out of
            return True
        grid = spec.get_topmost_subplotspec().get_gridspec()
        if any(getattr(grid, side) is not None for side in sides):
            return True
    return any(getattr(f.subplotpars, name) != mpl.rcParams[f'figure.subplot.{name}']
               for f in {fig, *(ax.figure for ax in fig.axes)} for name in (*sides, 'wspace', 'hspace'))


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
        fig._figtools_held = fig.get_layout_engine()   # not what `tight_layout()` leaves (`_fitted_once`)
