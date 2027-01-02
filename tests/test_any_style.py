"""The package under a style other than its own: matplotlib's default, those
of `plt.style`, settings of a user's. No test here calls `setup` but to
compare with it, or to show that it is left alone.
"""

import copy
import inspect
import pickle
import subprocess
import sys
import textwrap
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.layout_engine import (
    ConstrainedLayoutEngine,
    PlaceHolderLayoutEngine,
    TightLayoutEngine,
)

import figtools as ft
from figtools import _engine, _measure, _style

STYLES = ['default', 'ggplot', 'seaborn-v0_8-whitegrid', 'dark_background', 'bmh']


def _register(scale):
    """Have `scale` be matplotlib's linear scale, without the warning
    matplotlib 3.11 has for its own."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PendingDeprecationWarning)
        matplotlib.scale.register_scale(scale)


@pytest.fixture(autouse=True)
def _without_the_style():
    """A process that never ran `setup`, which the tests of other files,
    run before in this one, may have."""
    scale = matplotlib.scale._scale_mapping['linear']
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        _register(matplotlib.scale.LinearScale)
        yield
    plt.close('all')
    _register(scale)
    ft.set_digest(True)


@pytest.fixture(params=STYLES)
def style(request):
    with plt.style.context(request.param, after_reset=True):
        yield request.param


# --- every helper, the check and `save` ---------------------------------------

YEARS = np.arange(2000, 2025)


def _series(k):
    r = np.random.default_rng(0)
    return [(name, 100 + growth * (YEARS - 2000) + r.normal(0, 1, len(YEARS)))
            for name, growth in [('North', 1.5), ('Centre', .7), ('South', -.4), ('Islands and coast', .2)][:k]]


def _lines():
    fig, ax = plt.subplots()
    for name, y in _series(3):
        ax.plot(YEARS, y, label=name)
        ft.band(ax, YEARS, y - 3, y + 3)
    ft.refline(ax, 100, '2000 level')
    ax.set_xlabel('Year')
    ax.set_ylabel('Employment (2000 = 100)')
    ft.label_lines(ax)
    return fig


def _names_inside():
    fig, ax = plt.subplots()
    ends = []
    for name, y in _series(2):
        ax.plot(YEARS, y, label=name)
        ends.append(f'{y[-1]:.0f}')
    ft.label_lines_inside(ax)
    ft.label_lines(ax, texts=ends)
    return fig


def _both_sides():
    fig, ax = plt.subplots()
    for name, y in _series(3):
        ax.plot(YEARS, y, label=name)
    ax.tick_params(labelleft=False)
    ft.label_lines(ax, texts=['100', '101', '99'], side='left')
    ft.label_lines(ax)
    return fig


def _periods():
    fig, ax = plt.subplots()
    for name, y in _series(4):
        ax.plot(YEARS, y, label=name)
    ft.shade(ax, 2008, 2013, 'recession')
    ft.refline(ax, 2018, 'reform', axis='x')
    ft.label_lines(ax)
    return fig


def _event_study():
    fig, ax = plt.subplots()
    x = np.arange(-4, 6)
    y = np.where(x < 0, 0, .1 * x)
    ft.pointrange(ax, x, y, y - .1, y + .1)
    ft.refline(ax, 0)
    ft.refline(ax, -.5, 'tax cut', axis='x')
    ax.set_xlabel('Years since the tax cut')
    return fig


def _coefficients():
    fig, ax = plt.subplots()
    at = np.array([.3, -.1, .2, .05])
    ft.dotplot(ax, ['Mining and quarrying', 'Textiles', 'Chemicals', 'Hotels and restaurants'], at, ci=(at - .1, at + .1))
    ft.refline(ax, 0, 'no premium', axis='x')
    ax.set_xlabel('Wage premium')
    return fig


def _dots():
    fig, ax = plt.subplots()
    ft.dotplot(ax, ['Mining and quarrying', 'Textiles', 'Chemicals'], [3, 1, 2])
    return fig


def _bins():
    fig, ax = plt.subplots()
    r = np.random.default_rng(1)
    x = r.normal(size=500)
    ft.binscatter(ax, x, .5 * x + r.normal(size=500))
    ax.set_xlabel('Log size')
    return fig


def _named_scatter():
    fig, ax = plt.subplots()
    x = np.arange(8.)
    ft.label_scatter(ax, x, x + np.sin(3 * x), [f'Country {c}' for c in 'ABCDEFGH'], fit=True, note=True)
    ax.margins(.1)
    return fig


def _points():
    fig, ax = plt.subplots()
    x, y = np.random.default_rng(4).normal(size=(2, 30))
    ax.scatter(x, y, s=20)
    ft.label_points(ax, x[:5], y[:5], ['Lisbon', 'Porto', 'Braga', 'Faro', 'Beja'], avoid=list(zip(x[5:], y[5:])))
    return fig


def _panels():
    fig, axes = ft.panels(2, sharey=True)
    for ax, title in zip(axes, ('Men', 'Women')):
        drawn = [ax.plot(YEARS[:21], y[:21])[0] for _, y in _series(2)]
        ax.set_title(title)
        ax.set_xlabel('Year')
    ft.key(axes[0], [(name, line.get_color()) for name, line in zip(('North', 'Centre'), drawn)])
    return fig


def _areas():
    fig, ax = plt.subplots()
    x = np.linspace(0, 10, 60)
    ft.label_area(ax, ft.band(ax, x, 1 + .2 * x, 3 + .5 * x, color='C1'), 'the range of estimates')
    ft.label_area(ax, ft.band(ax, x, .2 + 0 * x, .5 + 0 * x, color='C2'), 'a thin one')
    ft.refcurve(ax, x, .5 * x)
    return fig


def _last():
    fig, ax = plt.subplots()
    for k in (1, 2):
        dots = ax.scatter(range(6), np.arange(6) * k)
        ft.label_last(ax, 5, 5 * k, f'group {k}', dots.get_facecolor()[0])
    return fig


def _bars():
    """Nothing of the package's in it but the check and `save`."""
    fig, ax = plt.subplots()
    ax.bar_label(ax.bar(['North', 'Centre', 'South'], [3, 5, 2]))
    ax.margins(y=.1)   # or on a slide the frame runs through the tallest bar's value
    ax.set_xlabel('Region')
    ax.set_ylabel('Share')
    return fig


FIGURES = {f.__name__.strip('_'): f for f in (
    _lines, _names_inside, _both_sides, _periods, _event_study, _coefficients, _dots, _bins, _named_scatter, _points,
    _panels, _areas, _last, _bars)}


def _companion(path):
    return path.with_name(path.name + '.digest.txt').read_text(encoding='utf-8')


@pytest.mark.parametrize('name', FIGURES)
def test_an_ordinary_figure_passes_the_check_and_is_saved_under_any_style(name, style, tmp_path):
    """At the size on screen, a paper's and a slide's, with the line of code
    that drew it, and the settings in force left as they were."""
    before = dict(matplotlib.rcParams)
    fig = FIGURES[name]()
    assert ft.collisions(fig) == []
    assert len(ft.save(fig, tmp_path / 'fig')) == 2
    text, first = _companion(tmp_path / 'fig'), inspect.getsourcelines(FIGURES[name])[1]
    assert f'test_any_style.py:{first + 1}' in text or f'test_any_style.py:{first + 2}' in text   # past a docstring
    assert '\nseries 1' in text or '\npoint' in text
    assert dict(matplotlib.rcParams) == before


def test_what_the_helpers_write_is_as_large_as_the_running_ticks(style):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    _, rule = ft.refline(ax, .5, 'half')
    line, = ft.label_lines(ax)
    fig.canvas.draw()
    tick = ax.get_xticklabels()[0].get_fontsize()
    assert line.get_fontsize() == rule.get_fontsize() == tick
    dot, = ft.label_points(ax, [.2], [.8], ['p'])
    assert dot.get_fontsize() == tick - 2


@pytest.mark.parametrize(('given', 'points'), [
    ('medium', 12), ('small', 12 * .833), ('x-large', 12 * 1.44), ('9', 9), (7.5, 7.5)])
def test_a_type_size_is_given_as_a_word_or_a_number(given, points):
    matplotlib.rcParams.update({'font.size': 12, 'xtick.labelsize': given})
    assert _style._text_size() == pytest.approx(points)


# --- colours ------------------------------------------------------------------

def _light(color):
    """The relative luminance of a colour, as the accessibility guidelines
    (WCAG) define it."""
    v = np.array(matplotlib.colors.to_rgb(color))
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4) @ (.2126, .7152, .0722)


def _contrast(a, b):
    """From 1, two colours alike, to 21, black on white. Text reads from 4.5,
    and a line is made out from 3."""
    low, high = sorted((_light(a), _light(b)))
    return (high + .05) / (low + .05)


def _grey_ink(ax):
    """What the helpers draw in grey or black, by what it is."""
    ax.plot([0, 10], [0, 10], label='a')
    rule, name = ft.refline(ax, 5, 'a rule')
    span, period = ft.shade(ax, 2, 3, 'a period')
    curve, = ft.refcurve(ax, [0, 10], [10, 0])
    band = ft.band(ax, [0, 10], [1, 1], [3, 3])
    area, = ft.label_area(ax, band, 'an area')
    point, = ft.label_points(ax, [1], [9], ['a point'])
    return {'line': [rule.get_color(), curve.get_color()], 'shade': [span.get_facecolor()],
            'text': [t.get_color() for t in (name, period, area, point)]}


def _reads(ax, back):
    ink = _grey_ink(ax)
    assert min(_contrast(c, back) for c in ink['text']) > 4.5
    assert min(_contrast(c, back) for c in ink['line']) > 3
    assert 1.1 < _contrast(*ink['shade'], back) < 1.6   # seen, and no more


@pytest.mark.parametrize('name', ['default', *plt.style.available])
def test_the_greys_read_on_the_background_of_every_style(name):
    with plt.style.context(name, after_reset=True):
        _, ax = plt.subplots()
        _reads(ax, matplotlib.rcParams['axes.facecolor'])


def test_the_greys_read_on_a_background_chosen_for_one_panel():
    fig, axes = plt.subplots(1, 4, facecolor='#102030')
    axes[0].set_facecolor('black')
    _reads(axes[0], 'black')
    axes[1].set_facecolor('none')
    _reads(axes[1], '#102030')
    axes[2].set_axis_off()   # which draws no panel
    _reads(axes[2], '#102030')
    axes[3].set_facecolor('#222222')
    _reads(axes[3].twinx(), '#222222')   # over it, with no colour of its own
    inset = axes[0].inset_axes([.5, .5, .4, .4], facecolor='white')
    _reads(inset, 'white')
    fig.set_facecolor('none')
    _reads(fig.add_subplot(facecolor='none'), 'white')   # the page


def test_on_white_the_greys_are_those_of_the_constant():
    _, ax = plt.subplots()
    ink = _grey_ink(ax)
    assert ink['line'] == [ft.GREY['rule']] * 2
    assert ink['text'] == [ft.GREY['text']] * 3 + ['black']


def test_a_grey_its_user_changed_is_drawn_as_given(monkeypatch):
    monkeypatch.setitem(ft.GREY, 'rule', '#445566')
    _, ax = plt.subplots(facecolor='black')
    ax.set_facecolor('black')
    assert ft.refline(ax, 0)[0].get_color() == '#445566'


def test_a_series_with_no_colour_given_takes_the_first_of_the_style():
    matplotlib.rcParams['axes.prop_cycle'] = matplotlib.cycler(color=['#abcdef', '#123456'])
    _, axes = plt.subplots(1, 3)
    dots = ft.dotplot(axes[0], ['a', 'b'], [1, 2])[-1]
    name = ft.label_scatter(axes[1], [1, 2], [1, 2], ['a', 'b'])[0]
    ft.binscatter(axes[2], np.arange(50.), np.arange(50.))
    matplotlib.rcParams['axes.prop_cycle'] = matplotlib.cycler(color=['red'])   # which changes none drawn
    for color in (dots.get_facecolor()[0], name.get_color(), axes[2].collections[0].get_facecolor()[0]):
        assert matplotlib.colors.to_hex(color) == '#abcdef'


# --- grids, frames and tick marks -----------------------------------------------

def _grids(ax):
    return [bool(axis.get_tick_params().get('gridOn')) for axis in (ax.xaxis, ax.yaxis)]


def test_a_dot_plot_keeps_the_grid_to_its_values_and_adds_none():
    _, (plain, asked) = plt.subplots(1, 2)
    asked.grid(True, color='red')
    for ax in (plain, asked):
        ft.dotplot(ax, ['a', 'b'], [1, 2])
    assert _grids(plain) == [False, False]
    assert _grids(asked) == [True, False]
    assert asked.xaxis.get_gridlines()[0].get_color() == 'red'
    with plt.style.context('ggplot'):
        _, ax = plt.subplots()
        ft.dotplot(ax, ['a', 'b'], [1, 2])
        assert _grids(ax) == [True, False]
        ft.grid_axis(ax, 'y')
        assert _grids(ax) == [False, True]
        assert ax.yaxis.get_gridlines()[0].get_color() == 'white'


@pytest.mark.parametrize('below', [True, 'line', False])
@pytest.mark.parametrize('axis', ['x', 'y'])
def test_a_rule_is_drawn_over_the_grid_line_at_its_value(axis, below):
    matplotlib.rcParams.update({'axes.grid': True, 'axes.axisbelow': below, 'grid.linewidth': 3, 'grid.color': 'white'})
    fig, ax = plt.subplots(facecolor='white')
    ax.plot([0, 10], [0, 10], alpha=0)
    ft.refline(ax, 5, axis=axis, color='red', ls='-', lw=1)
    getattr(ax, f'set_{axis}ticks')([5])
    fig.canvas.draw()
    x, y = ax.transData.transform((5, 2) if axis == 'x' else (2, 5)).astype(int)
    seen = np.asarray(fig.canvas.buffer_rgba())[::-1][y - 1:y + 2, x - 1:x + 2, 1]
    assert seen.min() < 60   # red: little green in it


def test_a_rule_with_no_grid_under_it_stays_behind_the_data():
    _, ax = plt.subplots()
    assert ft.refline(ax, 5)[0].get_zorder() == .5
    assert ft.refline(ax, 5, zorder=3)[0].get_zorder() == 3


def _frame(ax, side, renderer):
    """Where the frame and its tick marks end on one side, in pixels."""
    box = ax.spines[side].get_window_extent(renderer)
    return box.x0 if side == 'left' else box.x1


@pytest.mark.parametrize('ticks', [{}, {'ytick.right': True, 'ytick.major.size': 9, 'ytick.minor.visible': True}],
                         ids=['a frame', 'tick marks too'])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_names_in_the_margin_stand_clear_of_the_frame_and_its_tick_marks(side, ticks, tmp_path):
    """Those of lines that end before the edge too, which would be printed
    across it."""
    matplotlib.rcParams.update(ticks)
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    for i, n in enumerate((25, 23, 21, 12)):
        ax.plot(YEARS[:n] if side == 'right' else YEARS[-n:], i + np.arange(n) / 50, label=f'a name {i}')
    ax.tick_params(labelleft=False)
    names = ft.label_lines(ax, side=side)
    assert ft.collisions(fig) == []
    renderer = fig.canvas.get_renderer()
    edge, panel, past = _frame(ax, side, renderer), ax.bbox, []
    for name in names:
        box = matplotlib.text.Text.get_window_extent(name, renderer)
        gap = box.x0 - edge if side == 'right' else edge - box.x1
        past.append(gap > 0)
        # Past the frame by three points, or whole within the panel.
        assert gap >= 2.9 * fig.dpi / 72 or (box.x0 > panel.x0 + 1 and box.x1 < panel.x1 - 1)
    # The second ends before the edge, by less than its name is wide.
    assert past[:2] == [True, True] and not past[3]


def test_a_name_sent_past_the_frame_keeps_its_line():
    """By a leader where the line ends well before it, and by its place among
    the others, in the order their lines end."""
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    for end, n in ((3, 25), (2, 21), (2.02, 25), (1.98, 20)):
        ax.plot(YEARS[:n], np.linspace(0, end, n), label=f'a longer name {end}')
    names = ft.label_lines(ax, wrap=None)
    assert ft.collisions(fig) == []
    assert [name.arrow_patch.get_visible() for name in names] == [False, True, False, True]
    renderer = fig.canvas.get_renderer()
    assert all(matplotlib.text.Text.get_window_extent(name, renderer).x0 > ax.bbox.x1 for name in names)
    heights = [name.get_position()[1] for name in names]
    assert heights[3] < heights[1] < heights[2] < heights[0]


def _last_dot(x=2, **kw):
    """A scatter with its last point named by `label_last`: where the name
    starts past the frame, in points, and the name."""
    fig, ax = plt.subplots()
    ax.scatter([0, 1, 2], [0, 1, 2])
    name, = ft.label_last(ax, x, 2, 'a long name', 'C0', **kw)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = matplotlib.text.Text.get_window_extent(name, renderer)
    return (box.x0 - _frame(ax, 'right', renderer)) * 72 / fig.dpi, name


@pytest.mark.parametrize('ticks', [{}, {'ytick.right': True, 'ytick.major.size': 9}], ids=['a frame', 'tick marks too'])
def test_label_last_starts_past_the_frame_unless_told_where(ticks):
    matplotlib.rcParams.update(ticks)
    gap, name = _last_dot()
    assert gap > 2.5 and not name.arrow_patch.get_visible()
    assert ft.collisions(name.figure) == []
    name.figure.set_size_inches(4.1, 3)   # placed anew at each size
    assert ft.collisions(name.figure) == []
    gap, name = _last_dot(1.8)   # well inside the panel, and too long for it
    assert gap > 2.5 and name.arrow_patch.get_visible()
    assert ft.collisions(name.figure) == []
    _, name = _last_dot(1)
    assert name.xyann == (4, 0) and not name.arrow_patch.get_visible()
    for given in ({'dx': 4}, {'dx': 6, 'dy': 2}, {'xytext': (4, 0)}):   # an offset of the caller's stays
        gap, name = _last_dot(**given)
        assert name.xyann == given.get('xytext', (given.get('dx'), given.get('dy', 0)))
        assert gap < 0 and 'label/frame' in {kind for _, kind, _ in ft.collisions(name.figure)}


def test_label_last_keeps_an_arrow_of_the_callers():
    _, name = _last_dot(1.8, arrowprops={'arrowstyle': '->', 'color': 'red'})
    assert name.arrow_patch.get_visible()
    assert name.arrow_patch.get_edgecolor()[:3] == (1, 0, 0)


def test_label_last_under_setup_writes_where_it_did():
    ft.setup()
    _, name = _last_dot()
    name.axes.spines[:].set_visible(True)
    name.figure.canvas.draw()
    assert name.xyann == (4, 0) and name.arrow_patch is None


def _written(how):
    """What the check reports of a frame through `how`, a function that
    writes on an axes, in a figure with room in its margins."""
    fig, ax = plt.subplots(layout='none')
    fig.subplots_adjust(left=.25, right=.75, bottom=.25, top=.75)
    ax.scatter([0, 1, 2], [0, 1, 2])
    how(ax)
    return [text for _, kind, text in ft.collisions(fig) if kind == 'label/frame']


def _at(x, y, words='typography', **kw):
    """Text written at a place of the panel, by its middle unless told."""
    return lambda ax: ax.text(x, y, words, **{'ha': 'center', 'va': 'center', 'transform': ax.transAxes, **kw})


@pytest.mark.parametrize(('side', 'write'), [
    ('right', lambda ax: ax.annotate('typography', (2, 2), xytext=(4, 0), textcoords='offset points')),
    ('right', _at(1, .3)), ('left', _at(0, .3)), ('top', _at(.3, 1)), ('bottom', _at(.3, 0)),
    ('right', _at(1, .3, 'two words')),       # between which it passes
    ('right', _at(1, .3, rotation=40)), ('right', _at(1, .3, clip_on=True)),
    ('right', lambda ax: ax.add_artist(matplotlib.offsetbox.AnchoredText(
        'typography', loc='center', bbox_to_anchor=(1, .5), bbox_transform=ax.transAxes, frameon=False)))])
def test_a_label_the_frame_runs_through_is_reported(side, write):
    """Whatever wrote it."""
    found, = _written(write)
    assert found.endswith(f"across the {side} line of its panel's frame; move it, or give the panel room with ax.margins")


@pytest.mark.parametrize('write', [
    _at(.97, .3, ha='right'), _at(1.01, .3, ha='left'),              # beside it
    _at(.3, 1, va='bottom'), _at(.3, 1, va='top'),                    # on it, and under it
    _at(1, .3, bbox={'facecolor': 'white', 'edgecolor': 'none'}),     # on a ground that hides it
    lambda ax: ax.legend(*ax.get_legend_handles_labels(), title='typography', loc='center', bbox_to_anchor=(1, .5)),
    lambda ax: ft.label_scatter(ax, [2.1], [1], ['typography']),      # a mark
    lambda ax: (ax.spines['left'].set_position('zero'), ax.text(0, 1.5, 'typography', ha='center')),
    lambda ax: (ax.spines['right'].set_visible(False), _at(1, .3)(ax)),
    lambda ax: (ax.spines['right'].set_linewidth(0), _at(1, .3)(ax)),
    lambda ax: (ax.spines['right'].set_edgecolor('white'), _at(1, .3)(ax)),
    lambda ax: (ax.set_axis_off(), _at(1, .3)(ax)),
    lambda ax: ax.set_title('typography', y=1, pad=-5)],              # no label
    ids=['inside', 'outside', 'on it', 'under it', 'a ground', 'a legend', 'a mark', 'a line moved in', 'none',
         'no width', 'in the colour of the page', 'no axes', 'a title'])
def test_what_no_line_of_a_frame_runs_through_passes(write):
    assert _written(write) == []


def test_a_label_over_the_frame_of_the_next_panel_is_reported():
    fig, axes = plt.subplots(1, 2, layout='none')
    axes[1].set_yticks([])
    axes[1].text(-.2, .5, 'from the right', ha='center', transform=axes[1].transAxes)
    (n, kind, text), = ft.collisions(fig)
    assert (n, kind) == (1, 'label/frame')
    assert text == "'from the right' across the right line of another panel's frame; move it"


def test_a_value_above_the_tallest_bar_needs_room_under_the_frame(tmp_path):
    fig, ax = plt.subplots(figsize=(6.4, 4))   # low enough that no version's text fits by a hair
    ax.bar_label(ax.bar(['North', 'South'], [3, 5]))
    ax.set_xlabel('Region')
    with pytest.raises(RuntimeError, match="'5' across the top line .* ax.margins"):
        ft.save(fig, tmp_path / 'fig')
    ax.margins(y=.1)
    ft.save(fig, tmp_path / 'fig')


@pytest.mark.parametrize('name', ['ggplot', 'seaborn-v0_8-darkgrid', 'fivethirtyeight', 'Solarize_Light2'])
def test_a_frame_in_the_colour_of_the_panel_or_the_page_is_no_line(name):
    with plt.style.context(name, after_reset=True):
        assert _written(_at(1, .3)) == []


def test_a_figure_of_the_packages_own_style_passes_with_a_frame_turned_on(tmp_path):
    """As it did, in the block that drew it, after it, and under `setup`, one
    made without pyplot too."""
    def drawn(fig):
        ax = fig.add_subplot()
        ax.scatter([0, 1, 2], [0, 1, 2])
        ax.spines[:].set_visible(True)
        ft.label_last(ax, 2, 2, 'a long name', 'C0')
        return fig
    with ft.style():
        inside = drawn(plt.figure())
        assert ft.collisions(inside) == []
    for fig in (inside, pickle.loads(pickle.dumps(inside)), copy.deepcopy(inside)):
        assert ft.collisions(fig) == []
    ft.save(inside, tmp_path / 'inside')
    assert [kind for _, kind, _ in ft.collisions(_last_dot(dx=4)[1].figure)] == ['label/frame']
    ft.setup()
    ft.save(drawn(plt.figure()), tmp_path / 'setup')
    ft.save(drawn(matplotlib.figure.Figure()), tmp_path / 'without pyplot')


def test_a_figure_of_the_style_is_drawn_alike_after_its_block():
    """Its names were not to heed a frame, which its author turned on."""
    with ft.style():
        fig, ax = plt.subplots()
        ax.plot([0, 10], [0, 10], label='a')
        ax.spines['right'].set_visible(True)
        name, = ft.label_lines(ax)
        fig.canvas.draw()
        place = name.get_position()
    fig.canvas.draw()
    assert name.get_position() == place


def test_a_name_stands_where_it_did_in_a_panel_with_no_frame():
    """The place `setup` gives it: the frame is what moves it."""
    def place(**spines):
        _, ax = plt.subplots(layout='constrained')
        ax.plot([0, 10], [0, 10], label='a')
        ax.spines[['left', 'right']].set_visible(False)
        ax.tick_params(length=0)
        name, = ft.label_lines(ax)
        ax.figure.canvas.draw()
        return _measure._x_frac(ax, name.get_position()[0])
    here = place()
    ft.setup()
    assert here == pytest.approx(place(), abs=1e-9)


# --- the automatic layout -------------------------------------------------------

def _plotted(fig):
    ax = fig.add_subplot() if not fig.axes else fig.axes[0]
    ax.plot([0, 1], [0, 1], label='a long name')
    return ax


NEEDS_ROOM = {
    'label_lines': ft.label_lines,
    'label_last': lambda ax: ft.label_last(ax, 1, 1, 'last', 'C0'),
    'dotplot': lambda ax: ft.dotplot(ax, ['a', 'b'], [0, 1]),
    'save': None}
NEEDS_NONE = {
    'label_lines_inside': ft.label_lines_inside,
    'refline': lambda ax: ft.refline(ax, .5, 'half'),
    'shade': lambda ax: ft.shade(ax, .2, .4, 'a period'),
    'key': lambda ax: ft.key(ax, [('a', 'C0')]),
    'label_points': lambda ax: ft.label_points(ax, [.5], [.2], ['p']),
    'collisions': lambda ax: ft.collisions(ax.figure)}


@pytest.fixture(params=NEEDS_ROOM)
def helper(request, tmp_path):
    """One that turns the layout on, taking the axes."""
    return NEEDS_ROOM[request.param] or (lambda ax: ft.save(ax.figure, tmp_path / 'fig', targets=('paper',)))


def test_a_helper_that_needs_the_margins_turns_the_layout_on_for_its_figure(helper):
    fig, other = plt.figure(), plt.figure()
    helper(_plotted(fig))
    assert isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)
    assert other.get_layout_engine() is None
    assert plt.figure().get_layout_engine() is None
    assert not matplotlib.rcParams['figure.constrained_layout.use']


@pytest.mark.parametrize('name', NEEDS_NONE)
def test_a_helper_that_does_not_leaves_the_layout_alone(name):
    fig = plt.figure()
    ax = _plotted(fig)
    box = ax.get_position().bounds
    NEEDS_NONE[name](ax)
    fig.canvas.draw()
    assert fig.get_layout_engine() is None
    assert ax.get_position().bounds == box


def _moved(ax):
    ax.set_position([.2, .2, .5, .5])
    return ax.figure


def _adjusted(fig, **kw):
    fig.subplots_adjust(**(kw or {'right': .7}))
    return fig


# A layout chosen by the figure's author, in each of the ways matplotlib has.
CHOSEN = {
    'none': lambda: plt.figure(layout='none'),
    'none, for subplots': lambda: plt.subplots(layout='none')[0],
    'none, in the old words': lambda: plt.figure(constrained_layout=False),
    'tight': lambda: plt.figure(layout='tight'),
    'compressed': lambda: plt.figure(layout='compressed'),
    'an engine': lambda: plt.figure(layout=ConstrainedLayoutEngine(w_pad=.5)),
    'an axes box': lambda: plt.figure().add_axes([.1, .2, .5, .7]).figure,
    'an axes box moved': lambda: _moved(plt.subplots()[1]),
    'margins': lambda: _adjusted(plt.subplots()[0]),
    'a space between panels': lambda: _adjusted(plt.subplots(1, 2)[0], wspace=0),
    'margins of a grid': lambda: plt.subplots(gridspec_kw={'left': .2, 'right': .6})[0]}


@pytest.mark.parametrize('choose', CHOSEN.values(), ids=CHOSEN)
@pytest.mark.filterwarnings('ignore:This figure includes Axes')   # matplotlib's own, of tight layout
def test_a_layout_the_author_chose_is_never_replaced(choose, helper):
    fig = choose()
    ax = _plotted(fig)
    fig.canvas.draw()
    engine, box = fig.get_layout_engine(), ax.get_position().bounds
    try:
        helper(ax)
    except RuntimeError as e:   # there may be too little room, which `save` says
        assert 'runs off the figure' in str(e) or "over '0.0'" in str(e)
    fig.canvas.draw()
    if engine is None:   # `save` has matplotlib keep none, by an engine that does nothing
        assert type(fig.get_layout_engine()) in (type(None), PlaceHolderLayoutEngine)
        assert ax.get_position().bounds == box
    else:
        assert fig.get_layout_engine() is engine


def test_the_choice_of_no_layout_goes_with_a_copy_of_the_figure():
    fig = plt.figure(layout='none')
    _plotted(fig)
    for other in (copy.deepcopy(fig), pickle.loads(pickle.dumps(fig))):
        ft.label_lines(other.axes[0])
        assert other.get_layout_engine() is None


def test_tight_layout_called_before_a_helper_stands():
    fig = plt.figure()
    ax = _plotted(fig)
    fig.tight_layout()
    ft.label_lines(ax)
    assert not isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)


@pytest.mark.parametrize(('setting', 'engine'), [('figure.autolayout', TightLayoutEngine),
                                                 ('figure.constrained_layout.use', ConstrainedLayoutEngine)])
def test_a_layout_the_settings_give_every_figure_stands(setting, engine, helper):
    """And one made without it, which no hook has to note, keeps none."""
    matplotlib.rcParams[setting] = True
    given, without = plt.figure(), matplotlib.figure.Figure(layout='none')
    for fig in (given, without):
        helper(_plotted(fig))
    assert type(given.get_layout_engine()) is engine
    assert type(without.get_layout_engine()) in (type(None), PlaceHolderLayoutEngine)


def test_a_colour_bar_or_a_divided_panel_is_no_choice_of_layout():
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    fig, axes = plt.subplots(1, 2)
    image = axes[1].imshow([[1, 2], [3, 4]])
    fig.colorbar(image, ax=axes)   # one of both panels, whose box matplotlib places
    _plotted(fig)
    ft.label_lines(axes[0])
    assert isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)
    fig, ax = plt.subplots()
    fig.colorbar(ax.imshow([[1, 2], [3, 4]]), cax=make_axes_locatable(ax).append_axes('right', '5%', .1))
    assert not _engine._placed_by_hand(fig)


@pytest.mark.parametrize('bar', [{}, {'location': 'bottom'}, {'shrink': .6}, {'label': 'a share'}, {'use_gridspec': False}],
                         ids=['plain', 'below', 'short', 'labelled', 'out of the grid'])
def test_a_figure_with_a_colour_bar_is_given_room_and_saved(bar, style, tmp_path):
    """Constrained layout stops with a ZeroDivisionError on a colour bar that
    matplotlib put in the grid of panels, as it does in a figure without a
    layout engine."""
    fig, ax = plt.subplots()
    fig.colorbar(ax.scatter([0, .5, 1], [0, 1, .5], c=[1, 2, 3]), ax=ax, **bar)
    ax.set_xlabel('a label')
    _plotted(fig)
    ft.label_lines(ax)   # whose name stands between the panel and the bar
    assert ft.collisions(fig) == []
    ft.save(fig, tmp_path / 'fig')


def test_two_colour_bars_beside_one_panel_are_both_kept(tmp_path):
    fig, axes = plt.subplots(1, 2)
    for values in ([1, 2], [3, 5]):
        fig.colorbar(axes[0].scatter([0, 1], [0, 1], c=values), ax=axes[0])
    place = axes[1].get_subplotspec()
    ft.save(fig, tmp_path / 'fig')
    assert ft.collisions(fig) == []
    fig.canvas.draw()
    panel, other, far, near = (ax.get_position() for ax in fig.axes)   # the bar drawn last is the nearer
    assert panel.x1 < near.x0 < near.x1 < far.x0 < far.x1 < other.x0
    assert axes[1].get_subplotspec() is place and axes[0].get_subplotspec().get_gridspec() is place.get_gridspec()


def test_a_figure_made_without_pyplot_gets_the_layout_too():
    fig = matplotlib.figure.Figure()
    ft.label_lines(_plotted(fig))
    assert isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)


@pytest.mark.parametrize(('kw', 'engine'), [({}, ConstrainedLayoutEngine), ({'layout': 'none'}, type(None)),
                                            ({'layout': 'tight'}, TightLayoutEngine),
                                            ({'gridspec_kw': {'left': .2}}, type(None))])
def test_a_row_of_panels_has_the_layout_unless_told(kw, engine):
    assert type(ft.panels(2, **kw)[0].get_layout_engine()) is engine


def test_the_margins_follow_the_names(tmp_path):
    """What the layout is turned on for: without it the name runs off the
    figure, which `save` refuses."""
    def drawn(**kw):
        fig, ax = plt.subplots(**kw)
        ax.plot([0, 1], [0, 1], label='a name too long for the margin')
        ft.label_lines(ax, wrap=None)
        return fig
    assert ft.collisions(drawn()) == []
    assert [kind for _, kind, _ in ft.collisions(drawn(layout='none'))] == ['text/edge']


@pytest.mark.parametrize('width', [4.1, 5.9, 6.1, 7])
def test_a_figure_drawn_at_one_size_is_clean_at_another(width, style):
    """Two panels of years, drawn first as on screen, kept at some widths a
    tick whose label ran off the figure."""
    fig, axes = ft.panels(2, sharey=True)
    for ax, title in zip(axes, ('Men', 'Women')):
        for _, y in _series(2):
            ax.plot(YEARS, y)
        ax.set_title(title)
        ax.set_xlabel('Year')
    fig.canvas.draw()
    w, h = fig.get_size_inches()
    fig.set_size_inches(width, h * width / w)
    assert ft.collisions(fig) == []
    boxes = [ax.get_position().bounds for ax in axes]
    fig.canvas.draw()   # which leaves the layout that passed as it is
    assert [ax.get_position().bounds for ax in axes] == [pytest.approx(box, abs=1e-3) for box in boxes]
    assert all(ax.get_in_layout() for ax in axes)


# --- where a figure was created -------------------------------------------------

def _saved(fig, path):
    fig.add_subplot().plot([0, 1], [0, 1])
    ft.save(fig, path, targets=('paper',))
    return _companion(path)


RESETS = {
    'nothing': lambda: None,
    'rcdefaults': matplotlib.rcdefaults,
    'the default style': lambda: plt.style.use('default'),
    'the settings of the file': matplotlib.rc_file_defaults,
    'a style over them': lambda: plt.style.use(['ggplot', 'dark_background']),
    'the defaults copied': lambda: matplotlib.rcParams.update(matplotlib.rcParamsDefault)}


@pytest.mark.parametrize('reset', RESETS.values(), ids=RESETS)
def test_the_companion_says_where_a_figure_was_created(reset, tmp_path):
    reset()
    fig = plt.figure()
    line = inspect.currentframe().f_lineno - 1
    assert f'test_any_style.py:{line}\n' in _saved(fig, tmp_path / 'fig').split('created: ')[1]


def test_contexts_leave_the_note_of_creation_armed(tmp_path):
    with matplotlib.rc_context({'font.size': 8}), plt.style.context('ggplot', after_reset=True):
        inside = plt.figure()
    with ft.style():
        pass
    for i, fig in enumerate((inside, plt.figure())):
        assert 'created: ' in _saved(fig, tmp_path / f'fig{i}')


@pytest.mark.parametrize(('note', 'what'), [('_note_creation', 'where in the code this figure was created'),
                                            ('_note_layout', "whether this figure was made with layout='none'")])
def test_an_error_in_a_note_is_said_and_stops_no_figure(note, what, monkeypatch, tmp_path):
    """Which may have nothing to do with the package. The other note is
    still taken, and the warning points at the line that made the figure."""
    def broken(fig, frame):
        raise OSError('no such place')
    monkeypatch.setattr(_style, note, broken)
    with pytest.warns(UserWarning) as said:
        fig = plt.figure()
    (warning,) = said
    assert str(warning.message).startswith(f'figtools could not note {what} (OSError: no such place), so ')
    assert warning.filename == __file__
    assert ('created: ' in _saved(fig, tmp_path / 'fig')) == (note == '_note_layout')


def _alone(code):
    """Run code in a process of its own, where the package is not imported."""
    run = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr


def test_importing_the_package_changes_how_no_figure_looks():
    """Of the settings, only the list of hooks, and nothing of a figure: not
    its pixels, its layout or its ticks. Twice imported, it has one hook."""
    _alone('''
        import importlib, sys
        import matplotlib
        matplotlib.use('agg')
        import matplotlib.pyplot as plt, numpy as np

        def drawn(**kw):
            fig, (ax, other) = plt.subplots(1, 2, **kw)
            ax.plot(range(2000, 2017), range(17), label='a'); ax.legend()
            other.bar([1, 2], [1, 2]); other.set_xlabel('x')
            fig.canvas.draw()
            made = np.asarray(fig.canvas.buffer_rgba()).tobytes()
            return made, type(fig.get_layout_engine()), type(ax.xaxis.get_major_locator())

        sets = matplotlib.rcParams, matplotlib.rcParamsDefault, matplotlib.rcParamsOrig
        was = [drawn(), drawn(layout='none')]
        before = [dict(s) for s in sets]   # once drawn, when matplotlib has noted its backend
        scales = dict(matplotlib.scale._scale_mapping)
        import figtools
        importlib.reload(figtools)
        for old, now in zip(before, sets):
            assert {k for k in now if now[k] != old[k]} == {'figure.hooks'}
            assert len(now['figure.hooks']) == len(old['figure.hooks']) + 1
        assert matplotlib.scale._scale_mapping == scales
        assert [drawn(), drawn(layout='none')] == was
        ''')


# --- the digest, without the style ------------------------------------------------

def _line(ys=(1, 2)):
    fig, ax = plt.subplots()
    ax.plot(range(len(ys)), ys)
    return fig


def _holds_values(fig, path, **kw):
    ft.save(fig, path, targets=('paper',), **kw)
    return 'digest: off' not in _companion(path)


def test_the_digest_is_turned_off_without_the_style(tmp_path):
    """And as strictly as `setup(digest=False)` does it: a figure drawn while
    it is off, or given anything then, never has its values written."""
    before, settings = dict(matplotlib.rcParams), plt.rcParams.copy()
    left_alone, given = _line(), _line()
    ft.set_digest(False)
    assert dict(matplotlib.rcParams) == before
    drawn = _line((1, 77))
    given.axes[0].scatter([0], [77])
    assert not _holds_values(drawn, tmp_path / 'fig')
    assert _holds_values(drawn, tmp_path / 'fig', digest=True)
    matplotlib.rcdefaults()   # which takes away no more than the settings
    reset = _line((1, 77))
    sent = pickle.dumps(reset)
    ft.set_digest(True)
    plt.rcParams.update(settings)
    for fig in (drawn, given, reset, pickle.loads(sent), copy.deepcopy(drawn)):
        assert not _holds_values(fig, tmp_path / 'fig')
        assert '77' not in _companion(tmp_path / 'fig').split('file:')[1]
    for fig in (left_alone, _line()):
        assert _holds_values(fig, tmp_path / 'fig')


TURN_OFF = {'set_digest': lambda: ft.set_digest(False), 'setup': lambda: ft.setup(digest=False)}
TURN_ON = {'set_digest': lambda: ft.set_digest(True), 'setup': lambda: ft.setup(digest=True)}


@pytest.mark.parametrize('on', TURN_ON.values(), ids=TURN_ON)
@pytest.mark.parametrize('off', TURN_OFF.values(), ids=TURN_OFF)
def test_the_last_choice_of_the_digest_holds_past_a_plain_setup(off, on, tmp_path):
    def holds(fig=None):
        return _holds_values(fig or _line(), tmp_path / 'fig')

    ft.setup()
    assert holds()   # no choice made: it is on
    off()
    made_off = _line()
    ft.setup()
    assert not holds() and not holds(made_off)
    ft.setup(base=14)
    with ft.style():
        ft.setup()
        assert not holds()
    with ft.style(digest=True):
        ft.setup()
        assert holds() and not holds(made_off)
    assert not holds()
    ft.setup()
    assert not holds()
    on()
    assert holds() and not holds(made_off)   # the figure it was off for stays without
    ft.setup()
    assert holds()
    with ft.style(digest=False):
        ft.setup()
        assert not holds()
    assert holds()


def test_a_choice_of_the_digest_before_the_style_holds(tmp_path):
    """Made before `setup` is first run, in either order of the two."""
    ft.set_digest(False)
    ft.setup()
    assert not _holds_values(_line(), tmp_path / 'fig')
    ft.setup(digest=True)
    ft.set_digest(False)
    assert not _holds_values(_line(), tmp_path / 'fig')


@pytest.mark.parametrize('wrong', [None, 0, 'off'])
def test_the_digest_is_turned_on_or_off_by_true_or_false(wrong):
    with pytest.raises(TypeError, match='set_digest: on must be True or False'):
        ft.set_digest(wrong)


# --- what is the style's alone ------------------------------------------------------

def test_the_ticks_and_the_outlines_of_setup_are_not_the_helpers():
    """Without it matplotlib's own stand: ticks at halves over whole numbers,
    and bars with the outline asked for."""
    fig, ax = plt.subplots()
    bars = ax.bar([2001, 2002], [1, 2], edgecolor='k')
    ax.plot(range(2000, 2017), range(17), label='a')
    ft.label_lines(ax)
    assert type(ax.xaxis.get_major_locator()) is matplotlib.ticker.AutoLocator
    assert matplotlib.scale._scale_mapping['linear'] is matplotlib.scale.LinearScale
    assert bars[0].get_linewidth() == matplotlib.rcParams['patch.linewidth'] == 1
    hollow = ax.scatter([2005], [12], facecolors='none', edgecolors='k')
    assert ft.collisions(fig) == []
    hollow.set_linewidth(0)   # as under `setup`, where it has to be asked for
    (_, kind, _), = ft.collisions(fig)
    assert kind == 'mark/outline'


@pytest.mark.parametrize(('behind', 'reported'), [('none', True), ('white', True), ('#dddddd', False)])
def test_a_white_dot_without_its_outline_is_judged_by_what_is_behind_it(behind, reported):
    """A figure with no colour of its own is taken for white paper."""
    fig, ax = plt.subplots(facecolor=behind)
    ax.set_facecolor('none')
    ax.scatter([1, 2], [1, 2], facecolor='white', edgecolor='k', lw=0)
    assert [kind for _, kind, _ in ft.collisions(fig)] == ['mark/outline'] * reported


def test_under_setup_nothing_follows_the_background_or_another_style():
    """The package's own style is drawn as it always is, over a dark panel
    and with another style's settings put on top of it too."""
    ft.setup()
    plt.style.use('dark_background')
    _, ax = plt.subplots()
    ink = _grey_ink(ax)
    assert ink['line'] == [ft.GREY['rule']] * 2
    assert ink['text'] == [ft.GREY['text']] * 3 + ['black']
    assert ft.refline(ax, 1)[0].get_zorder() == .5
    assert ft.dotplot(plt.figure().add_subplot(), ['a'], [1])[-1].get_facecolor()[0] == pytest.approx(
        matplotlib.colors.to_rgba(ft.PALETTE[0]))


def test_the_defaults_undo_setup_for_the_helpers_too():
    """After `plt.rcdefaults()` a helper follows matplotlib's settings."""
    ft.setup()
    matplotlib.rcdefaults()
    plt.style.use('dark_background')
    _, ax = plt.subplots()
    assert ft.refline(ax, 0, 'zero')[1].get_fontsize() == 10
    _reads(ax, 'black')
