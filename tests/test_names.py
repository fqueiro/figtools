"""The names of lines that carry none themselves, from the legend that gives
them, in the label helpers, the key and the digest. The figures here are laid
out as other packages lay theirs, with matplotlib alone;
`test_other_packages.py` has the packages' own.
"""

import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import (
    AnchoredOffsetbox,
    DrawingArea,
    HPacker,
    TextArea,
    VPacker,
)
from matplotlib.patches import Patch

import figtools as ft
from figtools.digest import describe

X = [1, 2, 3]
RISE, FALL, FLAT = [1, 2, 3], [5, 4, 3.5], [6, 6, 6.2]


@pytest.fixture(autouse=True)
def _matplotlibs_own_style():
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        yield
    plt.close('all')


@pytest.fixture
def ax():
    return plt.subplots()[1]


def _unnamed(ax, *styles):
    """Lines without a name, one for each dict of settings."""
    return [ax.plot(X, y, **kw)[0] for y, kw in zip((RISE, FALL, FLAT), styles)]


def _stand_ins(ax, **styles):
    """The empty lines that carry the names, as seaborn draws them."""
    for name, kw in styles.items():
        ax.plot([], [], label=name.replace('_', ' '), **kw)


def _named(ax):
    """The names beside the lines of `ax`, by the y they are written for."""
    return {float(t.xy[1]): t.get_text() for t in ft.label_lines(ax)}


def _in_digest(ax):
    (panel,) = (p for p in describe(ax.figure)['panels'] if p.get('series'))
    return [(s['label'], s['y'][-1]) for s in panel['series'] if s['kind'] in ('line', 'points')]


# --- which name is whose --------------------------------------------------------

LOOKS = {
    'colour': ({'color': 'C0'}, {'color': 'C1'}),
    'dashes': ({'color': 'k'}, {'color': 'k', 'dashes': (4, 1.5)}),
    'marker': ({'color': 'k', 'marker': 'o'}, {'color': 'k', 'marker': 's'}),
    'width': ({'color': 'k', 'lw': 1}, {'color': 'k', 'lw': 2.5}),
    'colour and dashes': ({'color': 'C0'}, {'color': 'C1', 'ls': '--'})}


@pytest.mark.parametrize('looks', LOOKS.values(), ids=LOOKS)
def test_an_empty_line_names_the_one_drawn_as_it_is(ax, looks):
    _unnamed(ax, *looks)
    _stand_ins(ax, falling=looks[1], rising=looks[0])   # in an order of their own
    assert _in_digest(ax) == [('rising', 3), ('falling', 3.5)]
    if 'lw' in looks[0]:   # which tells no two lines apart at a glance
        with pytest.raises(ValueError, match="series 'rising' and 'falling' are drawn alike"):
            ft.label_lines(ax)
    else:
        assert _named(ax) == {3: 'rising', 3.5: 'falling'}


def _packed(samples):
    """A legend built from boxes, as plotnine builds its own: a title over a
    column of samples, each on a ground, beside their names."""
    rows = []
    for name, kw in samples.items():
        area = DrawingArea(20, 10)
        area.add_artist(plt.Rectangle((0, 0), 20, 10, facecolor='.9'))
        area.add_artist(Line2D([0, 20], [5, 5], **kw))
        rows.append(HPacker(children=[area, TextArea(name)], pad=0, sep=4))
    return VPacker(children=[TextArea('region'), HPacker(children=[VPacker(children=rows, pad=0, sep=2)])])


@pytest.mark.parametrize('where', ['axes', 'figure', 'boxes'])
def test_a_legend_names_the_lines_drawn_as_its_samples(ax, where):
    looks = {'rising': {'color': 'C0'}, 'falling': {'color': 'C1'}}
    _unnamed(ax, *looks.values())
    samples = [Line2D([], [], **kw) for kw in looks.values()]
    if where == 'boxes':
        ax.figure.add_artist(AnchoredOffsetbox('upper right', child=_packed(looks)))
    else:
        (ax if where == 'axes' else ax.figure).legend(samples, list(looks))
    d = describe(ax.figure)
    assert _in_digest(ax) == [('rising', 3), ('falling', 3.5)]
    # A name a series carries is not repeated among what the figure says outside its panels.
    assert [n['text'] for n in d.get('notes', [])] == (['region'] if where == 'boxes' else [])
    assert _named(ax) == {3: 'rising', 3.5: 'falling'}


def test_a_line_has_its_name_in_each_part_of_the_legend(ax):
    """Seaborn's legend of colours and dashes: two titles, entries that draw
    nothing, and under each the samples of one of the two."""
    _unnamed(ax, {'color': 'C0'}, {'color': 'C0', 'ls': '--'}, {'color': 'C1', 'ls': '--'})
    title = {'color': 'w', 'ls': '', 'lw': 0}
    _stand_ins(ax, region=title, North={'color': 'C0'}, South={'color': 'C1'},
               period=title, before={'color': '.2'}, after={'color': '.2', 'ls': '--'})
    assert _named(ax) == {3: 'North, before', 3.5: 'North, after', 6.2: 'South, after'}


def test_a_part_with_one_entry_names_its_colour_in_any_dashes(ax):
    _unnamed(ax, {'color': 'C0'}, {'color': 'C0', 'ls': '--'})
    title = {'color': 'w', 'ls': '', 'lw': 0}
    _stand_ins(ax, region=title, North={'color': 'C0'},
               period=title, before={'color': '.2'}, after={'color': '.2', 'ls': '--'})
    assert _named(ax) == {3: 'North, before', 3.5: 'North, after'}


def test_two_parts_that_name_one_colour_do_not_make_a_name(ax):
    """As where an entry with no sample, a remark, parts a plain legend."""
    _unnamed(ax, {'color': 'C0'})
    ax.legend([Line2D([], [], color='C0'), Line2D([], [], ls=''), Line2D([], [], color='C0', ls='--')],
              ['North', 'in real terms', 'target'])
    assert _in_digest(ax) == [(None, 3)]
    with pytest.raises(ValueError, match="'North' and 'target' look alike in the legend"):
        ft.label_lines(ax)


def test_an_entry_matplotlib_cannot_draw_shifts_no_name(ax):
    """It writes nothing for one, and lists None among the samples."""
    _unnamed(ax, {'color': 'C0'}, {'color': 'C1'})
    with pytest.warns(UserWarning, match='Legend does not support'):
        ax.legend([object(), *(Line2D([], [], color=c) for c in ('C0', 'C1'))], ['a thing', 'rising', 'falling'])
    assert _in_digest(ax) == [('rising', 3), ('falling', 3.5)]
    assert _named(ax) == {3: 'rising', 3.5: 'falling'}


def test_of_the_lines_in_one_colour_the_one_marked_as_the_sample_is_the_series(ax):
    """Estimates joined by a line, and the interval of each in its colour, as
    seaborn's `pointplot` draws them."""
    _unnamed(ax, {'color': 'C0', 'marker': 'o'})
    for x, y in zip(X, RISE):
        ax.plot([x, x], [y - .3, y + .3], color='C0')
    _stand_ins(ax, before={'color': 'C0', 'marker': 'o'}, after={'color': 'C1', 'marker': 'o'})
    assert _named(ax) == {3: 'before'}


def test_the_lines_of_error_bars_have_the_name_of_their_bars(ax):
    for y, name in ((RISE, 'rising'), (FALL, 'falling')):
        ax.errorbar(X, y, yerr=.1, capsize=3, label=name)
    ax.legend()
    assert _named(ax) == {3: 'rising', 3.5: 'falling'}


def test_names_in_the_panel_are_moved_by_the_names_of_the_legend(ax):
    _unnamed(ax, {'color': 'C0'}, {'color': 'C1'})
    _stand_ins(ax, rising={'color': 'C0'}, falling={'color': 'C1'})
    assert [t.get_text() for t in ft.label_lines_inside(ax, at={'rising': 2})] == ['rising', 'falling']


def test_the_panel_ends_where_the_named_lines_do(ax):
    _unnamed(ax, {'color': 'C0'}, {'color': 'C1'})
    ft.label_lines(ax, texts=['rising', 'falling'])
    ax.figure.canvas.draw()
    assert 3 < ax.get_xlim()[1] < 3.05   # and not 3.1, where autoscaling ends it


def test_the_legend_may_go_once_the_lines_are_named(ax):
    _unnamed(ax, {'color': 'C0'}, {'color': 'C1'})
    ax.legend([Line2D([], [], color=c) for c in ('C0', 'C1')], ['rising', 'falling'])
    ft.label_lines(ax)
    ax.get_legend().remove()
    assert _in_digest(ax) == [('rising', 3), ('falling', 3.5)]


# --- where the legend does not say ----------------------------------------------

def test_two_lines_that_fit_one_name_are_an_error_that_says_what_to_pass(ax):
    _unnamed(ax, {'color': 'C0'}, {'color': 'C0', 'lw': 3}, {'color': 'C1'})
    _stand_ins(ax, North={'color': 'C0'}, South={'color': 'C1'})
    with pytest.raises(ValueError, match=r"label_lines: the legend does not say which line is which: 'North' fits 2 "
                                         r'lines \(#1f77b4, #1f77b4\); pass texts=, a name for each of the 3 lines in '
                                         'the order they were drawn: #1f77b4, #1f77b4, #ff7f0e'):
        ft.label_lines(ax)
    assert [label for label, _ in _in_digest(ax)] == [None, None, 'South']


def test_two_names_that_fit_one_line_are_an_error_too(ax):
    _unnamed(ax, {'color': 'C0'})
    _stand_ins(ax, North={'color': 'C0'}, South={'color': 'C0'}, East={'color': 'C1'})
    with pytest.raises(ValueError, match="label_lines_inside: .*'North' and 'South' look alike in the legend, and "
                                         r'either may be the #1f77b4 line; pass texts=, the name of the #1f77b4 line'):
        ft.label_lines_inside(ax)


@pytest.mark.parametrize('helper', [ft.label_lines, ft.label_lines_inside])
def test_lines_no_legend_names_are_named_by_texts(ax, helper):
    _unnamed(ax, {'color': 'C0'}, {'color': 'C1', 'ls': '--', 'marker': 'o'})
    with pytest.raises(ValueError, match='no labelled lines on this axes, nor a legend that names the ones it has; '
                                         "pass texts=, .* 2 lines .*: #1f77b4, #ff7f0e dashed with 'o' markers"):
        helper(ax)
    with pytest.raises(ValueError, match='1 texts for 2 lines; pass texts=, a name for each of the 2 lines'):
        helper(ax, texts=['rising'])
    assert [t.get_text() for t in helper(ax, texts=['rising', 'falling'])] == ['rising', 'falling']
    assert _in_digest(ax) == [('rising', 3), ('falling', 3.5)]


def test_the_values_lines_end_at_are_no_names(ax):
    _unnamed(ax, {'color': 'C0'}, {'color': 'C1'})
    ft.label_lines(ax, texts=['3', '3.5%'])
    assert [label for label, _ in _in_digest(ax)] == [None, None]


def test_a_line_the_legend_leaves_out_is_left_out_with_a_warning(ax):
    _unnamed(ax, {'color': 'C0'}, {'color': '#bbbbbb'})
    _stand_ins(ax, rising={'color': 'C0'}, other={'color': 'C1'})
    with pytest.warns(UserWarning, match='label_lines: the legend has no name for #bbbbbb, which is left without one'):
        assert _named(ax) == {3: 'rising'}


def test_a_series_without_data_is_still_an_error(ax):
    """Its name stands for no other line, so it is no stand-in."""
    ax.plot(X, RISE, label='rising')
    ax.plot(X, FALL, color='.7')
    ax.plot([], [], label='falling')
    with pytest.raises(ValueError, match="label_lines: series 'falling' is empty"):
        ft.label_lines(ax)


def test_a_panel_without_lines_says_where_its_names_can_go(ax):
    ax.scatter(X, RISE, label='North')
    with pytest.raises(ValueError, match='label_lines: no labelled lines on this axes$'):
        ft.label_lines(ax)
    ax.legend()
    with pytest.raises(ValueError, match=r'no labelled lines on this axes; key\(ax\) writes the names'):
        ft.label_lines(ax)


def test_lines_that_carry_their_names_ask_nothing_of_the_legend(ax):
    """Nor do they say anything of the unnamed ones beside them."""
    ax.plot(X, RISE, label='rising')
    ax.plot(X, FALL, color='.7')
    ax.legend([Line2D([], [], color='C0'), Line2D([], [], color='.7')], ['another name', 'the rest'])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert _named(ax) == {3: 'rising'}


# --- the digest -------------------------------------------------------------------

def test_a_name_a_series_carries_names_no_other_in_the_digest(ax):
    """The bounds of a line in its colour, and a diagonal in that of the
    points, are not the series the legend names."""
    ax.plot(X, FALL, label='falling')
    ax.plot(X, np.add(FALL, .5), color='C0', lw=.5)
    ax.scatter(X, RISE, color='k', label='firms')
    ax.plot(X, X, color='k')
    ax.legend()
    assert _in_digest(ax) == [('falling', 3.5), (None, 4), (None, 3), ('firms', 3)]


def test_the_legend_of_a_figure_names_the_series_of_every_panel():
    fig, axes = plt.subplots(1, 2)
    for panel in axes:
        panel.bar([1, 2], [3, 4], color='C0')
        panel.bar([3, 4], [3, 4], color='C1')
    fig.legend([Patch(color='C0'), Patch(color='C1')], ['men', 'women'])
    d = describe(fig)
    assert [[s['label'] for s in p['series']] for p in d['panels']] == [['men', 'women']] * 2
    assert 'notes' not in d


def test_a_line_in_no_colour_is_not_in_the_digest(ax):
    ax.plot(X, RISE, color='none')
    ax.plot(X, RISE, alpha=0, marker='o')
    ax.plot(X, FALL, color='none', marker='o', markerfacecolor='C1')
    assert _in_digest(ax) == [(None, 3.5)]


def test_an_empty_bar_drawn_for_the_legend_is_no_bar(ax):
    ax.bar(['a', 'b'], [1, 2], color='C0')
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, facecolor='C0', label='men'))
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, facecolor='C1', label='women'))
    (panel,) = describe(ax.figure)['panels']
    assert len(panel['series']) == 1
    assert [t.get_text() for t in ft.key(ax)] == ['men', 'women']


def test_a_filled_polygon_that_bounds_a_band_is_one(ax):
    edges = [*zip(X, RISE), *zip(X[::-1], FALL[::-1])]
    ax.add_patch(plt.Polygon(edges, facecolor=(.1, .2, .9, .3), label='gap'))
    ax.add_patch(plt.Polygon(edges, fill=False))
    (panel,) = describe(ax.figure)['panels']
    (band,) = panel['series']
    assert (band['kind'], band['label'], band['x'], band['lo'], band['hi']) == ('band', 'gap', X, RISE, FALL)
    assert panel['incomplete'] == ['Polygon not digested; see the image']


def test_the_cells_of_an_even_grid_are_read_as_those_of_an_image(ax):
    values = np.array([[1, 2, np.nan], [4, 5, 6]])
    ax.pcolormesh([0, 10, 20, 30], [0, 1, 2], values)
    ax.invert_yaxis()
    (panel,) = describe(ax.figure)['panels']
    (grid,) = panel['images']
    assert grid == {'shape': [2, 3], 'extent': [0, 30, 0, 2], 'first_row': 0, 'min': 1, 'max': 6,
                    'values': [[1, 2, None], [4, 5, 6]]}


@pytest.mark.parametrize('draw', [
    lambda ax: ax.pcolormesh([0, 1, 5], [0, 1], [[1, 2]]),
    lambda ax: ax.pcolormesh([0, 1, 2], [0, 1, 2], np.eye(3), shading='gouraud'),
    lambda ax: ax.pcolormesh(np.ones((2, 2, 4)))], ids=['uneven', 'shaded', 'coloured by hand'])
def test_any_other_grid_of_cells_is_remarked_on(ax, draw):
    draw(ax)
    (panel,) = describe(ax.figure)['panels']
    assert panel['incomplete'] == ['QuadMesh not digested; see the image'] and 'images' not in panel


# --- the check --------------------------------------------------------------------

@pytest.mark.parametrize('where', ['figure', 'boxes'])
def test_a_legend_the_figure_holds_is_reported_over_the_data(ax, where):
    """One that stands beside the panel is not."""
    _unnamed(ax, {'color': 'C0'}, {'color': 'C1'})
    fig = ax.figure
    fig.subplots_adjust(right=.7)

    def put(at):
        if where == 'figure':
            return fig.legend([Line2D([], []), Line2D([], [])], ['rising', 'falling'], loc='center', bbox_to_anchor=at)
        box = AnchoredOffsetbox('center', child=_packed({'rising': {}, 'falling': {}}), bbox_to_anchor=at,
                                bbox_transform=fig.transFigure)
        return fig.add_artist(box)
    put((.86, .5))
    assert ft.collisions(fig) == []
    put((.43, .32))
    assert {kind for _, kind, _ in ft.collisions(fig)} == {'label/line'}


# --- the key ----------------------------------------------------------------------

def _words(labels):
    return [(t.get_text(), matplotlib.colors.to_hex(t.get_color())) for t in labels]


def test_a_key_told_nothing_writes_the_names_of_the_lines(ax):
    ax.plot(X, RISE, label='rising')
    ax.plot(X, FALL, label='falling')
    ax.plot(X, FLAT, color='.7')
    assert _words(ft.key(ax)) == [('rising', '#1f77b4'), ('falling', '#ff7f0e')]


def test_a_key_told_nothing_takes_the_legend_where_no_line_has_a_name(ax):
    ax.scatter(X, RISE, c=['C0', 'C1', 'C0'])
    ax.legend([Line2D([], [], ls='', marker='o', color=c) for c in ('C0', 'C1')], ['men', 'women'])
    assert _words(ft.key(ax, loc='upper left')) == [('men', '#1f77b4'), ('women', '#ff7f0e')]


def test_a_key_told_nothing_says_what_it_lacks(ax):
    with pytest.raises(ValueError, match=r"key: no named series on this axes, and no legend; pass the entries"):
        ft.key(ax)
    ax.plot(X, RISE, 'k', label='solid')
    ax.plot(X, FALL, 'k--', label='dashed')
    with pytest.raises(ValueError, match="key: 'solid' and 'dashed' have one colour, #000000"):
        ft.key(ax)
