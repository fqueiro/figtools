"""Tests for the figure digest: what it reads off a figure, and how the
companion `save` writes states it.

A digest that silently dropped a series or mislabelled a bar would still
leave a well-formed text file, so each piece is checked against a figure
whose content is known.
"""

import datetime as dt
import inspect
import subprocess
import sys
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredText, AnnotationBbox, TextArea
from matplotlib.transforms import (
    Affine2D,
    ScaledTranslation,
    Transform,
    blended_transform_factory,
    offset_copy,
)
from mpl_toolkits.axes_grid1 import make_axes_locatable

import figtools as ft
from figtools import digest

A, B = ft.PALETTE[0].lower(), ft.PALETTE[1].lower()


@pytest.fixture(autouse=True)
def style():
    ft.setup()
    yield
    plt.close('all')


def panel(fig):
    return digest.describe(fig)['panels'][0]


def companion(fig):
    """The companion's text for `fig`, as `save` writes it for one PDF."""
    return digest.companion('fig', None, [('fig.pdf', 5.9, 4.0)], digest.describe(fig))


def one_text(draw, whole=False):
    """The companion's text for the figure `draw(ax)` makes, or with `whole`
    `draw(fig)`, once it is found the same in two runs, and read before and
    after the figure is drawn and drawn again at the size of a slide."""
    def made():
        fig = plt.figure()
        draw(fig if whole else fig.add_subplot())
        return fig
    text = companion(made())
    again = made()
    again.canvas.draw()
    assert companion(again) == text
    again.set_size_inches(4.1, 3)
    again.canvas.draw()
    assert companion(again) == text
    return text


def rows(text, series):
    """The lines of one series of a companion, under its heading."""
    return text.split(f'\nseries {series}: ', 1)[1].split('\n\n')[0].splitlines()[1:]


def test_lines_rules_and_shades_are_read_with_their_labels():
    fig, ax = plt.subplots()
    years = list(range(1990, 1995))
    ax.plot(years, [1.0, 1.1, 1.2, 1.15, 1.3], label='Portugal')
    ax.plot(years, [1.0, 0.9, 0.95, 1.0, 1.05], label='North')
    ft.refline(ax, 1, 'parity')
    ft.shade(ax, 1991, 1992, 'fragile')
    ft.label_lines(ax)
    p = panel(fig)
    assert [(s['kind'], s['label']) for s in p['series']] == [('line', 'Portugal'), ('line', 'North')]
    assert p['series'][0]['x'] == years and p['series'][0]['y'][-1] == 1.3
    assert p['rules'] == [{'axis': 'y', 'value': 1, 'label': 'parity'}]
    assert p['shades'] == [{'axis': 'x', 'from': 1991, 'to': 1992, 'label': 'fragile'}]
    assert 'points' not in p and 'notes' not in p   # line labels are not reported as annotations


def test_bars_read_categories_and_values_both_ways():
    fig, (a, b) = plt.subplots(1, 2)
    a.bar(['x', 'y', 'z'], [3, 1, 2], label='counts')
    b.barh(['p', 'q'], [0.5, 1.5])
    d = digest.describe(fig)
    s = d['panels'][0]['series'][0]
    assert (s['kind'], s['orientation'], s['label']) == ('bars', 'vertical', 'counts')
    assert s['category'] == ['x', 'y', 'z'] and s['value'] == [3, 1, 2]
    assert d['panels'][0]['xkind'] == 'category'
    t = d['panels'][1]['series'][0]
    assert t['orientation'] == 'horizontal' and t['category'] == ['p', 'q'] and t['value'] == [0.5, 1.5]


def grouped(ax):
    for shift, name in ((-.2, 'men'), (.2, 'women')):
        ax.bar(np.arange(3) + shift, [1, 2, 3], width=.4, label=name)
    ax.set_xticks(range(3), ['North', 'Centre, inland', 'South'])


def shares(ax):
    ax.plot([0, 1, 2, 3], [0, .4, .75, 1])
    ax.plot([0, 3], [0, 1])
    ax.axhline(1)
    ax.set_yticks([0, .25, .5, .75, 1], ['0', '25', '50', '75', '100'])


@pytest.mark.parametrize(('draw', 'ticks', 'table'), [
    (grouped, 'x ticks: 0 "North", 1 "Centre, inland", 2 "South"',
     ['category\tvalue', '-0.2\t1', '0.8\t2', '1.8\t3']),
    (shares, 'y ticks: 0 "0", 0.25 "25", 0.5 "50", 0.75 "75", 1 "100"',
     ['x\ty', '0\t0', '1\t0.4', '2\t0.75', '3\t1']),
    (lambda ax: (ax.plot(range(2008, 2013), range(5)), ax.set_xticks([2000, 2010], ["'00", "'10"])),
     '''x ticks: 2000 "'00", 2010 "'10"''', ['x\ty', '2008\t0', '2009\t1', '2010\t2', '2011\t3', '2012\t4']),
    (lambda ax: (ax.semilogy([0, 1, 2], [1e6, 1234567, 2e6]), ax.invert_yaxis(), ax.set_yticks([1e6, 2e6], ['1', '2'])),
     'y ticks: 1000000 "1", 2000000 "2"', ['x\ty', '0\t1000000', '1\t1234567', '2\t2000000']),
    # estimates of two models, dodged around their rows
    (lambda ax: (ax.errorbar([1, 2], [.1, 1.1], xerr=.5, fmt='o'), ax.set_yticks([0, 1], ['schooling', 'tenure'])),
     'y ticks: 0 "schooling", 1 "tenure"', ['x\ty\tx lo\tx hi', '1\t0.1\t0.5\t1.5', '2\t1.1\t1.5\t2.5']),
    # names that are numbers, in the place of rows
    (lambda ax: (ax.bar([0, 1], [5, 6]), ax.axvline(.5), ax.set_xticks([0, 1], ['1990', '2000'])),
     'x ticks: 0 "1990", 1 "2000"', ['category\tvalue', '1990\t5', '2000\t6'])])
def test_a_series_is_by_the_names_on_the_ticks_or_by_its_positions(draw, ticks, table):
    """Positions that fell on a named tick took its text, among others that
    did not, and the names of an axis whose ticks no value stands on were
    nowhere."""
    text = one_text(draw)
    assert f'\n{ticks}\n' in text
    assert rows(text, 1) == table


@pytest.mark.parametrize('scale', ['plain', 'inverted'])
def test_only_the_ticks_a_panel_shows_are_listed(scale):
    """pandas puts ticks past both ends of a line over named rows, and names
    each by counting from the end: the third last name stood at -2."""
    def draw(ax):
        pd.DataFrame({'exports': range(12)}, [str(y) for y in range(2000, 2012)]).plot(ax=ax, legend=False)
        if scale == 'inverted':
            ax.invert_xaxis()
    assert ('\nx ticks: 0 "2000", 2 "2002", 4 "2004", 6 "2006", 8 "2008", 10 "2010"\n') in one_text(draw)


def test_a_tick_at_the_edge_of_the_panel_or_by_what_was_cut_off_is_listed():
    def edge(ax):
        ax.plot([.4, .9], [1, 2])
        ax.set_xticks([0, .1 + .2, .9, 2], ['none', 'some', 'most', 'past the end'])
        ax.set_xlim(.3, .9)
    assert '\nx ticks: 0.3 "some", 0.9 "most"\n' in one_text(edge)

    def cut(ax):
        grouped(ax)
        ax.set_xlim(-.5, 1.5)
    assert '\nx ticks: 0 "North", 1 "Centre, inland", 2 "South"\n' in one_text(cut)

    def heatmap(ax):
        ax.imshow([[1, .2], [.2, 1]])
        ax.set_xticks([0, 1], ['wage', 'age'])
        ax.set_xlim(-.5, .5)
    assert '\nx ticks: 0 "wage", 1 "age"\n' in one_text(heatmap)


@pytest.mark.parametrize(('draw', 'ticks'), [
    (lambda ax: (ax.bar(['North', 'South'], [.31, .5]), ax.set_yticks([0, .25, .5], ['0', '25', '50'])),
     'y ticks: 0 "0", 0.25 "25", 0.5 "50"'),
    (lambda ax: (ax.barh(['North', 'South'], [.31, .5]), ax.set_xticks([0, .25, .5], ['0%', '25%', '50%'])),
     'x ticks: 0 "0%", 0.25 "25%", 0.5 "50%"'),
    # a population pyramid, whose men are drawn to the left
    (lambda ax: (ax.barh([0, 1], [-2, -1]), ax.barh([0, 1], [2, 1]), ax.set_xticks([-2, 0, 2], ['2', '0', '2'])),
     'x ticks: -2 "2", 0 "0", 2 "2"'),
    (lambda ax: (ax.bar(['a', 'b'], [1, 1000], log=True), ax.set_yticks([1, 1000], ['one', 'thousand'])),
     'y ticks: 1 "one", 1000 "thousand"')])
def test_bars_along_ticks_with_other_names_come_with_those_ticks(draw, ticks):
    """A bar's length is written as the number it is, 0.5 and not the 50 of
    its tick, and nothing said that the two are the same."""
    text = one_text(draw)
    assert f'\n{ticks}\n' in text and text.count(' ticks: ') == 1


def test_bars_along_ticks_that_write_the_positions_out_come_without_them():
    def draw(ax):
        ax.bar(['a', 'b'], [1000, 2500])
        ax.set_yticks([0, 1000, 2000], ['0', '1,000', '2,000'])
    assert ' ticks: ' not in one_text(draw)


def test_a_whole_axis_is_by_position_where_percent_stand_for_shares():
    """The second series and the rule stand on named ticks alone: by their
    names, 100 would be the height that is 1 in the first."""
    text = one_text(shares)
    assert rows(text, 2) == ['x\ty', '0\t0', '3\t1']
    assert '\nreference line: y = 1\n' in text


def test_names_are_written_where_every_position_has_one():
    """Between whole positions too, and with no line to explain them."""
    def draw(ax):
        ax.plot([.25, .5, .75], [1, 2, 3])
        ax.scatter([.1 + .2 - .05, .75], [1, 3])
        ax.set_xticks([.25, .5, .75], ['low', 'mid', 'high'])
        ax.set_yticks([1, 2, 3], ['1', '2', '3+'])   # years since, the last of them open
    text = one_text(draw)
    assert ' ticks' not in text
    assert rows(text, 1)[1:] == ['low\t1', 'mid\t2', 'high\t3+']
    assert rows(text, 2)[1:] == ['low\t1', 'high\t3+']


def test_labels_that_write_the_positions_out_are_not_explained():
    def draw(ax):
        ax.plot([2000, 2003, 2005], [1000, 1 / 3, 2500])
        ax.set_xticks([2000, 2005], ['2000', '2005'])
        ax.set_yticks([1 / 3, 1000, 2000], ['0.33', '1,000', '2\N{NO-BREAK SPACE}000'])
    text = one_text(draw)
    assert ' ticks' not in text
    assert rows(text, 1)[1:] == ['2000\t1000', '2003\t0.333333', '2005\t2500']


@pytest.mark.parametrize('draw', [
    lambda ax: ax.imshow([[1, .2], [.2, 1]]),
    lambda ax: ax.pcolormesh([[1, .2], [.2, 1]]),
    lambda ax: ax.pcolor([[1, .2], [.2, 1]])])
def test_the_names_of_a_heatmaps_rows_and_columns_are_listed(draw):
    def drawn(ax):
        draw(ax)
        ax.set_xticks([0, 1], ['wage', 'age'])
        ax.set_yticks([.5, 1.5], ['men', 'women'])
    text = one_text(drawn)
    assert '\nx ticks: 0 "wage", 1 "age"\n' in text and '\ny ticks: 0.5 "men", 1.5 "women"\n' in text


def test_names_plotted_as_such_are_the_values_though_they_read_as_numbers():
    def draw(ax):
        ax.bar(['1990', '2000'], [1, 2])
        ax.axhline(1)
    text = one_text(draw)
    assert ' ticks' not in text and rows(text, 1) == ['category\tvalue', '1990\t1', '2000\t2']
    fig, ax = plt.subplots()
    draw(ax)
    ax.axvline(.5)   # between the two, which no name says
    p = panel(fig)
    assert p['xticks'] == [[0, '1990'], [1, '2000']]
    assert p['series'][0]['category'] == ['1990', '2000'] and p['rules'][1]['value'] == .5
    assert all(type(v) is str for v in p['series'][0]['category'])


def test_a_line_against_category_names_reads_back_the_names():
    fig, ax = plt.subplots()
    ax.plot([0.2, 0.5, 0.8], ['Portugal', 'Spain', 'Italy'], label='gap')
    s = panel(fig)['series'][0]
    assert (s['kind'], s['x'], s['y']) == ('line', [0.2, 0.5, 0.8], ['Portugal', 'Spain', 'Italy'])


def test_stacked_bars_carry_their_base():
    fig, ax = plt.subplots()
    ax.bar([1, 2], [1, 2])
    ax.bar([1, 2], [3, 4], bottom=[1, 2])
    s = panel(fig)['series']
    assert 'base' not in s[0] and s[1]['base'] == [1, 2] and s[1]['value'] == [3, 4]


def test_dotplot_reads_positions_intervals_and_the_category_labels():
    fig, ax = plt.subplots()
    ft.dotplot(ax, ['a', 'b', 'c'], [0.2, -0.1, 0.5], ci=([0.1, -0.3, 0.3], [0.3, 0.1, 0.7]))
    p = panel(fig)
    pts = next(s for s in p['series'] if s['kind'] == 'points')
    assert pts['y'] == ['b', 'a', 'c'] and pts['x'] == [-0.1, 0.2, 0.5]   # rows sorted by value
    iv = next(s for s in p['series'] if s['kind'] == 'intervals')
    assert iv['orientation'] == 'horizontal'
    assert iv['at'] == ['b', 'a', 'c'] and iv['lo'] == [-0.3, 0.1, 0.3] and iv['hi'] == [0.1, 0.3, 0.7]


def test_dotplot_stems_are_furniture_and_its_rows_name_their_category():
    fig, ax = plt.subplots()
    ft.dotplot(ax, ['a', 'b'], [0.2, -0.1])
    assert [s['kind'] for s in panel(fig)['series']] == ['points']
    text = companion(fig)
    assert 'series 1: unlabelled points 1 (points' in text
    assert '\nx\ty\n-0.1\tb\n0.2\ta\n' in text


def test_only_the_stems_dotplot_draws_are_left_out():
    """They were told by the grid's grey, which took with them any interval
    that starts in it, and the strokes a caller draws in it."""
    def draw(ax):
        ft.dotplot(ax, ['a', 'b'], [1, 2], ci=([.5, 1.5], [1.5, 2.5]), color=[ft.GREY['grid'], A])
        ax.vlines([1, 2], 0, 1, color=ft.GREY['grid'])
        ft.dotplot(ax, ['a', 'b'], [1, 2])[0].set_color('black')
    text = one_text(draw)
    assert rows(text, 1)[1:] == [f'a\t0.5\t1.5\t{digest._color(ft.GREY["grid"])}', f'b\t1.5\t2.5\t{A}']
    assert rows(text, 3) == ['at\tfrom\tto', '1\ta\tb', '2\ta\tb']
    assert 'series 5' not in text   # the points of both, and no stems


def test_an_interval_of_no_length_runs_the_way_the_others_do():
    """That of a reference category: it was taken for a vertical one, its
    estimate standing for the row and the row's name for both bounds."""
    def draw(ax):
        ft.dotplot(ax, ['primary (ref.)', 'secondary', 'tertiary'], [0, 1, 2],
                   ci=([0, .8, 1.7], [0, 1.2, 2.3]))
        ft.pointrange(ax, [1, 2], [0, 1], [0, .8], [0, 1.2])
        ax.vlines([1, 2], [1, 2], [1, 2])
        ax.add_collection(LineCollection([[(1, 1), (1, 1)], [(0, 0), (2, 1)]]))
    text = one_text(draw)
    assert '\nseries 2: unlabelled intervals 2 (intervals, horizontal, ' in text
    assert rows(text, 2) == ['at\tfrom\tto', 'primary (ref.)\t0\t0', 'secondary\t0.8\t1.2', 'tertiary\t1.7\t2.3']
    fig, ax = plt.subplots()
    draw(ax)
    assert [s['orientation'] for s in panel(fig)['series'] if s['kind'] == 'intervals'] == [
        'horizontal', 'vertical', 'vertical', 'vertical']


def test_strokes_in_both_directions_are_listed_by_their_ends():
    """Which were vertical and which horizontal, `at` did not say."""
    def draw(ax):
        ax.add_collection(LineCollection([[(1, 0), (1, 2)], [(0, 1), (2, 1)], [(0, 0), (1, 1)], [(3, 3), (3, 3)]],
                                         colors=[A, B, A, A]))
        ax.add_collection(LineCollection([[(1, 0), (1, 2)], [(0, 0), (1, 3)], [(2, 1), (2, 0)]], colors=[A, B]))
    text = one_text(draw)
    assert '\nseries 1: unlabelled intervals 1 (intervals, mixed)\n' in text
    assert rows(text, 1) == ['x0\ty0\tx1\ty1\tcolour', f'1\t0\t1\t2\t{A}', f'0\t1\t2\t1\t{B}', f'0\t0\t1\t1\t{A}',
                             f'3\t3\t3\t3\t{A}']
    # those of one direction keep their table, and their own colours
    assert rows(text, 2) == ['at\tfrom\tto\tcolour', f'1\t0\t2\t{A}', f'2\t0\t1\t{A}',
                             'x0\ty0\tx1\ty1\tcolour', f'0\t0\t1\t3\t{B}']


def test_curves_drawn_as_one_collection_keep_every_point():
    """Only the first and the last point of each was kept."""
    first, second = [(0, 0), (1, 5), (2, 0)], [(0, 1), (1, np.nan), (2, 4.5)]

    def draw(ax):
        ax.add_collection(LineCollection([first, second], colors=A, label='draws'))
        ax.add_collection(LineCollection([first, [(0, 0), (0, 1)], second], colors=[A, B, B]))
        ax.add_collection(LineCollection([first, second], array=[10, 20]))
        ax.set(xlim=(0, 2), ylim=(0, 5))
    text = one_text(draw)
    assert f'\nseries 1: draws (line, {A})\n' in text
    points = ['0\t0', '1\t5', '2\t0', 'NA\tNA', '0\t1', '1\tNA', '2\t4.5']
    assert rows(text, 1) == ['x\ty', *points]
    assert rows(text, 2) == ['at\tfrom\tto', '0\t0\t1']
    for series, ends in ((3, (A, B)), (4, ('10', '20'))):
        assert rows(text, series)[1:] == [f'{p}\t{end}' for p, end in zip(
            points, [ends[0]] * 3 + ['NA'] + [ends[1]] * 3, strict=True)]


def test_pointrange_is_a_marker_series_with_vertical_intervals():
    fig, ax = plt.subplots()
    ft.pointrange(ax, [1, 2, 3], [0.1, 0.2, 0.3], [0, 0.1, 0.2], [0.2, 0.3, 0.4], label='beta')
    p = panel(fig)
    assert [s['kind'] for s in p['series']] == ['points', 'intervals']
    assert p['series'][0]['label'] == 'beta'
    assert p['series'][1]['orientation'] == 'vertical' and p['series'][1]['hi'] == [0.2, 0.3, 0.4]


def test_band_takes_the_name_of_its_line_and_errorbars_keep_their_bounds():
    fig, ax = plt.subplots()
    x = [1, 2, 3]
    ax.plot(x, [1, 2, 3], label='fit')
    ft.band(ax, x, [0.5, 1.5, 2.5], [1.5, 2.5, 3.5])
    ax.errorbar([1, 2], [5, 6], yerr=[0.5, 1], label='obs', fmt='o')
    p = panel(fig)
    band = next(s for s in p['series'] if s['kind'] == 'band')
    assert band['label'] == 'band: fit'
    assert band['x'] == x and band['lo'] == [0.5, 1.5, 2.5] and band['hi'] == [1.5, 2.5, 3.5]
    eb = next(s for s in p['series'] if s['kind'] == 'errorbar')
    assert eb['label'] == 'obs' and eb['lo'] == [4.5, 5] and eb['hi'] == [5.5, 7]
    assert not any(s['kind'] == 'points' for s in p['series'])   # the errorbar's marker line only once


@pytest.mark.parametrize(('draw', 'table'), [
    # along y, its bounds on x; here it would also pass for one along x
    (lambda ax: ax.fill_betweenx([0, 1, 2], [1, 2, 3], [2, 3, 5]),
     ['y\tx lo\tx hi', '0\t1\t2', '1\t2\t3', '2\t3\t5']),
    (lambda ax: ax.fill_betweenx(['a', 'b'], 0, [2, -3]), ['y\tx lo\tx hi', 'a\t0\t2', 'b\t-3\t0']),
    (lambda ax: ax.fill_between([0, 1, 2], [0, 2, 2], [1, 3, 4], step='post'),
     ['x\tlo\thi', '0\t0\t1', '1\t0\t1', '1\t2\t3', '2\t2\t3', '2\t2\t4']),
    (lambda ax: ax.fill_between([0, 1, 2], [0, 2, 2], [1, 3, 3], step='pre'),
     ['x\tlo\thi', '0\t0\t1', '0\t2\t3', '1\t2\t3', '2\t2\t3']),
    (lambda ax: ax.fill_between([0, 2, 4], [0, .4, 0], [1, .6, 1], step='mid'),
     ['x\tlo\thi', '0\t0\t1', '1\t0\t1', '1\t0.4\t0.6', '3\t0.4\t0.6', '3\t0\t1', '4\t0\t1']),
    # a jump given by hand, from right to left
    (lambda ax: ax.fill_between([3, 2, 2, 1], [0, 0, 5, 5], [1, 1, 6, 6]),
     ['x\tlo\thi', '1\t5\t6', '2\t5\t6', '2\t0\t1', '3\t0\t1']),
    # edges that cross, and meet where no value was given
    (lambda ax: ax.fill_between([0, 1, 3], [0, 0, 0], [-1, 1, 1], where=[False, True, True], interpolate=True),
     ['x\tlo\thi', '0.5\t0\t0', '1\t0\t1', '3\t0\t1']),
    (lambda ax: ax.fill_between([0, 1, 2], [0, 1, 0], [1, 0, 1]), ['x\tlo\thi', '0\t0\t1', '1\t0\t1', '2\t0\t1']),
    # as they are laid by hand
    (lambda ax: ax.add_collection(PolyCollection([[(0, 0), (1, 1), (2, 0), (2, 2), (1, 3), (0, 2), (0, 0)]])),
     ['x\tlo\thi', '0\t0\t2', '1\t1\t3', '2\t0\t2']),
    (lambda ax: ax.add_collection(PolyCollection([[(0, 0), (1, 1), (2, 4), (3, 4), (5, 1), (3, 0)]])),
     ['y\tx lo\tx hi', '0\t0\t3', '1\t1\t5', '4\t2\t3']),
    (lambda ax: ax.broken_barh([(1, 2)], (0, 4)), ['x\tlo\thi', '1\t0\t4', '3\t0\t4'])])
def test_a_band_is_read_along_the_axis_it_was_drawn_along(draw, table):
    """At every x of its outline, one drawn along y was given bounds that
    meant nothing, and a step the lowest and highest of before and after."""
    def drawn(ax):
        draw(ax)
        ax.autoscale_view()
    assert rows(one_text(drawn), 1) == table


def test_a_violin_is_its_density_along_the_values():
    def draw(ax):
        ax.violinplot([1, 2, 2, 3, 5.], points=3, showextrema=False)
        ax.violinplot([1, 2, 2, 3, 5.], points=3, showextrema=False, **sideways)
    sideways = ({'orientation': 'horizontal'} if 'orientation' in inspect.signature(plt.Axes.violinplot).parameters
                else {'vert': False})
    upright, level = (rows(one_text(draw), k) for k in (1, 2))
    assert upright[0] == 'y\tx lo\tx hi' and level[0] == 'x\tlo\thi'
    assert upright[1:] == level[1:] and [row.split('\t')[0] for row in upright[1:]] == ['1', '3', '5']


@pytest.mark.parametrize(('draw', 'what'), [
    (lambda ax: ax.hexbin([1, 2, 3], [1, 2, 3], gridsize=3), 'PolyCollection not digested'),
    (lambda ax: ax.quiver([0, 1], [0, 1], [1, 1], [1, 0]), 'Quiver not digested'),
    (lambda ax: ax.barbs([0, 1], [0, 1], [1, 1], [1, 0]), 'Barbs not digested'),
    (lambda ax: ax.pcolor([[1, 2], [3, 4]]), 'PolyQuadMesh not digested'),
    (lambda ax: ax.tripcolor([0, 1, 0, 1], [0, 0, 1, 1], [1, 2, 3, 4]), 'PolyCollection not digested'),
    (lambda ax: ft.label_area(ax, ax.add_collection(PolyCollection([[(0, 0), (1, 2), (2, 0)]])), 'zone'),
     'a filled area that is no band "zone"'),
    # the same on both sides, so that its corners pair off, but up and down again
    (lambda ax: ax.add_collection(PolyCollection([
        [(0, 0), (3, 0), (3, 2), (2, 2), (2, 1), (1, 1), (1, 2), (0, 2)]])), 'a filled area that is no band'),
    (lambda ax: ax.add_collection(PolyCollection([
        [(0, 4), (1, 2), (3, 2), (2, 1), (3, -1), (0, 0), (-3, -1), (-2, 1), (-3, 2), (-1, 2)]])),
     'a filled area that is no band')])
def test_filled_areas_that_are_no_bands_are_remarked_on(draw, what):
    """They were bands with bounds of no meaning, or none until drawn."""
    def drawn(ax):
        ax.set(xlim=(-1, 4), ylim=(-1, 4))
        draw(ax)
    text = one_text(drawn)
    assert 'series' not in text and text.endswith(f'\n\nnot digested: {what}; see the image\n')


def test_the_areas_of_one_collection_have_their_own_colours():
    def draw(ax):
        ax.add_collection(PolyCollection([[(x, 0), (x, 1), (x + 1, 1), (x + 1, 0)] for x in (0, 2)], facecolors=[A, B]))
    text = one_text(draw)
    assert f'\nseries 1: unlabelled band 1 (band, {A})\n' in text
    assert f'\nseries 2: unlabelled band 2 (band, {B})\n' in text


def test_contour_regions_and_boundaries_are_read_level_by_level():
    # A region map: two routes on a grid, split where x passes 2, the
    # boundary drawn as a contour line, one region named by the key.
    x, y = np.linspace(0, 4, 9), np.linspace(0, 2, 5)
    route = np.where(np.meshgrid(x, y)[0] > 2, 1.0, 0.0)
    fig, ax = plt.subplots()
    ax.contourf(x, y, route, levels=[-0.5, 0.5, 1.5], colors=['#0077bb', '#cc3311'], alpha=0.25)
    ax.contour(x, y, route, levels=[0.5], colors='0.35')
    ft.key(ax, [('suspends', '#cc3311')])
    p = panel(fig)
    assert 'incomplete' not in p
    regions = [s for s in p['series'] if s['kind'] == 'region']
    assert [r['levels'] for r in regions] == [[-0.5, 0.5], [0.5, 1.5]]
    assert [r['color'] for r in regions] == ['#0077bb', '#cc3311']
    assert regions[0]['label'] is None
    assert regions[1]['label'] == 'suspends' and regions[1]['named_by'] == 'key'
    # The grid steps from 0 at x = 2 to 1 at x = 2.5, so the boundary at
    # level 0.5 runs halfway, at 2.25, across the whole height.
    assert min(regions[0]['x']) == 0 and max(regions[0]['x']) == 2.25
    (line,) = [s for s in p['series'] if s['kind'] == 'contour']
    assert line['level'] == 0.5 and line['color'] == '#595959'
    assert set(line['x']) == {2.25} and (min(line['y']), max(line['y'])) == (0, 2)

    text = companion(fig)
    assert 'series 2: suspends (region, levels 0.5 to 1.5, named by the key, #cc3311)' in text
    assert 'series 3: unlabelled contour 2 (contour, level 0.5, #595959)' in text
    assert '2.25\t2' in text and 'not digested' not in text


def test_contour_rings_holes_and_open_layers_are_kept():
    # An island of the second route inside the first: the first region's
    # outline has a hole, the second has two rings, and the boundary two
    # pieces; each break is a missing value. `extend='max'` leaves the top
    # layer open, above the last level.
    x, y = np.linspace(0, 4, 9), np.linspace(0, 2, 5)
    route = np.where(np.meshgrid(x, y)[0] > 3, 2.0, 0.0)
    route[2, 2] = 1.0
    fig, ax = plt.subplots()
    ax.contourf(x, y, route, levels=[-0.5, 0.5], extend='max')
    ax.contour(x, y, route, levels=[0.5])
    p = panel(fig)
    regions = [s for s in p['series'] if s['kind'] == 'region']
    assert [r['levels'] for r in regions] == [[-0.5, 0.5], [0.5, None]]
    assert [r['x'].count(None) for r in regions] == [1, 1]
    assert all(len(r['x']) == len(r['y']) for r in regions)
    (line,) = [s for s in p['series'] if s['kind'] == 'contour']
    assert line['x'].count(None) == 1
    text = companion(fig)
    assert '(region, above 0.5, ' in text and 'NA\tNA' in text


def test_errorbars_without_their_points_are_read_from_the_bars():
    """`fmt='none'` draws the bars and no data line, and `bar` draws its
    error bars that way: each bar's position and range are what is left."""
    fig, (a, b, c) = plt.subplots(1, 3)
    a.errorbar([1, 2], [5, 6], yerr=[0.5, 1], fmt='none', label='range')
    b.errorbar([5, 6], [0, 1], xerr=[[1, 0.5], [2, 1]], fmt='none')   # asymmetric
    c.errorbar([1, 2], [5, 6], xerr=0.5, yerr=1, fmt='none')
    d = digest.describe(fig)
    ya, xb, both = (p['series'] for p in d['panels'])
    assert [s['kind'] for s in ya + xb + both] == ['errorbar'] * 3
    ya, xb, both = ya[0], xb[0], both[0]
    assert (ya['label'], ya['x'], ya['lo'], ya['hi']) == ('range', [1, 2], [4.5, 5], [5.5, 7])
    assert 'y' not in ya and ya['note'] == 'error bars drawn without their points'
    assert (xb['y'], xb['xlo'], xb['xhi']) == ([0, 1], [4, 5.5], [7, 7]) and 'x' not in xb
    # the vertical bar stands at the point's x and the horizontal one at its y
    assert (both['x'], both['y'], both['lo'], both['xhi']) == ([1, 2], [5, 6], [4, 5], [1.5, 2.5])

    text = companion(fig)
    assert ('note: error bars drawn without their points\n'
            'x\tlo\thi\n1\t4.5\t5.5\n2\t5\t7\n') in text
    assert '\ny\tx lo\tx hi\n0\t4\t7\n1\t5.5\t7\n' in text   # no x to report

    fig, ax = plt.subplots()
    ax.bar(['a', 'b'], [3, 4], yerr=[0.5, 1])
    s = panel(fig)['series']
    assert [x['kind'] for x in s] == ['errorbar', 'bars']
    assert (s[0]['x'], s[0]['lo'], s[0]['hi']) == (['a', 'b'], [2.5, 3], [3.5, 5])


def test_a_point_matplotlib_leaves_out_is_missing():
    """Masked, as a cell suppressed for confidentiality, or with no value to
    be coloured by: its values were listed. Where a coordinate is missing in
    the data, the other is listed, as it is for a line."""
    small = np.ma.masked_less([10, 2, 7], 3)

    def draw(ax):
        ax.scatter([1, 2, 3], small)
        ax.scatter(small, [1, 2, 3], c=[5, 6, 7])
        ax.scatter([1, 2, 3], [4, 5, 6], c=[1, np.nan, 3])
        ax.scatter([1, 2, 3], [4, np.nan, 6], color=[A, B, A])
        ax.plot([1, 2, 3], small, 'o')
    text = one_text(draw)
    assert rows(text, 1) == ['x\ty', '1\t10', '2\tNA', '3\t7']   # the line, which comes first
    assert rows(text, 2) == ['x\ty', '1\t10', 'NA\tNA', '3\t7']
    assert rows(text, 3) == ['x\ty\tcolour value', '10\t1\t5', 'NA\tNA\tNA', '7\t3\t7']
    assert rows(text, 4) == ['x\ty\tcolour value', '1\t4\t1', 'NA\tNA\tNA', '3\t6\t3']
    assert rows(text, 5) == ['x\ty\tcolour', f'1\t4\t{A}', f'2\tNA\t{B}', f'3\t6\t{A}']


def test_bars_and_error_bars_hidden_or_taken_off_are_not_listed():
    """One by one, which their container does not learn of."""
    def draw(ax):
        bars = ax.bar([1, 2, 3, 4], [5, 6, 7, 8])
        bars[0].remove()
        bars[2].set_visible(False)
        ax.bar([1, 2], [5, 6])[1].remove()
        for off in ('hidden', 'removed'):
            for part in ax.errorbar([1, 2], [3, 4], yerr=1, capsize=2, label=off).get_children():
                part.set_visible(False) if off == 'hidden' else part.remove()
        ax.errorbar([1, 2], [3, 4], yerr=1, xerr=.5).lines[2][0].set_visible(False)
        ax.errorbar([1, 2], [3, 4], yerr=1, fmt='o', ecolor=B).lines[0].remove()
    text = one_text(draw)
    assert rows(text, 1) == ['category\tvalue', '2\t6', '4\t8'] and rows(text, 2) == ['category\tvalue', '1\t5']
    assert rows(text, 3) == ['x\ty\tlo\thi', '1\t3\t2\t4', '2\t4\t3\t5']
    assert f'\nseries 4: unlabelled errorbar 4 (errorbar, {B})\nnote: error bars drawn without their points\n' in text
    assert 'series 5' not in text


def test_scatter_labelled_points_and_notes():
    fig, ax = plt.subplots()
    ax.scatter([1, 2, 3], [3, 1, 2], label='obs')
    ft.label_points(ax, [1, 2], [3, 1], ['A', 'B'])
    ft.label_scatter(ax, [4, 5], [4, 5], ['C', 'D'], note=True)
    p = panel(fig)
    assert [s['kind'] for s in p['series']] == ['points'] and p['series'][0]['x'] == [1, 2, 3]
    assert [(q['text'], q['x'], q['y']) for q in p['points']] == [
        ('A', 1, 3), ('B', 2, 1), ('C', 4, 4), ('D', 5, 5)]
    assert p['notes'][0]['text'].startswith('N = 2')


def test_key_entries_name_unlabelled_series_by_colour():
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2], color=ft.PALETTE[0])
    ax.plot([1, 2], [2, 1], color=ft.PALETTE[1])
    ft.key(ax, [('first', ft.PALETTE[0]), ('second', ft.PALETTE[1])])
    p = panel(fig)
    assert [s['label'] for s in p['series']] == ['first', 'second']
    assert all(s['named_by'] == 'key' for s in p['series'])


def test_key_entries_that_share_a_colour_name_no_series():
    """Their words tell them apart, 'solid' from 'dashed', which only a
    reader of the words can match to the lines: both lines were given the
    last entry's name. One entry for several lines still names them all."""
    fig, (a, b) = plt.subplots(1, 2)
    c = ft.PALETTE[0]
    for ax in (a, b):
        ax.plot([1, 2], [1, 2], color=c)
        ax.plot([1, 2], [2, 3], color=c, ls='--')
    ft.key(a, [('WCDE, solid', c), ('census rounds, dashed', c)])
    ft.key(b, [('other countries', c)])
    pa, pb = digest.describe(fig)['panels']
    assert [s['label'] for s in pa['series']] == [None, None]
    assert [n['text'] for n in pa['notes']] == ['WCDE, solid', 'census rounds, dashed']
    assert [s['label'] for s in pb['series']] == ['other countries'] * 2


@pytest.mark.parametrize(('draw', 'kind', 'table'), [
    (lambda ax: ax.bar(['a', 'b', 'c'], [1, 2, 3], color=[A, B, A]), 'bars, vertical',
     ['category\tvalue\tcolour', f'a\t1\t{A}', f'b\t2\t{B}', f'c\t3\t{A}']),
    (lambda ax: ax.bar(['a', 'b'], [1, 2], color=[A, 'none'], edgecolor=A), 'bars, vertical',
     ['category\tvalue\tcolour', f'a\t1\t{A}', 'b\t2\tnone']),
    (lambda ax: ax.scatter([1, 2, 3], [4, 5, 6], color=[A, B, A]), 'points',
     ['x\ty\tcolour', f'1\t4\t{A}', f'2\t5\t{B}', f'3\t6\t{A}']),
    # hollow where insignificant, as coefficients are drawn
    (lambda ax: ax.scatter([1, 2], [4, 5], facecolors=[A, 'none'], edgecolors=A), 'points',
     ['x\ty\tcolour', f'1\t4\t{A}', '2\t5\tnone']),
    (lambda ax: ax.scatter([1, 2], [4, 5], facecolors='none', edgecolors=[A, B]), 'points',
     ['x\ty\tcolour', f'1\t4\t{A}', f'2\t5\t{B}']),
    (lambda ax: ax.errorbar([1, 2], [4, 5], yerr=1, fmt='none', ecolor=[A, B]), 'errorbar',
     ['note: error bars drawn without their points', 'x\tlo\thi\tcolour', f'1\t3\t5\t{A}', f'2\t4\t6\t{B}'])])
def test_items_of_one_series_that_differ_in_colour_are_listed_with_their_own(draw, kind, table):
    """The whole series was given the first one's colour, and the name of the
    key's entry in it."""
    def drawn(ax):
        draw(ax)
        ft.key(ax, [('manufacturing', A), ('services', B)])
    text = one_text(drawn)
    assert f'\nseries 1: unlabelled {kind.split(",")[0]} 1 ({kind})\n' in text
    assert rows(text, 1) == table
    assert f'note: manufacturing ({A})\nnote: services ({B})' in text


def test_a_scatter_coloured_by_a_variable_is_listed_with_it(tmp_path):
    """Until a figure is drawn such a scatter has the colour of any other, so
    the first `save` gave it a key entry's name and the second did not."""
    def draw(ax):
        ax.scatter([1, 2, 3], [4, 5, 6], c=[.1, .5, 1234567.8])
        ax.scatter([1, 2], [4, 5], c=[0, 0], s=[10, 20], label='firms')
        ft.key(ax, [('Portugal', A)])
    text = one_text(draw)
    assert rows(text, 1) == ['x\ty\tcolour value', '1\t4\t0.1', '2\t5\t0.5', '3\t6\t1.23457e+06']
    assert '\nseries 1: unlabelled points 1 (points)\n' in text
    assert rows(text, 2)[0] == 'note: marker size varies by point; not digested'
    fig, ax = plt.subplots()
    draw(ax)
    saved = []
    for _ in range(2):
        ft.save(fig, tmp_path / 'f')
        saved.append((tmp_path / 'f.digest.txt').read_bytes())
    assert saved[0] == saved[1]


def test_one_colour_for_all_items_is_the_colour_of_the_series():
    """However it is given: as one, as one per item, as a repeated one, or as
    that of the edges of hollow points."""
    fig, ax = plt.subplots()
    ax.scatter([1, 2], [1, 2], color=[A, A])
    ax.scatter([1, 2, 3], [1, 2, 3], facecolors=['none'] * 3, edgecolors=A)
    ax.scatter([1, 2], [1, 2], facecolors=[A, A], edgecolors=['k', 'w'])
    ax.bar([1, 2], [1, 2], color=[A, A])
    ax.bar([1, 2], [1, 2], color=A, alpha=0.3)
    ax.errorbar([1, 2], [1, 2], yerr=1, fmt='none', ecolor=A)
    series = panel(fig)['series']
    assert {s['color'] for s in series} == {A}
    assert not any('colors' in s or 'color_values' in s for s in series)


def test_the_legend_entry_of_a_scatter_coloured_by_a_variable_has_no_colour():
    def draw(ax):
        ax.scatter([1, 2], [1, 2], c=[1, 2])
        ax.plot([1, 2], [1, 2], color=A)
        ax.legend(['firms', 'fit'])
    text = one_text(draw)
    assert f'\nnote: firms\nnote: fit ({A})\n' in text
    assert f'\nseries 1: fit (line, named by the key, {A})\n' in text


def test_a_band_is_named_after_the_line_it_was_drawn_around():
    fig, ax = plt.subplots()
    for name, ls, up in (('men', '-', 0), ('women', '--', 3)):
        ax.plot([1, 2], [1 + up, 2 + up], color=ft.PALETTE[0], ls=ls, label=name)
        ft.band(ax, [1, 2], [up, 1 + up], [2 + up, 3 + up])
    ax.fill_between([1, 2], 0, 1, color=ft.PALETTE[0])   # whose, the colour does not say
    assert [s['label'] for s in panel(fig)['series']] == [
        'men', 'women', 'band: men', 'band: women', None]


def test_a_band_with_no_colour_is_not_named_after_points_of_several():
    fig, ax = plt.subplots()
    ax.scatter([1, 2], [1, 2], color=[A, B], label='firms')
    ax.fill_between([1, 2], 0, 1, facecolor='none', hatch='//')
    assert [s['label'] for s in panel(fig)['series']] == ['firms', None]


def test_a_rule_and_the_period_it_stands_in_keep_their_own_names():
    """Told by where the label stands, the rule's name went to the period,
    whose own was lost."""
    for order in (1, -1):
        fig, ax = plt.subplots()
        ax.plot([2000, 2012], [0, 1])
        for draw in (lambda ax=ax: ft.shade(ax, 2004, 2010, 'recession'),
                     lambda ax=ax: ft.shade(ax, 2005, 2007, 'its trough'),
                     lambda ax=ax: ft.refline(ax, 2006, 'reform', axis='x'),
                     lambda ax=ax: ft.refline(ax, 2004, 'start', axis='x'))[::order]:
            draw()
        p = panel(fig)
        assert {(r['value'], r['label']) for r in p['rules']} == {(2006, 'reform'), (2004, 'start')}
        assert {(s['from'], s['label']) for s in p['shades']} == {(2004, 'recession'), (2005, 'its trough')}
        assert 'notes' not in p


def test_labels_written_by_hand_name_the_rule_or_the_period_they_stand_on():
    fig, ax = plt.subplots()
    ax.axhline(0.5)
    ax.axvspan(0.6, 0.8)
    ax.axvline(0.7)
    for text, xy, coords in (('level', (0.1, 0.5), ('axes fraction', 'data')),
                             ('reform', (0.7, 0.9), ('data', 'axes fraction')),
                             ('period', (0.7, 0.1), ('data', 'axes fraction')),
                             ('neither', (0.2, 0.9), ('data', 'axes fraction'))):
        ax.annotate(text, xy=xy, xycoords=coords)
    p = panel(fig)
    assert {r['label'] for r in p['rules']} == {'level', 'reform'}
    assert [s['label'] for s in p['shades']] == ['period']
    assert [n['text'] for n in p['notes']] == ['neither']


def test_strokes_and_areas_across_the_panel_are_rules_and_spans():
    """Drawn with matplotlib's recipes, by a fraction of the panel, they were
    listed as intervals and bands from 0 to 1 of the data."""
    days = [dt.date(2000, 1, 1), dt.date(2001, 1, 1), dt.date(2002, 1, 1), dt.date(2003, 1, 1)]

    def draw(ax):
        ax.semilogy(days, [100, 150, 130, 200], label='output')
        across = ax.get_xaxis_transform()
        ax.vlines(days[1:3], 0, 1, transform=across, label='reforms', color='k')
        ax.fill_between(days, 0, 1, where=[True, True, False, False], transform=blended_transform_factory(
            ax.transData, ax.transAxes), color='.9', label='recession')
        ax.bar(days[2:3], 1, width=100, align='edge', transform=across, color='.9')
        ax.hlines(150, 0, 1, transform=ax.get_yaxis_transform())
        ax.fill_betweenx([120, 140], 0, 1, transform=ax.get_yaxis_transform(), color='.9')
        ax.legend()
    text = one_text(draw)
    assert text.endswith('\n2003-01-01\t200\n\n'
                         'reference line: x = 2001-01-01 "reforms"\nreference line: x = 2002-01-01 "reforms"\n'
                         'reference line: y = 150\n'
                         'shaded: x from 2000-01-01 to 2001-01-01 "recession"\nshaded: y from 120 to 140\n'
                         'shaded: x from 2002-01-01 to 2002-04-11\n')


@pytest.mark.parametrize('limits', [None, (0, 1), (100, 200)])
@pytest.mark.parametrize(('draw', 'what'), [
    (lambda ax: ax.scatter([1, 2, 3], [.03] * 3, marker='|', transform=ax.get_xaxis_transform()), 'markers'),
    (lambda ax: ax.plot([1, 2, 3], [.03] * 3, '|', transform=ax.get_xaxis_transform()), 'a line'),
    (lambda ax: ax.vlines([1, 2], 0, .2, transform=ax.get_xaxis_transform()), 'strokes'),
    (lambda ax: ax.fill_between([1, 2], .9, 1, transform=ax.get_xaxis_transform()), 'a filled area'),
    (lambda ax: ax.fill_between([.1, .2], 0, 1, transform=ax.transAxes), 'a filled area'),
    (lambda ax: ax.plot([.1, .2], [.9, .9], transform=ax.transAxes), 'a line'),
    (lambda ax: ax.scatter([.5], [.5], transform=ax.transAxes), 'markers'),
    (lambda ax: ax.fill_between([1, 2], 3, 4, transform=Affine2D().rotate_deg(90) + ax.transData), 'a filled area')])
def test_what_stands_at_a_height_of_the_panel_is_no_value(draw, what, limits):
    """A rug, a swatch drawn by hand as a key: their heights were recorded as
    data, the swatch as a reference line, whatever the limits."""
    def drawn(ax):
        ax.plot([0, 3], [0, 1])
        draw(ax)
        ax.set(xlim=limits, ylim=limits)
    text = one_text(drawn)
    assert text.endswith(f'\n3\t1\n\nnot digested: {what} drawn outside data coordinates\n')


def test_a_series_moved_apart_from_another_keeps_its_values():
    """A level one shifted by some points was taken for a reference line."""
    def draw(ax):
        points = ScaledTranslation(3 / 72, 0, ax.figure.dpi_scale_trans)
        ax.plot([0, 1], [3, 3], transform=ax.transData + points)
        ax.plot([0, 1], [3, 4], transform=Affine2D().translate(-.1, 0) + ax.transData)
        ax.vlines([0, 1], 2, 3, transform=ax.transData + points)
        ax.scatter([0, 1], [3, 4], transform=ax.transData + points)
        ax.axhline(3, label='three')
        ax.plot([0, 1], [5, 5], transform=ax.get_yaxis_transform() + points)
    text = one_text(draw)
    assert [rows(text, k)[1:] for k in (1, 2, 3, 4)] == [
        ['0\t3', '1\t3'], ['0\t3', '1\t4'], ['0\t2\t3', '1\t2\t3'], ['0\t3', '1\t4']]
    assert text.endswith('\nreference line: y = 3 "three"\nreference line: y = 5\n')


def test_points_given_in_the_units_of_a_projection_keep_them():
    """As those a map takes in degrees, with a transform to the units of its
    axes before the axes' own."""
    class Projection(Transform):
        input_dims = output_dims = 2

        def transform_non_affine(self, values):
            return np.radians(values) * [1, 2]

    def draw(ax):
        ax.scatter([-9, -8], [38, 41], transform=Projection() + ax.transData)
        ax.scatter([], [], transform=ax.transAxes)   # nothing to remark on
    text = one_text(draw)
    assert rows(text, 1) == ['x\ty', '-9\t38', '-8\t41'] and 'not digested' not in text


def test_a_rule_or_a_span_takes_the_label_it_was_drawn_with():
    """Its legend entry was a note, and gave its name to the unlabelled
    series of its colour. The label `refline` writes comes first."""
    def draw(ax):
        ax.plot([1, 2], [1, 2], color=A)
        ax.axhline(1, color=A, label='target')
        ax.axvspan(1, 1.5, color=B, label='recession')
        ax.axhspan(1.2, 1.4, color='.9', label='the  range')
        ft.refline(ax, 1.5, 'the mean')
        ax.legend()
    text = one_text(draw)
    assert f'\nseries 1: unlabelled line 1 (line, {A})\n' in text
    assert text.endswith('\nreference line: y = 1 "target"\nreference line: y = 1.5 "the mean"\n'
                         'shaded: x from 1 to 1.5 "recession"\nshaded: y from 1.2 to 1.4 "the range"\n')


def test_a_text_written_beside_a_rule_or_in_a_span_names_it():
    """Also when placed by a transform, as `ax.text` places it, and in a span
    across the panel's width."""
    def draw(ax):
        ax.plot([0, 10], [0, 3])
        ax.axhline(1)
        ax.axvline(5)
        ax.axvspan(7, 9)
        ax.axhspan(2, 2.5)
        ax.axhspan(2.6, 2.8)
        ax.text(.02, 1, 'parity', transform=offset_copy(ax.get_yaxis_transform(), ax.figure, 0, 3, 'points'))
        ax.annotate('reform', xy=(5, .9), xycoords=ax.get_xaxis_transform())
        ax.text(8, 1.02, 'crisis', transform=ax.get_xaxis_transform())
        ax.text(.02, 2.25, 'target zone', transform=ax.get_yaxis_transform(), va='center')
        ax.annotate('alarm', xy=(.1, 2.7), xycoords=('axes fraction', 'data'))
        ax.text(1, .5, 'on nothing', transform=ax.get_xaxis_transform(), color=B)
        ax.text(.5, .5, 'N = 2', transform=ax.transAxes)
    text = one_text(draw)
    assert text.endswith('\nreference line: y = 1 "parity"\nreference line: x = 5 "reform"\n'
                         'shaded: x from 7 to 9 "crisis"\nshaded: y from 2 to 2.5 "target zone"\n'
                         f'shaded: y from 2.6 to 2.8 "alarm"\nnote: on nothing ({B})\nnote: N = 2 (#000000)\n')


def test_a_table_written_along_a_panel_names_no_span():
    """The sample sizes at its foot, or a column of values beside its rows,
    every other one shaded; nor do two texts in one span."""
    def draw(ax):
        ft.dotplot(ax, ['a', 'b', 'c'], [1, 2, 3])
        ax.axhspan(.5, 1.5, color='.95')
        ax.axvspan(1, 2, color='.95')
        for row in range(3):
            ax.text(1.02, row, f'{row}.5', transform=ax.get_yaxis_transform())
        for name, height in (('boom', .9), ('n = 40', .05)):
            ax.text(1.5, height, name, transform=ax.get_xaxis_transform())
    text = one_text(draw)
    assert '\nshaded: y from 0.5 to 1.5\nshaded: x from 1 to 2\n' in text
    assert [line.split(' (')[0] for line in text.splitlines() if line.startswith('note')] == [
        'note: 0.5', 'note: 1.5', 'note: 2.5', 'note: boom', 'note: n = 40']


@pytest.mark.parametrize('coords', ['transform', 'pair'])
def test_a_row_of_texts_names_no_rule(coords):
    """The sample sizes along an event study, dated or not, of which one
    stands on the rule at the treatment; a column of estimates beside its
    rows; and the values two lines end at, one of them on the zero rule."""
    def written(ax, x, y, text, along):
        by = ax.get_xaxis_transform() if along == 'x' else ax.get_yaxis_transform()
        if coords == 'transform':
            ax.text(x, y, text, transform=by, color=B)
        else:
            ax.annotate(text, (x, y), (0, 5), textcoords='offset points', color=B,
                        xycoords=('data', 'axes fraction') if along == 'x' else ('axes fraction', 'data'))

    def study(ax):
        ft.pointrange(ax, range(-3, 4), [0] * 7, [-1] * 7, [1] * 7)
        ft.refline(ax, 0, axis='x')
        for x in range(-3, 4):
            written(ax, x, .94, 250 + x, 'x')

    def dated(ax):
        days = pd.date_range('2015-01-01', periods=3, freq='YS')
        ax.plot(days, [1, 2, 3])
        ax.axvline(days[1])
        for day, n in zip(days, (249, 250, 251)):
            written(ax, day, .95, f'n={n}', 'x')

    def column(ax):
        ft.dotplot(ax, ['a', 'b', 'c'], [1, 2, 3])
        ax.axhline(1, color='.9')
        for row in range(3):
            written(ax, .98, row, f'0.{249 + row}', 'y')

    def ends(ax):
        ax.plot([1, 2], [1, 0])
        ax.plot([1, 2], [0, 2])
        ft.refline(ax, 0)
        written(ax, 1.01, 0, 'A 250', 'y')
        written(ax, 1.01, 2, 'B 2.0', 'y')

    for draw in (study, dated, column, ends):
        text = one_text(draw)
        assert '250' in text and '"250' not in text and '250"' not in text
        notes = [line for line in text.splitlines() if line.startswith('note')]
        assert any('250' in note for note in notes)
        assert len(notes) == {study: 7, ends: 2}.get(draw, 3)


def test_rules_periods_and_notes_at_dates_and_categories_are_read(tmp_path):
    """Their labels are anchored at the date or the name given, which is no
    number; `save` failed on the figure."""
    fig, ax = plt.subplots()
    ax.plot([dt.date(2000, 1, 1), dt.date(2010, 1, 1)], [0, 1])
    ft.refline(ax, dt.date(2005, 6, 1), 'reform', axis='x')
    ft.shade(ax, np.datetime64('2007-01-01'), np.datetime64('2009-01-01'), 'crisis')
    ax.annotate('peak', xy=(pd.Timestamp(2002, 1, 1), 0.8))
    p = panel(fig)
    assert p['rules'] == [{'axis': 'x', 'value': '2005-06-01', 'label': 'reform'}]
    assert p['shades'] == [{'axis': 'x', 'from': '2007-01-01', 'to': '2009-01-01', 'label': 'crisis'}]
    assert [(q['text'], q['x']) for q in p['points']] == [('peak', '2002-01-01')]
    ft.save(fig, tmp_path / 'dates')

    fig, ax = plt.subplots()
    ax.plot(['a', 'b', 'c'], [1, 2, 3])
    ft.refline(ax, 'b', 'the middle one', axis='x')
    assert panel(fig)['rules'] == [{'axis': 'x', 'value': 'b', 'label': 'the middle one'}]
    ft.save(fig, tmp_path / 'names')


@pytest.mark.parametrize(('freq', 'periods'), [
    ('YS', ['2015', '2016', '2017']), ('QS', ['2015Q1', '2015Q2', '2015Q3']),
    ('MS', ['2015-01', '2015-02', '2015-03']), ('D', ['2015-01-01', '2015-01-02', '2015-01-03'])])
def test_dates_drawn_by_pandas_are_the_periods_of_its_axis(freq, periods):
    """Pandas plots them by the number of periods since 1970; read as days
    they were dates in 1970."""
    fig, ax = plt.subplots()
    index = pd.date_range('2015-01-01', periods=3, freq=freq)
    pd.Series([1.0, 2.0, 3.0], index=index).plot(ax=ax, label='output')
    ft.refline(ax, index[1], 'reform', axis='x')
    p = panel(fig)
    assert p['xkind'] == 'date' and p['series'][0]['x'] == periods
    assert p['rules'][0]['value'] == periods[1]
    ax.axvline(index[1].to_period(index.freqstr[0]).ordinal + 0.5)
    assert panel(fig)['rules'][1]['value'].startswith('201')


def test_only_periods_are_read_as_periods():
    """Pandas leaves the frequency on the axis when it is cleared, and gives
    one to durations, whose positions count nanoseconds, or microseconds from
    pandas 3."""
    fig, (a, b) = plt.subplots(1, 2)
    pd.Series([1.0, 2.0], index=pd.timedelta_range('0D', periods=2, freq='D')).plot(ax=a)
    pd.Series([1.0, 2.0], index=pd.date_range('2015-01-01', periods=2, freq='MS')).plot(ax=b)
    b.clear()
    b.plot([10, 20], [1, 2])
    pa, pb = digest.describe(fig)['panels']
    assert pa['xkind'] == 'number'
    assert pa['series'][0]['x'] in ([0, 86400 * 10 ** 9], [0, 86400 * 10 ** 6])
    assert (pb['xkind'], pb['series'][0]['x']) == ('number', [10, 20])


def test_business_days_are_read_without_a_warning():
    fig, ax = plt.subplots()
    pd.Series([1.0, 2.0, 3.0], index=pd.bdate_range('2015-01-02', periods=3)).plot(ax=ax)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert panel(fig)['series'][0]['x'] == ['2015-01-02', '2015-01-05', '2015-01-06']


def test_a_period_named_on_any_axis_has_its_label_in_its_middle():
    """The middle is that of the band as plotted: two names have none, and
    two dates one that pandas rounds to a whole period."""
    fig, (a, b) = plt.subplots(1, 2)
    a.plot(['a', 'b', 'c', 'd'], [1, 2, 3, 4])
    index = pd.date_range('2015-01-01', periods=6, freq='YS')
    pd.Series(np.arange(6.0), index=index).plot(ax=b)
    for ax, first, last in ((a, 'b', 'd'), (b, index[1], index[3])):
        _, label = ft.shade(ax, first, last, 'crisis')
        span = panel(fig)['shades'] if ax is a else digest.describe(fig)['panels'][1]['shades']
        ends = [float(np.ravel(ax.convert_xunits(v))[0]) for v in (first, last)]
        assert label.xy[0] == pytest.approx(sum(ends) / 2)
        assert span[0]['label'] == 'crisis'


def test_a_label_taken_off_or_hidden_names_nothing():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    _, gone = ft.refline(ax, 0.5, 'gone')
    _, hidden = ft.shade(ax, 0.2, 0.4, 'hidden')
    _, edited = ft.refline(ax, 0.7, 'first')
    gone.remove()
    hidden.set_visible(False)
    edited.set_text('second')
    ax.text(0.9, 0.1, 'loose')
    p = panel(fig)
    assert [(r['value'], r.get('label')) for r in p['rules']] == [(0.5, None), (0.7, 'second')]
    assert 'label' not in p['shades'][0] and 'notes' not in p
    assert [q['text'] for q in p['points']] == ['loose']


def test_a_text_at_a_date_is_read():
    fig, ax = plt.subplots()
    ax.plot([dt.date(2000, 1, 1), dt.date(2010, 1, 1)], [0, 1])
    ax.text(dt.date(2005, 1, 1), 0.2, 'here')
    assert [(q['text'], q['x']) for q in panel(fig)['points']] == [('here', '2005-01-01')]


def test_error_bars_drawn_for_some_points_go_to_those_points():
    """Which ones `errorevery` drew is told by where the bars stand. Of two
    points at one x, a bar is the one's it goes through; one that goes through
    both is no one's to say."""
    fig, (a, b, c) = plt.subplots(1, 3)
    a.errorbar([1, 1, 2, 2], [1, 5, 2, 6], yerr=0.5, errorevery=(1, 2), fmt='o')
    b.errorbar(np.arange(4) + 1e10, [1, 2, 3, 4], yerr=0.5, errorevery=2, fmt='o')
    c.errorbar([1, 1], [1, 1.2], yerr=0.5, errorevery=2, fmt='o')
    pa, pb, pc = digest.describe(fig)['panels']
    assert pa['series'][0]['lo'] == [None, 4.5, None, 5.5]
    assert pb['series'][0]['lo'] == [0.5, None, 2.5, None]
    assert pc['series'][0]['lo'] == [None, None]
    assert pc['incomplete'] == ['1 error bars that may be of several points not digested; see the image']


@pytest.mark.parametrize('draw', [
    lambda ax, x: ax.scatter(x, np.ma.masked_equal(x, 3.0)),
    lambda ax, x: ax.scatter(x, x, c=np.where(x == 3, np.nan, x))], ids=['masked', 'no colour'])
def test_a_point_the_scatter_leaves_out_keeps_its_value_out_of_the_companion(draw):
    fig, ax = plt.subplots()
    draw(ax, np.arange(1, 5.0))
    rows = [line.split('\t')[:2] for line in companion(fig).splitlines() if '\t' in line]
    assert rows == [['x', 'y'], ['1', '1'], ['2', '2'], ['NA', 'NA'], ['4', '4']]


def test_an_error_missing_on_one_side_is_missing():
    """Matplotlib draws nothing of a bar one end of which is missing."""
    fig, ax = plt.subplots()
    ax.errorbar([1, 2], [1, 2], yerr=[[np.nan, 0.5], [1, 1]], fmt='o')
    s = panel(fig)['series'][0]
    assert (s['lo'], s['hi']) == ([None, 1.5], [None, 3])


def test_missing_error_bars_leave_a_gap_and_not_an_error():
    fig, (a, b, c, d) = plt.subplots(1, 4)
    a.errorbar([1, 2, 3], [1, np.nan, 3], yerr=[0.5, np.nan, 1], fmt='o')
    b.bar(['x', 'y', 'z'], [1, 2, 3], yerr=[0.5, np.nan, 1])
    c.errorbar([1, 2, 3, 4], [1, 2, 3, 4], yerr=0.5, errorevery=2, fmt='o')
    d.errorbar([1, 2], [5, 6], xerr=[0.5, np.nan], yerr=[np.nan, 1], fmt='o')
    pa, pb, pc, pd_ = (p['series'][0] for p in digest.describe(fig)['panels'])
    assert (pa['y'], pa['lo'], pa['hi']) == ([1, None, 3], [0.5, None, 2], [1.5, None, 4])
    assert (pb['x'], pb['lo'], pb['hi']) == (['x', None, 'z'], [0.5, None, 2], [1.5, None, 4])
    assert (pc['lo'], pc['hi']) == ([0.5, None, 2.5, None], [1.5, None, 3.5, None])
    assert (pd_['lo'], pd_['hi'], pd_['xlo'], pd_['xhi']) == ([None, 5], [None, 7], [0.5, None], [1.5, None])


def test_a_panel_letter_names_no_series():
    """Only a key names a series by colour. A panel letter in the colour of
    an unlabelled line, written as an annotation, as text or as anchored
    text, is a note and leaves the line unnamed."""
    from matplotlib.offsetbox import AnchoredText
    fig, (a, b, c) = plt.subplots(1, 3)
    for ax in (a, b, c):
        ax.plot([1, 2], [1, 2], color='black')
    a.annotate('(a)', xy=(0.02, 0.95), xycoords='axes fraction', color='black')
    b.text(0.02, 0.95, '(b)', transform=b.transAxes, color='black')
    c.add_artist(AnchoredText('(c)', loc='upper left', prop={'color': 'black'}))
    for p, letter in zip(digest.describe(fig)['panels'], 'abc', strict=True):
        s = p['series'][0]
        assert (s['label'], s.get('named_by')) == (None, None), letter
        assert p['notes'] == [{'text': f'({letter})', 'color': '#000000'}]


def test_text_inside_offset_boxes_is_read_line_by_line():
    """A key whose words differ in colour is packed from offset boxes, since
    `key` colours whole lines. Each of its lines is a note, and a line in
    one colour names the unlabelled series drawn in it. Anchored text is a
    note too, and an annotation box pinned to a data point names the point."""
    from matplotlib.offsetbox import (
        AnchoredOffsetbox,
        AnchoredText,
        AnnotationBbox,
        HPacker,
        TextArea,
        VPacker,
    )

    def row(parts):
        return HPacker(children=[TextArea(t, textprops={'color': c}) for t, c in parts],
                       pad=0, sep=0, align='baseline')
    fig, ax = plt.subplots()
    ax.scatter([1, 2], [1, 2], color=ft.PALETTE[0])
    rows = [row([('●  ', ft.PALETTE[0]), ('observed', ft.PALETTE[0])]),
            row([('without the ', ft.GREY['text']), ('workers', ft.PALETTE[1]),
                 (' term', ft.GREY['text'])])]
    ax.add_artist(AnchoredOffsetbox(loc='upper left', frameon=False,
                                    child=VPacker(children=rows, align='left', pad=0, sep=4)))
    ax.add_artist(AnchoredText('source: INE', loc='lower right'))
    ax.add_artist(AnnotationBbox(TextArea('peak'), (2, 2), xybox=(20, 0),
                                 boxcoords='offset points'))
    p = panel(fig)
    grey, first, second = (digest._color(c) for c in (ft.GREY['text'], *ft.PALETTE[:2]))
    assert p['notes'][:2] == [
        {'text': '● observed', 'color': first},
        {'text': 'without the workers term',
         'parts': [{'text': 'without the', 'color': grey}, {'text': 'workers', 'color': second},
                   {'text': 'term', 'color': grey}]}]
    assert p['notes'][2]['text'] == 'source: INE' and len(p['notes']) == 3
    assert [(q['text'], q['x'], q['y']) for q in p['points']] == [('peak', 2, 2)]
    assert (p['series'][0]['label'], p['series'][0]['named_by']) == ('● observed', 'key')
    text = companion(fig)
    assert f'\nnote: ● observed ({first})\nnote: without the workers term\nnote: source: INE' in text
    assert '\npoint: peak at 2, 2' in text


def test_legend_entries_are_the_series_labels_and_are_not_repeated():
    """A legend shows the labels its series already carry, so its entries
    add nothing, only its title. Entries given to unlabelled series
    (`ax.legend(['A', 'B'])`) name them through their handles' colours."""
    fig, (a, b) = plt.subplots(1, 2)
    a.plot([1, 2], [1, 2], label='Portugal')
    a.bar([1, 2], [1, 2], label='firms')
    a.legend(title='Region')
    b.plot([1, 2], [1, 2])
    b.plot([1, 2], [2, 1])
    b.legend(['A', 'B'])
    pa, pb = digest.describe(fig)['panels']
    assert sorted(s['label'] for s in pa['series']) == ['Portugal', 'firms']
    assert pa['notes'] == [{'text': 'Region'}]
    assert [(s['label'], s.get('named_by')) for s in pb['series']] == [('A', 'key'), ('B', 'key')]
    assert [n['text'] for n in pb['notes']] == ['A', 'B']


def test_date_axes_read_as_iso_dates_and_twins_are_marked():
    fig, ax = plt.subplots()
    days = [dt.date(2000, 1, 1), dt.date(2001, 7, 1)]
    ax.plot(days, [1, 2], label='s')
    tw = ax.twinx()
    tw.plot(days, [10, 20], label='t')
    d = digest.describe(fig)
    assert d['panels'][0]['xkind'] == 'date'
    assert d['panels'][0]['series'][0]['x'] == ['2000-01-01', '2001-07-01']
    assert d['panels'][1]['twin_of'] == 0 and d['panels'][1]['series'][0]['label'] == 't'


def body(text):
    """A companion's text after the lines about its files."""
    return text.split('\n\n', 1)[1]


def test_what_a_figure_says_outside_its_panels_is_recorded():
    """Its shared axis labels, its source and its legend, whose entries that
    are the labels of a series or a rule say nothing new; the others name the
    series drawn as their samples are."""
    def draw(fig):
        a, b = fig.subplots(1, 2, sharey=True)
        a.plot([1, 2], [1, 2], label='men', color=A)
        a.axhline(1, label='parity')
        b.plot([1, 2], [2, 1], color=B)
        fig.suptitle('Pay')
        fig.supxlabel('Year')
        fig.supylabel('Share,\nper cent')
        fig.text(.01, .01, 'Source:  INE', color='.5')
        fig.text(.5, .5, 'unseen', visible=False)
        fig.add_artist(AnchoredText('preliminary', 'upper left', bbox_to_anchor=(0, 1), bbox_transform=fig.transFigure))
        others = [Line2D([], [], color='.5'), Line2D([], [], linestyle='', label='not drawn')]
        fig.legend([*a.lines, *b.lines, *others], ['men', 'parity', 'women', 'children', 'of 15 and over'],
                   title='Workers')
    text = body(one_text(draw, whole=True))
    assert text.startswith('title: Pay\nx: Year\ny: Share, per cent\nnote: Source: INE (#808080)\n'
                           'note: preliminary (#000000)\nnote: Workers\nnote: children (#808080)\n'
                           'note: of 15 and over\n\npanel 1\nx: (number)\n')
    assert f'\npanel 2\nx: (number)\ny: (number)\n\nseries 1: women (line, named by the key, {B})\n' in text
    assert 'unseen' not in text


def test_every_title_of_a_panel_and_its_secondary_axes_are_recorded():
    def draw(ax):
        ax.plot([1, 2], [1, 2])
        ax.set_title('(a)', loc='left')
        ax.set_title('Employment', loc='center')
        ax.set_xlabel('Days')
        ax.secondary_xaxis('top', functions=(lambda x: x * 24, lambda x: x / 24)).set_xlabel('Hours')
        ax.secondary_yaxis('right')   # with nothing to say
    assert body(one_text(draw)).startswith('panel 1\ntitle: (a)\ntitle: Employment\nx: Days (number)\ny: (number)\n'
                                           'second x axis: Hours\n\nseries 1')


def test_an_inset_is_a_panel_after_the_others():
    """So the numbers of the others stay. One in an inset is its own."""
    def draw(fig):
        a, b = fig.subplots(1, 2)
        a.plot([1, 2], [1, 2], label='whole')
        b.plot([1, 2], [1, 2], label='other')
        inset = a.inset_axes((.1, .6, .3, .3))
        inset.plot([1, 1.1], [1, 1.1], label='part')
        inset.inset_axes((.5, .5, .4, .4)).plot([1, 2], [1, 2], label='part of it')
        b.inset_axes((.1, .6, .3, .3)).set_visible(False)
    text = one_text(draw, whole=True)
    assert [line for line in text.splitlines() if line.startswith(('panel', 'series'))] == [
        'panel 1', f'series 1: whole (line, {A})', 'panel 2', f'series 1: other (line, {A})',
        'panel 3, an inset in panel 1', f'series 1: part (line, {A})',
        'panel 4, an inset in panel 3', f'series 1: part of it (line, {A})']


def test_what_a_colour_bar_shows_is_said_on_its_panels():
    """It is no panel, and its label, the unit of the values, was nowhere."""
    def draw(fig):
        a, b, c, d = fig.subplots(1, 4)
        fig.colorbar(a.imshow([[1, 2], [3, 4]]), label='Share, %')
        fig.colorbar(b.scatter([1, 2], [1, 2], c=[1, 2]), cax=b.inset_axes((1.1, 0, .05, 1))).ax.set_title('GDP')
        fig.colorbar(c.imshow([[1, 2], [3, 4]]), ax=[c, d], orientation='horizontal', label='Both')
        fig.colorbar(d.imshow([[1, 2], [3, 4]]), cax=c.inset_axes((1.1, 0, .05, 1)))   # with no label
    text = one_text(draw, whole=True)
    assert [line for line in text.splitlines() if line.startswith(('panel', 'colour bar'))] == [
        'panel 1', 'colour bar: Share, %', 'panel 2', 'colour bar: GDP', 'panel 3', 'colour bar: Both',
        'panel 4', 'colour bar: Both']
    assert '\ny: (number)\ncolour bar: Share, %\n\nimage: ' in text


def test_the_panels_of_subfigures_are_side_by_side():
    """Each axes knows its place in its own subfigure, so the second panel was
    a second axis over the first. Two scales of one panel still are."""
    def draw(fig):
        for half, name in zip(fig.subfigures(1, 2), ('Left half', 'Right half'), strict=True):
            half.suptitle(name)
            ax = half.subplots()
            ax.plot([1, 2], [1, 2])
            ax.twinx().plot([1, 2], [3, 4])
    text = body(one_text(draw, whole=True))
    assert text.startswith('note: Left half (#000000)\nnote: Right half (#000000)\n\npanel 1\n')
    assert [line for line in text.splitlines() if line.startswith('panel')] == [
        'panel 1', 'panel 2, a second axis over panel 1', 'panel 3', 'panel 4, a second axis over panel 3']


def test_an_axes_placed_as_it_is_drawn_is_no_second_axis():
    """One that a divider puts beside a panel, for a colour bar or a margin,
    has the panel's own place until it is drawn."""
    def draw(fig):
        ax = fig.subplots()
        image = ax.imshow([[1, 2], [3, 4]])
        divider = make_axes_locatable(ax)
        fig.colorbar(image, cax=divider.append_axes('right', '5%', pad=.1), label='Share')
        divider.append_axes('top', '20%', sharex=ax).plot([0, 1], [1, 2])
        alone = fig.add_axes((.1, .1, .2, .2))
        alone.twinx().plot([0, 1], [1, 2])
    assert [line for line in one_text(draw, whole=True).splitlines() if line.startswith(('panel', 'y'))] == [
        'panel 1', 'y: (number)', 'panel 2', 'y: Share (number)', 'panel 3', 'y: (number)',
        'panel 4', 'y: (number)', 'panel 5, a second axis over panel 4', 'y: (number)']


def test_a_table_is_remarked_on_and_a_3d_panel_read_by_its_labels():
    """Once drawn, a 3D panel's artists hold places on the page, which were
    listed as data, and the third coordinate was nowhere."""
    def draw(ax):
        ax.table([['1', '2']])
    assert one_text(draw).endswith('\n\nnot digested: Table not digested; see the image\n')

    def solid(fig):
        ax = fig.add_subplot(projection='3d')
        ax.scatter([1, 2], [3, 4], [5, 6])
        ax.plot_surface(*np.meshgrid([0., 1], [0., 1]), np.ones((2, 2)))
        ax.set(title='Wages', xlabel='Age', ylabel='Schooling', zlabel='Log wage')
    assert body(one_text(solid, whole=True)) == (
        'panel 1\ntitle: Wages\nx: Age (number)\ny: Schooling (number)\nz: Log wage (number)\n\n'
        'not digested: a 3D panel; see the image\n')


def test_boxes_and_bars_at_dates_are_read_as_dates():
    """A box kept the time a text at the same date does not, and a timeline's
    bars started at a count of days."""
    def draw(ax):
        ax.barh(['plan', 'write'], [31, 366.5], left=[dt.date(2000, 1, 1), dt.date(2000, 2, 1)])
        ax.annotate('text', xy=(pd.Timestamp(2000, 7, 1), 'plan'))
        ax.add_artist(AnnotationBbox(TextArea('box'), (pd.Timestamp(2000, 7, 1), 'plan')))
    text = one_text(draw)
    assert rows(text, 1) == ['note: values are lengths in days', 'category\tvalue\tbase',
                             'plan\t31\t2000-01-01', 'write\t366.5\t2000-02-01']
    assert '\npoint: text at 2000-07-01, plan (#000000)\npoint: box at 2000-07-01, plan (#000000)\n' in text

    def upright(ax):
        ax.bar([1, 2], [31, 60], bottom=dt.date(1970, 1, 1))
        ax.add_patch(plt.Rectangle((3, 10957), .5, 7))
    text = one_text(upright)
    assert rows(text, 1)[1:] == ['category\tvalue\tbase', '1\t31\t1970-01-01', '2\t60\t1970-01-01']
    assert rows(text, 2)[0].endswith('read as vertical bars; values are lengths in days')
    assert rows(text, 2)[1:] == ['category\tvalue\tbase', '3.25\t7\t2000-01-01']


def test_an_image_placed_by_hand_says_where_its_first_row_is():
    """Of two that mirror each other, nothing told which was which. By itself
    the order of the extent says it."""
    def image(**kw):
        return next(line for line in one_text(lambda ax: ax.imshow([[1, 2], [3, 4]], **kw)).splitlines()
                    if line.startswith('image'))
    given = 'image: grid 2x2, extent 0 1 5 6, first row at y = {}, values from 1 to 4'
    assert image(extent=(0, 1, 5, 6)) == given.format(6)
    assert image(extent=(0, 1, 5, 6), origin='lower') == given.format(5)
    assert image() == 'image: grid 2x2, extent -0.5 1.5 1.5 -0.5, values from 1 to 4'
    assert image(origin='lower') == 'image: grid 2x2, extent -0.5 1.5 -0.5 1.5, values from 1 to 4'
    # the cells of an uneven grid run from the bottom, whatever the origin of an image is by default
    text = one_text(lambda ax: ax.pcolorfast([0, 1, 3], [0, 1, 4], np.array([[1., 2], [3, 4]])))
    assert '\nimage: grid 2x2, extent 0 3 0 4, first row at y = 0, values from 1 to 4\n' in text


def test_small_image_grids_are_digested_in_full_and_large_ones_flagged():
    fig, (a, b) = plt.subplots(1, 2)
    a.imshow(np.arange(4).reshape(2, 2))
    b.imshow(np.zeros((50, 50)))
    d = digest.describe(fig)
    assert d['panels'][0]['images'][0]['values'] == [[0, 1], [2, 3]]
    assert 'values' not in d['panels'][1]['images'][0] and d['panels'][1]['incomplete']


def test_a_mark_hidden_by_its_missing_colour_is_missing_however_it_was_coloured():
    """By `set_array`, `plotnonfinite` or the `array` of strokes, the value
    under the mask was listed."""
    z = np.ma.array([1, 2, 3.], mask=[0, 1, 0])

    def draw(ax):
        ax.scatter([1, 2, 3], [1, 77, 3]).set_array(z)
        ax.scatter([1, 2, 3], [1, 77, 3], c=z, plotnonfinite=True)
        ax.vlines([1, 2, 3], 0, [1, 77, 3], array=z)
        ax.scatter([1, 2, 3], [1, 77, 3], facecolors='none', lw=1).set_array(z)
    text = one_text(draw)
    assert '77' not in text
    for k in (1, 2, 4):
        assert rows(text, k) == ['x\ty\tcolour value', '1\t1\t1', 'NA\tNA\tNA', '3\t3\t3']
    assert rows(text, 3) == ['at\tfrom\tto\tcolour value', '1\t0\t1\t1', '3\t0\t3\t3']


def test_a_mark_drawn_without_its_colour_is_listed():
    """In the colour given for a missing value, or by an outline or a colour
    of its own."""
    z = np.ma.array([1, 2, 3.], mask=[0, 1, 0])
    grey = plt.get_cmap('viridis').with_extremes(bad='0.5')

    def draw(ax):
        ax.scatter([1, 2, 3], [1, 77, 3], c=z, cmap=grey, plotnonfinite=True)
        ax.vlines([1, 2, 3], 0, [1, 77, 3], array=z, cmap=grey)
        ax.scatter([1, 2, 3], [1, 77, 3], c=z, edgecolors='k', lw=1, plotnonfinite=True)
        ax.scatter([1, 2, 3], [1, 77, 3], facecolors='none', edgecolors='k', lw=1).set_array(z)
        ax.vlines([1, 2, 3], 0, [1, 77, 3], colors='k', array=z)
    text = one_text(draw)
    for k in (1, 3, 4):
        assert rows(text, k)[2] == '2\t77\tNA'
    for k in (2, 5):
        assert rows(text, k)[2] == '2\t0\t77\tNA'


def test_log_scales_and_reference_curves_are_marked():
    fig, ax = plt.subplots()
    ax.plot([1, 10, 100], [1, 2, 3], label='s')
    ax.set_xscale('log')
    ft.refcurve(ax, [1, 100], [1, 3])
    p = panel(fig)
    assert p['xscale'] == 'log'
    assert [s.get('role') for s in p['series']] == [None, 'guide']
    text = companion(fig)
    assert '(line, reference curve, ' in text and ', guide' not in text


def test_the_companion_states_each_panel_series_rule_and_note():
    fig, (a, b) = plt.subplots(1, 2)
    a.plot([2000, 2001], [1.0, 2.5], label='north')
    ft.refline(a, 1.5, 'mid')
    ft.shade(a, 2000.2, 2000.4, 'slump')
    a.set_ylabel('Share\twith a tab')
    a.set_title('Left')
    b.bar(['x', 'y'], [3, 4], label='counts')
    b.annotate('peak', xy=(1, 4))
    b.text(0.5, 0.9, 'N = 2', transform=b.transAxes)
    files = [('fig.pdf', 5.9, 4.425), ('fig_slides.pdf', 4.1, 3.075)]
    text = digest.companion('fig', '../code/doc.py:12', files, digest.describe(fig))
    assert text.splitlines()[:5] == [
        'figure: fig', 'source: ../code/doc.py:12', 'file: fig.pdf, 5.9 x 4.425 in',
        'file: fig_slides.pdf, 4.1 x 3.075 in',
        ('digest: every plotted value, one per line, to six significant digits; '
         'tab-separated columns')]
    assert '\npanel 1\ntitle: Left\nx: (number)\ny: Share with a tab (number)\n' in text
    assert '\nseries 1: north (line, #0077bb)\nx\ty\n2000\t1\n2001\t2.5\n' in text
    assert '\nreference line: y = 1.5 "mid"\nshaded: x from 2000.2 to 2000.4 "slump"\n' in text
    assert '\npanel 2\nx: (category)\ny: (number)\n' in text
    assert '\nseries 1: counts (bars, vertical, #0077bb)\ncategory\tvalue\nx\t3\ny\t4\n' in text
    assert '\npoint: peak at y, 4 (#000000)\nnote: N = 2 (#000000)\n' in text
    assert text.endswith('\n') and not text.endswith('\n\n') and '\r' not in text
    assert digest.companion_files(text) == ['fig.pdf', 'fig_slides.pdf']


def test_the_digest_is_the_same_drawn_or_not_and_at_any_size():
    """`save` reads the digest before drawing, and leaves undrawn a figure
    whose PDFs are current; a notebook may have drawn the figure first. The
    placement that runs at each draw moves and wraps labels, which the
    digest does not record, so the companion is the same either way."""
    def build():
        fig, (a, b) = plt.subplots(1, 2, figsize=(8, 4))
        yr = np.arange(2000, 2016)
        a.plot(yr, np.sin(yr / 3), label='a label long enough to be wrapped')
        a.plot(yr, np.cos(yr / 3), label='short')
        ft.refline(a, 0.5, 'a rule')
        ft.label_lines(a)
        b.plot([1, 2, 3], [1, 2, 3], color=ft.PALETTE[0])
        b.plot([1, 2, 3], [3, 2, 1], color=ft.PALETTE[1])
        ft.key(b, [('up', ft.PALETTE[0]), ('down', ft.PALETTE[1])])
        ft.label_points(b, [1, 3], [1, 1], ['p', 'q'])
        return fig

    def read(fig):
        d = digest.describe(fig)
        d.pop('size_in')
        return d

    undrawn = read(build())
    fig = build()
    fig.canvas.draw()
    assert read(fig) == undrawn
    fig.set_size_inches(4.1, 2.0)
    fig.canvas.draw()
    assert read(fig) == undrawn


def test_a_companion_keeps_every_point_of_a_long_series():
    fig, ax = plt.subplots()
    n = 12_007
    ax.plot(np.arange(n), np.arange(n) * 0.5, label='long')
    rows = companion(fig).split('series 1: long (line, #0077bb)\nx\ty\n', 1)[1].splitlines()
    assert len(rows) == n and rows[1] == '1\t0.5' and rows[-1] == f'{n - 1}\t{(n - 1) / 2:g}'


def test_a_companion_without_the_digest_keeps_its_source_and_files():
    text = digest.companion('fig', 'make.py:3', [('fig.pdf', 5.9, 4.0)], None)
    assert text == ('figure: fig\nsource: make.py:3\nfile: fig.pdf, 5.9 x 4 in\n'
                    'digest: off, so no values are recorded\n')


def test_a_companion_differing_only_in_the_line_of_the_call_is_left_as_it_is(tmp_path):
    path = tmp_path / 'fig.digest.txt'
    fig, ax = plt.subplots()
    ax.plot([1, 2], [3, 4], label='s')
    text = digest.companion('fig', 'make.py:3', [('fig.pdf', 5.9, 4.0)], digest.describe(fig))
    assert digest.write_companion(path, text)
    before = path.stat().st_mtime_ns, path.read_bytes()
    assert not digest.write_companion(path, text)
    assert not digest.write_companion(path, text.replace('make.py:3', 'make.py:30'))
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before
    assert digest.write_companion(path, text.replace('make.py:3', 'draw.py:3'))
    assert digest.write_companion(path, text.replace('3\t4', '3\t5'))
    assert digest.write_companion(path, text.replace('source: make.py:3\n', ''))
    assert 'source:' not in path.read_text(encoding='utf-8')
    assert b'\r' not in path.read_bytes()
    # git on Windows may check the file out with CRLF line ends: the same text
    path.write_bytes(path.read_bytes().replace(b'\n', b'\r\n'))
    assert not digest.write_companion(path, text.replace('source: make.py:3\n', ''))
    assert [p.name for p in tmp_path.iterdir()] == ['fig.digest.txt']   # no temporary file left


def test_a_variant_finds_only_a_companion_that_lists_it(tmp_path):
    """`a_b_slides.pdf` belongs to `a_b`; `a.digest.txt`, for a figure saved
    as `a`, does not list it and is passed over."""
    for name in ('a', 'a_b'):
        (tmp_path / f'{name}{digest.COMPANION}').write_text(digest.companion(
            name, None, [(f'{name}.pdf', 5.9, 4), (f'{name}_slides.pdf', 4.1, 3)], None))
    assert digest.find_companion(tmp_path / 'a_b_slides.pdf') == tmp_path / 'a_b.digest.txt'
    assert digest.find_companion(tmp_path / 'a_slides.pdf') == tmp_path / 'a.digest.txt'
    assert digest.find_companion(tmp_path / 'a_poster.pdf') is None
    assert digest.find_companion(tmp_path / 'c.pdf') is None


def test_the_module_run_as_a_command_says_it_is_none():
    """A build step that ran it would otherwise pass while doing nothing."""
    run = subprocess.run([sys.executable, '-m', 'figtools.digest', 'post-render'],
                         capture_output=True, text=True, check=False)
    assert run.returncode == 1 and run.stderr.count('\n') == 1 and 'not a command' in run.stderr


def test_a_word_in_a_row_of_words_names_the_rule_it_stands_on():
    """'control', 'cutoff', 'treated' along a discontinuity: a note would not
    say which of them the rule is."""
    fig, ax = plt.subplots()
    ax.scatter([-1, 1], [0, 1])
    ax.axvline(0)
    ax.axvspan(.4, .6)
    for x, word in ((-.5, 'control'), (0, 'cutoff'), (.8, 'treated')):
        ax.text(x, 1.02, word, transform=ax.get_xaxis_transform())
    text = companion(fig)
    assert 'x = 0 "cutoff"' in text and 'note: cutoff' not in text
    assert 'note: control' in text and 'note: treated' in text
    plt.close(fig)


@pytest.mark.parametrize('row', [['***', '**', 'n.s.', '***', '***'], ['Jan', 'Mar', 'May', 'Jul', 'Sep'],
                                 ['**', 'n.s.', '*']], ids=['stars', 'months', 'three'])
def test_a_word_that_is_one_of_many_or_a_result_names_no_rule(row):
    fig, ax = plt.subplots()
    ax.plot([-2, 2], [0, 1])
    ax.axvline(0)
    for i, word in enumerate(row):
        ax.text(i - len(row) // 2, 1.02, word, transform=ax.get_xaxis_transform())
    assert panel(fig)['rules'] == [{'axis': 'x', 'value': 0}]
    assert len(panel(fig)['notes']) == len(row)
    plt.close(fig)
