"""Tests for the figtools package.

Every failure this guards against is silent. A label nudged apart from its
neighbours can be pushed off the figure and simply not appear; a label can
come to rest on top of a line, or on another label, and still render. Nothing
raises and the figure still looks finished, so only measuring it catches any
of this.

`ft.collisions` is the measurement, and it is used here both as the thing
under test and as the check on the placement: the two are tested against each
other, since a detector that never fires would pass a chart full of overlaps.
"""

import contextlib
import copy
import datetime as dt
import email.message
import functools
import importlib
import importlib.metadata
import inspect
import io
import linecache
import os
import pickle
import re
import runpy
import shutil
import subprocess
import sys
import textwrap
import types
import warnings
from itertools import combinations, pairwise
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import polars as pl
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.core.formatters import DisplayFormatter

import figtools as ft
from figtools import (
    _check,
    _engine,
    _fingerprint,
    _label_area,
    _label_inside,
    _label_lines,
    _measure,
    _rules,
    _save,
    _style,
    digest,
)

LO, HI = 0.02, 0.98


@pytest.fixture(autouse=True)
def _digest_on_again():
    """A test that turns the digest off turns it off for that test alone,
    since `setup()` in the next keeps it as it is."""
    yield
    ft.set_digest(True)


@pytest.mark.parametrize('ys', [
    [0.065, 0.078, 0.060, 0.063],   # four series finishing almost together
    [0.1, 0.4, 0.7],                # already far enough apart
    [0.5, 0.5, 0.5],                # exactly coincident
    [0.5] * 20,                     # more labels than can fit at full gap
    [0.98, 0.99, 0.97],             # pressed against the top
    [0.01, 0.0, 0.02],              # pressed against the bottom
    [0.5],                          # single series
])
def test_spread_keeps_labels_inside_the_panel(ys):
    out = _label_lines._spread(ys, 0.075, lo=LO, hi=HI)
    assert len(out) == len(ys)
    assert min(out) >= LO - 1e-9
    assert max(out) <= HI + 1e-9


@pytest.mark.parametrize('ys', [
    [0.065, 0.078, 0.060, 0.063],
    [0.1, 0.4, 0.7],
    [0.9, 0.1, 0.5, 0.3],
])
def test_spread_preserves_the_vertical_order_of_series(ys):
    """A label must never cross the series above or below it."""
    out = _label_lines._spread(ys, 0.075, lo=LO, hi=HI)
    assert (np.argsort(np.argsort(ys)) == np.argsort(np.argsort(out))).all()


@pytest.mark.parametrize('anchor, expected', [(0.99, 0.95), (0.0, 0.05), (0.6, 0.6)])
def test_spread_moves_a_single_label_only_as_far_as_the_panel_requires(anchor, expected):
    assert _label_lines._spread([anchor], 0.075, lo=0.05, hi=0.95) == [expected]


def test_spread_separates_coincident_labels():
    out = sorted(_label_lines._spread([0.5, 0.5, 0.5], 0.075, lo=LO, hi=HI))
    assert all(b - a >= 0.075 - 1e-9 for a, b in pairwise(out))


def test_spread_leaves_a_label_with_clear_space_on_its_anchor():
    """Spreading a crowded cluster must not drag distant labels along.
    Pushing collisions apart and re-centring the whole block would move
    labels whose own space is not contested: here the top label would leave
    its line because four other series end in a cluster far below it."""
    ys = [0.62, 0.47, 0.40, 0.32, 0.31, 0.30]
    out = _label_lines._spread(ys, 0.052, lo=LO, hi=HI)
    assert out[0] == pytest.approx(0.62)   # isolated at the top: untouched
    assert out[1] == pytest.approx(0.47)   # clear of the cluster: untouched
    assert all(b - a >= 0.052 - 1e-9 for a, b in pairwise(sorted(out)))


@pytest.mark.parametrize('ys, hi, expected', [
    ([0.5, 0.52, 0.9], 1, [0.46, 0.56, 0.9]),       # only the crowded pair moves, by its own gap
    ([0.5, 0.52, 0.53], 1, [0.35, 0.45, 0.75]),     # and the third by the next
    ([0.9, 0.95, 0.99], 1, [0.6, 0.7, 1]),          # pressed against the top
    ([0.09, 0.1, 0.11], 0.2, [0, 0.05, 0.2])])      # no room: both gaps shrink alike
def test_spread_takes_a_gap_for_each_two_neighbours(ys, hi, expected):
    assert _label_lines._spread(ys, [0.1, 0.3], lo=0, hi=hi) == pytest.approx(expected)
    turned = _label_lines._spread(ys[::-1], [0.1, 0.3], lo=0, hi=hi)
    assert turned[::-1] == pytest.approx(expected)


@pytest.mark.parametrize('size', [(5.9, 3.6), (4.1, 2.5)])
@pytest.mark.parametrize('invert', [False, True])
def test_a_name_on_three_lines_sets_no_others_apart(size, invert):
    """Labels keep apart by their own heights, two by two: by the tallest of
    all, one long name far below sent four short ones off their lines."""
    ft.setup()
    fig, ax = plt.subplots(figsize=size)
    ends = {'North': 1.0, 'South': 0.93, 'East': 0.86, 'West': 0.79, 'Labour productivity per hour worked': 0.1}
    for name, end in ends.items():
        ax.plot([2000, 2020], [0.5, end], label=name)
    if invert:
        ax.invert_yaxis()
    *short, long = ft.label_lines(ax)
    assert ft.collisions(fig) == []
    assert long.get_text().count('\n') == 2
    for name in short:
        (_, label), (_, line) = _measure._to_axes(ax, [name.get_position(), name.xy])
        assert abs(label - line) < 0.02 and not name.arrow_patch.get_visible()
    plt.close(fig)


def _labels(ax):
    return {t.get_text() for t in ax.texts}


def test_label_lines_labels_every_series():
    """Four series over seventy years, ending within a hair of one another,
    each get their label."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(1954, 2024)
    for name, level in [('sum of inputs', 0.744), ('equal', 0.757),
                        ('gdp', 0.739), ('pop', 0.742)]:
        ax.plot(x, np.linspace(1.5, level, len(x)), label=name)
    ax.set_xlim(1954, 2024)
    ft.label_lines(ax)
    assert _labels(ax) == {'sum of inputs', 'equal', 'gdp', 'pop'}
    plt.close(fig)


def test_label_lines_puts_an_early_ending_series_at_its_own_end():
    """A series stopping mid-panel is labelled there, not in the margin."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(1985, 2025)
    ax.plot(x, np.full(x.shape, 5.0), label='full span')
    early = np.arange(1985, 1996)
    ax.plot(early, np.full(early.shape, 3.9), label='ends early')
    ax.set_xlim(1985, 2025)
    ft.label_lines(ax)
    pos = {t.get_text(): t.get_position()[0] for t in ax.texts}
    assert pos['ends early'] < 1996 + 2
    assert pos['full span'] > 2020
    plt.close(fig)


def test_label_lines_ends_the_panel_at_the_data_and_hangs_labels_beyond_it():
    """The panel ends a hair past the last point, so the gridlines stop with
    the data; the labels sit in the figure margin, and the layout engine
    keeps them inside the figure. Stretching the axis to hold the labels
    would run every gridline on under them."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    x = np.arange(1954, 2024)
    ax.plot(x, np.linspace(0, 1, len(x)), label='a long label at the end')
    ax.plot(x, np.linspace(0, 0.5, len(x)), label='b')
    ft.label_lines(ax)
    assert 2023 < ax.get_xlim()[1] < 2023 + 0.02 * 69
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    panel_right = ax.get_window_extent(r).x1
    for t in ax.texts:
        # The text alone: an annotation's own extent unions in its leader.
        box = matplotlib.text.Text.get_window_extent(t, r)
        assert box.x0 >= panel_right
        assert box.x1 <= fig.get_figwidth() * fig.dpi
    grid_right = max(tk.gridline.get_window_extent(r).x1
                     for tk in ax.yaxis.get_major_ticks())
    assert grid_right <= panel_right + 1
    plt.close(fig)


def test_label_lines_keeps_margin_labels_in_the_order_of_the_line_ends():
    """The ladder is the pairing: the label whose line ends higher must sit
    higher, or the reader pairs every label with the wrong line. Four panels
    of country series on a log scale, ending in tight clusters, in small
    type, with one shared x-axis: a label brushing the tail of a
    neighbouring line goes into the dodge search, which must not settle on
    the far side of a neighbour."""
    ft.setup(base=9)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    x = np.arange(1995, 2022)
    t = (x - x[0]) / (x[-1] - x[0])
    panels = [
        {'FI': 131, 'SE': 90, 'DK': 194, 'DE': 86, 'FR': 111, 'PT': 88},
        {'FI': 372, 'SE': 286, 'DK': 500, 'DE': 207, 'FR': 189, 'PT': 86},
        {'FI': 110, 'SE': 214, 'DK': 154, 'DE': 153, 'FR': 120, 'PT': 80},
        {'FI': 183, 'DK': 181, 'DE': 220, 'FR': 189, 'PT': 114},
    ]
    for ax, ends in zip(axes.flat, panels):
        for name, e in ends.items():
            ax.plot(x, 100 * (e / 100) ** t, label=name)
        ax.set_yscale('log')
        ax.set_ylim(40, 520)
        ft.refline(ax, 100, axis='y', ls='-', lw=0.8)
        ft.label_lines(ax)
    fig.canvas.draw()
    for ax, ends in zip(axes.flat, panels):
        anns = [a for a in ax.texts if a.get_text() in ends]
        by_label = [a.get_text() for a in
                    sorted(anns, key=lambda a: -a.get_position()[1])]
        by_end = sorted(ends, key=lambda n: -ends[n])
        assert by_label == by_end
    plt.close(fig)
    ft.setup()


def test_label_lines_puts_a_clear_label_on_its_line_with_no_leader():
    """A series with empty space around its end gets its label right at the
    line, leaderless, even when other series in the panel end in a cluster
    that has to be spread apart."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(2000, 2021)
    t = (x - x[0]) / (x[-1] - x[0])
    for name, e in [('top', 0.90), ('a', 0.50), ('b', 0.48), ('c', 0.46)]:
        ax.plot(x, 0.5 + (e - 0.5) * t, label=name)
    ax.set_xlim(2000, 2020)
    ax.set_ylim(0, 1)
    ft.label_lines(ax)
    fig.canvas.draw()
    top = next(t for t in ax.texts if t.get_text() == 'top')
    assert top.get_position()[1] == pytest.approx(0.90, abs=1e-6)
    assert not top.arrow_patch.get_visible()
    plt.close(fig)


def test_leaders_appear_only_when_a_label_is_clearly_off_its_line():
    """A stub leader on a label still level with its line end is noise (the
    word's colour and the ladder's order carry the pairing); a label pushed
    well off, like the outer labels of a fan over coincident ends, earns
    one. A threshold under a label height would sprout stubs all over a
    spread cluster."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(2000, 2021)
    t = (x - x[0]) / (x[-1] - x[0])
    # A tight cluster: the spread displaces each label by less than its own
    # height, so none of the three needs a leader.
    for name, e in [('a', 0.604), ('b', 0.592), ('c', 0.587)]:
        ax.plot(x, 0.5 + (e - 0.5) * t, label=name)
    # Five series ending together: the outer labels of the fan land well
    # over 1.5 label heights from the shared end and get leaders. Dashed,
    # so the eighth series, back at the first colour, differs from 'a'.
    for name in ['v', 'w', 'x', 'y', 'z']:
        ax.plot(x, np.full(x.shape, 0.15), ls='--', label=name)
    ax.set_xlim(2000, 2020)
    ax.set_ylim(0, 1)
    ft.label_lines(ax)
    fig.canvas.draw()
    vis = {t.get_text(): t.arrow_patch.get_visible() for t in ax.texts}
    assert not any(vis[k] for k in 'abc')
    assert vis['v'] and vis['z']         # the fan's outer labels
    assert not any(vis[k] for k in 'wxy')
    plt.close(fig)


@pytest.mark.parametrize('first', [0, 1])
def test_label_lines_ends_shared_panels_at_the_latest_line_end(first):
    """Two sharex panels whose series stop in different years, labelled in
    either order: neither call may clip the other panel's lines, so both end
    at the later year, and the shorter series is labelled where it stops."""
    ft.setup()
    fig, axes = plt.subplots(1, 2, sharex=True)
    long, short = np.arange(2000, 2021), np.arange(2000, 2016)
    axes[0].plot(long, np.linspace(1, 2, len(long)), label='a')
    axes[1].plot(short, np.linspace(1, 2, len(short)), label='b')
    for ax in (axes[first], axes[1 - first]):
        ft.label_lines(ax)
    for ax in axes:
        assert 2020 < ax.get_xlim()[1] < 2020 + 0.02 * 20
    pos = {t.get_text(): t.get_position()[0] for t in axes[1].texts}
    assert 2015 < pos['b'] < 2016
    plt.close(fig)


def test_label_lines_rejects_a_series_whose_end_the_limits_clip():
    """A clipped line cannot be labelled at its end: the anchor is off the
    panel, and the figure's limits are what need fixing."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(2000, 2021)
    ax.plot(x, np.linspace(100, 600, len(x)), label='runs off the top')
    ax.plot(x, np.linspace(100, 200, len(x)), label='stays inside')
    ax.set_ylim(40, 520)
    with pytest.raises(ValueError, match='outside the axes limits'):
        ft.label_lines(ax)
    plt.close(fig)


def test_label_lines_keeps_a_limit_set_by_hand():
    """A right limit the figure set itself is its own decision (a horizon
    drawn past the data): it stays, and the label sits at the line end."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(2000, 2021)
    ax.plot(x, np.linspace(1, 2, len(x)), label='a')
    ax.set_xlim(2000, 2030)
    ft.label_lines(ax)
    assert ax.get_xlim() == (2000, 2030)
    assert 2020 < ax.texts[0].get_position()[0] < 2021
    plt.close(fig)


def test_label_lines_wraps_a_wide_label_per_output_size():
    """A label wider than a fifth of the figure is cut at spaces into the
    fewest balanced lines that fit, and the decision is re-made at every
    draw: a size that has room keeps on one line what a smaller one wraps."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(2023, 2051)
    ax.plot(x, np.linspace(0, 1, len(x)), label='Potencial a longo prazo')
    ax.plot(x, np.linspace(0, 0.5, len(x)), label='Défice')
    ft.label_lines(ax)
    fig.canvas.draw()
    shown = {t._figtools_text: t.get_text() for t in ax.texts}
    assert shown['Potencial a longo prazo'] == 'Potencial a longo prazo'
    fig.set_size_inches(4.5, 2.4)
    fig.canvas.draw()
    shown = {t._figtools_text: t.get_text() for t in ax.texts}
    assert shown['Potencial a longo prazo'] == 'Potencial a\nlongo prazo'
    assert shown['Défice'] == 'Défice'
    assert ft.collisions(fig) == []
    fig.set_size_inches(10, 4)
    fig.canvas.draw()
    assert {t.get_text() for t in ax.texts} == {'Potencial a longo prazo',
                                                'Défice'}
    plt.close(fig)


def test_label_lines_leaves_a_label_broken_by_hand_alone():
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.4))
    x = np.arange(2023, 2051)
    ax.plot(x, np.linspace(0, 1, len(x)), label='per worker, excluding\nGermany')
    ft.label_lines(ax)
    fig.canvas.draw()
    assert ax.texts[0].get_text() == 'per worker, excluding\nGermany'
    plt.close(fig)


def test_label_lines_wrap_none_keeps_a_wide_label_on_one_line():
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.4))
    x = np.arange(2023, 2051)
    ax.plot(x, np.linspace(0, 1, len(x)), label='current-PPP expenditure')
    ft.label_lines(ax, wrap=None)
    fig.canvas.draw()
    assert ax.texts[0].get_text() == 'current-PPP expenditure'
    plt.close(fig)


def test_label_lines_lets_a_shared_y_range_grow_for_a_later_panel():
    """Two sharey panels labelled inside the loop that draws them, the
    second reaching higher than the first. Freezing the y-range at the
    first call would make the second an error; placement re-solves from
    the data anchors at every draw, so the range can stay free."""
    ft.setup()
    fig, axes = plt.subplots(1, 2, sharey=True)
    x = np.arange(2000, 2021)
    for ax, top in zip(axes, [2.0, 3.0]):
        ax.plot(x, np.linspace(1, top, len(x)), label=f'to {top}')
        ft.label_lines(ax)
    fig.canvas.draw()
    assert axes[1].get_ylim()[1] > 3.0
    for ax, top in zip(axes, [2.0, 3.0]):
        assert ax.texts[0].get_position()[1] == pytest.approx(top)
    plt.close(fig)


def test_label_lines_rejects_an_axes_with_nothing_labelled():
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2])          # no label: not a data series
    with pytest.raises(ValueError):
        ft.label_lines(ax)
    plt.close(fig)


def test_label_lines_refuses_a_second_call_on_one_axes():
    """Called again, it would name every line a second time, the new labels
    dodging the old, and `collisions` would pass the figure."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    first = ft.label_lines(ax)
    ax.plot([0, 1], [1, 0], label='b')
    with pytest.raises(ValueError, match='already labelled on the right; call '
                                         'label_lines once per side'):
        ft.label_lines(ax)
    assert ax.texts[:] == first
    plt.close(fig)


# --- labels at the lines' starts ----------------------------------------------------

def _firsts_and_lasts(ax):
    values = [ln.get_ydata() for ln in ax.lines]
    return [f'{v[0]:.0f}' for v in values], [f'{v[-1]:.0f}' for v in values]


def test_labels_at_the_starts_mirror_those_at_the_ends():
    """The same series drawn backwards and labelled on the right give the
    same ladder, distances and leaders, seen in a mirror."""
    ft.setup()
    rng = np.random.default_rng(5)
    x = np.arange(35)
    series = [100 + np.cumsum(rng.normal(0.25 * (i - 3), 1.6, 35)) for i in range(7)]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True, layout='none')
    fig.subplots_adjust(left=0.1, right=0.9, wspace=0.5)
    labels = {}
    for ax, side in zip(axes, ('left', 'right')):
        for i, y in enumerate(series):
            ax.plot(x, y if side == 'left' else y[::-1], label=str(i))
        ax.tick_params(labelleft=False)
        labels[side] = ft.label_lines(ax, texts=[f'{y[0]:.0f}' for y in series], side=side)
    assert ft.collisions(fig) == []
    r = fig.canvas.get_renderer()
    for a, b in zip(labels['left'], labels['right']):
        left, right = (_measure._box(t, r, t.axes.transAxes.inverted()) for t in (a, b))
        np.testing.assert_allclose([left.x1, left.y0, left.y1], [1 - right.x0, right.y0, right.y1], atol=2e-3)
        assert a.arrow_patch.get_visible() == b.arrow_patch.get_visible()
        assert a.get_color() == b.get_color()
        assert a.get_fontsize() == b.get_fontsize() == _style._text_size()
    assert any(a.arrow_patch.get_visible() for a in labels['left'])   # the starts crowd
    plt.close(fig)


@pytest.mark.parametrize('order', [('left', 'right'), ('right', 'left')])
def test_values_at_both_ends_with_the_names_inside(tmp_path, order):
    """The case the argument is for: no y-axis, first values on the left, last
    ones on the right, the names in the plot, at each size `save` writes."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 2.7))
    x = np.arange(1996, 2024)
    for name, start, end in (('East', 69, -3), ('North', -38, -38), ('South', -30, -22), ('Union', -23, -27)):
        ax.plot(x, np.linspace(start, end, len(x)), label=name)
    ax.set_yticks([])
    texts = dict(zip(('left', 'right'), _firsts_and_lasts(ax)))
    ft.label_lines_inside(ax)
    drawn = {side: ft.label_lines(ax, texts=texts[side], side=side) for side in order}
    ft.save(fig, tmp_path / 'gaps')
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 2.7 / 5.9)
        assert ft.collisions(fig) == []
        r = fig.canvas.get_renderer()
        panel = ax.get_window_extent(r)
        starts, ends = (ax.transData.transform([(year, 0)])[0, 0] for year in (1996, 2023))
        # The panel is the data's, and the labels hang beyond it in the figure.
        assert 0 < starts - panel.x0 < 0.03 * panel.width and 0 < panel.x1 - ends < 0.03 * panel.width
        for t in drawn['left']:
            box = _text_box(t, fig)
            assert 0 <= box.x0 and box.x1 < panel.x0
        for t in drawn['right']:
            box = _text_box(t, fig)
            assert panel.x1 < box.x0 and box.x1 <= fig.bbox.width
    panel = digest.describe(fig)['panels'][0]
    assert 'points' not in panel and 'notes' not in panel   # the values are the series' own
    plt.close(fig)


def test_labels_at_the_starts_alone_leave_the_right_as_it_was():
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 10], [1, 2], label='a')
    ax.plot([4, 10], [2, 1], label='begins later')
    ax.set_yticks([])
    right = ax.get_xlim()[1]
    a, late = ft.label_lines(ax, side='left')   # names, as on the right
    assert ft.collisions(fig) == []
    assert ax.get_xlim()[1] == right
    assert (a.get_text(), late.get_text()) == ('a', 'begins later')
    # A series that begins inside the panel is labelled where it begins.
    x = ax.transData.inverted().transform(_text_box(late, fig).get_points())[:, 0]
    assert 0 < x[0] < x[1] < 4
    plt.close(fig)


def test_the_left_is_the_left_as_drawn_on_an_inverted_axis():
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 10], [1, 2], label='a')
    ax.invert_xaxis()
    ax.set_yticks([])
    (label,) = ft.label_lines(ax, texts=['two'], side='left')
    assert ft.collisions(fig) == []
    assert label.xy == (10, 2)
    assert _text_box(label, fig).x1 < ax.get_window_extent().x0
    plt.close(fig)


@pytest.mark.parametrize('occupy, says', [
    (lambda ax: None, r"writes in the left margin \('0', '1'\), .*labelleft=False"),
    (lambda ax: (ax.tick_params(labelleft=False), ax.set_ylabel('Share')), r"\('Share'\)"),
])
def test_the_starts_are_refused_where_the_y_axis_writes(occupy, says):
    """Said when it is asked for, before anything is drawn."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    occupy(ax)
    limits = ax.get_xlim()
    with pytest.raises(ValueError, match=says):
        ft.label_lines(ax, texts=['0'], side='left')
    assert not ax.texts and ax.get_xlim() == limits
    ft.label_lines(ax, texts=['1'])   # the right is another margin
    plt.close(fig)


@pytest.mark.parametrize('clear', [
    lambda ax: ax.tick_params(labelleft=False), lambda ax: ax.set_yticks([]),
    lambda ax: ax.axis('off'), lambda ax: ax.yaxis.tick_right(),
])
def test_the_starts_are_taken_where_the_y_axis_writes_nothing(clear):
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    clear(ax)
    ft.label_lines(ax, texts=['0'], side='left')
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_with_the_axis_kept_the_check_sees_labels_that_meet_it():
    """A limit set by hand can leave the labels room between the axis and
    the lines; where it does not, and where tick labels come back after the
    call, the figure is refused like any other overlap."""
    def draw(left, hide=False):
        ft.setup()
        fig, ax = plt.subplots()
        ax.plot([0, 10], [20, 30], label='a')
        ax.set_ylim(15, 35)
        ax.set_yticks([20, 30])
        if left is not None:
            ax.set_xlim(left, 10)
        if hide:
            ax.tick_params(labelleft=False)
        ft.label_lines(ax, texts=['20'], side='left')
        if hide:
            ax.tick_params(labelleft=True)
        found = ft.collisions(fig)
        plt.close(fig)
        return found

    assert draw(-1.5) == []
    assert draw(0) == [(0, 'label/label', "'20' over the y-axis's '20'")]
    assert draw(None, hide=True) == [(0, 'label/label', "'20' over the y-axis's '20'")]


def test_each_side_is_labelled_once_and_each_line_named_once():
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    ax.set_yticks([])
    with pytest.raises(ValueError, match="side must be 'left' or 'right', not 'both'"):
        ft.label_lines(ax, side='both')
    ft.label_lines(ax)
    with pytest.raises(ValueError, match='already named, .*named twice; pass texts='):
        ft.label_lines(ax, side='left')
    ft.label_lines(ax, texts=['0'], side='left')
    with pytest.raises(ValueError, match='already labelled on the left'):
        ft.label_lines(ax, texts=['0'], side='left')
    assert len(ax.texts) == 2
    plt.close(fig)


def _panel_right_and_label_lefts(fig, ax, anns):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    return (ax.get_window_extent(r).x1,
            [matplotlib.text.Text.get_window_extent(a, r).x0 for a in anns])


@pytest.mark.parametrize('limits', ['autoscaled', 'by hand'])
def test_label_lines_on_an_inverted_axis_labels_the_end_drawn_rightmost(limits):
    """On an axis running right to left (years before present, ages counted
    down) the end of each series on the right of the panel is its first
    point: the labels hang there, in the margin, and while the axis
    autoscales the right-hand limit as drawn ends a hair past it."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    x = np.arange(2000, 2021)
    ax.plot(x, np.linspace(1.0, 2.0, 21), label='rises')
    ax.plot(x, np.linspace(1.5, 0.5, 21), label='falls')
    if limits == 'autoscaled':
        ax.invert_xaxis()
    else:
        ax.set_xlim(2020, 2000)
    anns = ft.label_lines(ax)
    assert [a.xy for a in anns] == [(2000, 1.0), (2000, 1.5)]
    left, right = ax.get_xlim()
    if limits == 'autoscaled':
        assert left > 2020 and 2000 - 0.02 * 20 < right < 2000
    else:
        assert (left, right) == (2020, 2000)
    panel_right, lefts = _panel_right_and_label_lefts(fig, ax, anns)
    assert all(x0 >= panel_right for x0 in lefts)
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_label_lines_labels_a_series_stored_right_to_left_at_its_right_end():
    """Rows sorted newest first put the last point on the left of the
    panel; the label still goes to the right-hand end, and the panel still
    holds the whole line."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    ax.plot(np.arange(2020, 1999, -1), np.linspace(2.0, 1.0, 21),
            label='newest first')
    ax.plot(np.arange(2000, 2021), np.linspace(0.0, 1.0, 21),
            label='oldest first')
    anns = ft.label_lines(ax)
    assert [a.xy for a in anns] == [(2020, 2.0), (2020, 1.0)]
    assert 2020 < ax.get_xlim()[1] < 2020 + 0.02 * 20
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_label_lines_keeps_its_gap_and_end_pad_on_a_log_axis():
    """The gap before a label and the pad past the last point are shares of
    the panel on screen. Worked out in data units, they shrink on a log
    axis to a sliver at its upper end and the label touches its line. Data
    spread evenly in logs on a log axis, and their logs on a linear one,
    come out with one gap and one pad, measured in pixels."""
    ft.setup()
    measured = {}
    for scale in ('linear', 'log'):
        fig, ax = plt.subplots(figsize=(5.9, 3.4))
        t = np.linspace(0, 2, 30)
        x = t if scale == 'linear' else 10 ** t
        ax.plot(x, np.linspace(0, 1, 30), label='a')
        ax.plot(x, np.linspace(1, 0, 30), label='b')
        ax.set_xscale(scale)
        anns = ft.label_lines(ax)
        panel_right, (label_left, _) = _panel_right_and_label_lefts(fig, ax, anns)
        width = ax.get_window_extent().width
        end = ax.transData.transform(anns[0].xy)[0]
        measured[scale] = ((label_left - end) / width,
                           (panel_right - end) / width)
        assert ft.collisions(fig) == []
        plt.close(fig)
    assert measured['linear'][0] == pytest.approx(_label_lines._LABEL_GAP, abs=1e-4)
    assert measured['log'] == pytest.approx(measured['linear'], abs=1e-4)


def _short_and_long(ax):
    """A long series plus one stopping early, whose ends sit close together.

    The short series' label is placed mid-panel, where the long series'
    path runs straight through it.
    """
    yr = np.arange(1985, 2024)
    ax.plot(yr, 1.0 + 0.010 * (yr - 1985), label='Portugal')
    early = np.arange(1985, 1996)
    ax.plot(early, 1.0 + 0.011 * (early - 1985), label='North\nexcl. DE')
    ax.set_xlim(1985, 2023)


def test_collisions_catches_a_label_sitting_on_a_line():
    """The detector must fire, or every other check here passes vacuously."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    _short_and_long(ax)
    ax.annotate('North excl. DE', xy=(1996, 1.11), xycoords='data',
                fontsize=8.5, va='center')
    hits = ft.collisions(fig)
    assert any(kind == 'label/line' for _, kind, _ in hits)
    plt.close(fig)


def test_label_lines_moves_a_label_off_another_series_line():
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    _short_and_long(ax)
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_band_and_reference_labels_end_up_clear_of_the_data():
    """A band label has to clear a series that fills the band beneath it."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    yr = np.arange(1954, 2024)
    ax.plot(yr, 1.45 - 0.008 * (yr - 1954)
            + 0.20 * np.exp(-((yr - 1969) / 4.0) ** 2), label='Northwest')
    ax.set_xlim(1954, 2024)
    ft.refline(ax, 1, 'parity')
    ft.shade(ax, 1950, 1985, 'fragile data')
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_refline_label_at_the_top_of_the_data_takes_its_headroom():
    """A named rule above a deficit (parity at 1, data below) would leave its
    label hovering above the panel's edge, on nothing it names; the panel
    grows by the measured overshoot so the label sits inside it."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    x = np.arange(1995, 2024)
    ax.plot(x, np.linspace(0.62, 0.72, len(x)), label='Portugal')
    ft.refline(ax, 1, 'UE27')
    ft.label_lines(ax)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    lab = next(t for t in ax.texts if t.get_text() == 'UE27')
    box = matplotlib.text.Text.get_window_extent(lab, r)
    assert box.y1 <= ax.get_window_extent(r).y1 + 0.5
    assert ax.get_ylim()[1] > 1.0
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_refline_keeps_a_top_set_by_hand_and_names_the_rule_below_it():
    """A common scale across figures is a limit set by hand; raising it to
    fit a label would break it silently. The label goes below the rule
    instead."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    x = np.arange(1995, 2024)
    ax.plot(x, np.linspace(0.62, 0.72, len(x)), label='Portugal')
    ft.refline(ax, 1, 'UE27')
    ax.set_ylim(0.6, 1.01)
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    assert ax.get_ylim() == (0.6, 1.01)
    lab = next(t for t in ax.texts if t.get_text() == 'UE27')
    assert lab.get_va() == 'top'
    plt.close(fig)


def test_a_rule_label_with_room_on_neither_side_is_reported_not_made_room_for():
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    ax.plot([0, 1], [0.2, 0.4])
    ft.refline(ax, 2, 'target')
    ax.set_ylim(0, 1)   # cuts the named rule off
    assert 'label/outside' in {kind for _, kind, _ in ft.collisions(fig)}
    assert ax.get_ylim() == (0, 1)
    plt.close(fig)


def test_a_vertical_rule_label_at_the_right_edge_goes_left_of_its_rule():
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    ax.plot([2000, 2020], [0, 0.3])
    ax.set_xlim(2000, 2020)
    ax.set_ylim(0, 1)
    ft.refline(ax, 2019.5, 'the reform', axis='x')
    assert ft.collisions(fig) == []
    lab = next(t for t in ax.texts if t.get_text() == 'the reform')
    assert lab.get_ha() == 'right'
    assert ax.get_xlim() == (2000, 2020)
    plt.close(fig)


@pytest.mark.parametrize('by_hand', [False, True])
def test_headroom_grows_an_autoscaled_top_and_keeps_one_set_by_hand(by_hand):
    """Where the data fill the whole rule, the label needs room at the top:
    made while the axis autoscales; never over a limit set by hand, where
    the label stays on the data for the check to report."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    x = np.linspace(0, 10, 2000)
    ax.plot(x, np.sin(40 * x))
    if by_hand:
        ax.set_ylim(-1.1, 1.1)
    ft.refline(ax, 5, 'midpoint', axis='x')
    hits = ft.collisions(fig)
    if by_hand:
        assert ax.get_ylim() == (-1.1, 1.1)
        assert any(kind == 'label/line' for _, kind, _ in hits)
    else:
        assert ax.get_ylim()[1] > 1.2 and hits == []
    plt.close(fig)


def test_label_lines_keeps_a_shared_limit_set_by_hand_between_panels():
    """Panels sharing an x-axis end at the latest line end, unless the code
    set the limit by hand in between: then it stays."""
    ft.setup()
    fig, (a, b) = plt.subplots(1, 2, sharex=True, figsize=(5.9, 2.6))
    a.plot([2000, 2010], [0, 1], label='a')
    b.plot([2000, 2010], [1, 0], label='b')
    ft.label_lines(a)
    a.set_xlim(2000, 2020)   # a horizon drawn past the data
    ft.label_lines(b)
    fig.canvas.draw()
    assert a.get_xlim() == b.get_xlim() == (2000, 2020)
    plt.close(fig)


@pytest.mark.parametrize('build', ['subplots', 'add_axes'])
def test_save_keeps_an_axes_box_placed_by_hand(tmp_path, build):
    """Saving switches the layout engine off and restores it. Matplotlib
    restores "none" as the default `setup()` sets, constrained layout, which
    would re-lay out a box placed by hand before the slide variant is
    written."""
    ft.setup()
    if build == 'subplots':
        fig, ax = plt.subplots(figsize=(5.9, 2.2), layout='none')
        fig.subplots_adjust(left=0.1, right=0.85, bottom=0.2, top=0.95)
    else:
        fig = plt.figure(figsize=(5.9, 2.2), layout='none')
        ax = fig.add_axes([0.1, 0.2, 0.75, 0.75])
    ax.plot([0, 1], [0, 1])
    box = ax.get_position().bounds
    ft.save(fig, tmp_path / 'f')
    fig.canvas.draw()
    assert ax.get_position().bounds == box
    assert not isinstance(fig.get_layout_engine(),
                          matplotlib.layout_engine.ConstrainedLayoutEngine)
    plt.close(fig)


@pytest.mark.parametrize('closed', [False, True])
def test_displaying_a_figure_keeps_an_axes_box_placed_by_hand(tmp_path, closed):
    """A notebook displays a figure by writing an image of it, as `savefig`
    does, which switches the layout engine off and back on as `save` does,
    then closes it, and may display it again. The box must still be the one
    placed when `save` is called after it."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 2.2), layout='none')
    fig.subplots_adjust(left=0.1, right=0.85, bottom=0.2, top=0.95)
    ax.plot([0, 1], [0, 1])
    box = ax.get_position().bounds
    fig.canvas.print_figure(io.BytesIO(), format='png', bbox_inches='tight')
    if closed:
        plt.close(fig)
        fig.canvas.print_figure(io.BytesIO(), format='png', bbox_inches='tight')
    fig.savefig(tmp_path / 'plain.png')
    ft.save(fig, tmp_path / 'f')
    fig.canvas.draw()
    assert ax.get_position().bounds == box
    plt.close(fig)


def _crowded_figure():
    fig, ax = plt.subplots(figsize=(5.9, 3.0))
    for y in (0.50, 0.51, 0.90):
        ax.plot([2000, 2010], [0.2, y], label=f'series {y:.2f}')
    ft.label_lines(ax)
    return fig


def test_a_closed_figure_is_checked_and_saved_as_an_open_one(tmp_path):
    """From matplotlib 3.11 closing a figure takes away the canvas that
    draws it, and a notebook closes each figure once it has shown it. Its
    labels are still placed, measured and refused as an open figure's."""
    ft.setup()
    opened, closed = _crowded_figure(), _crowded_figure()
    plt.close(closed)
    assert ft.collisions(opened) == ft.collisions(closed) == []
    ft.save(opened, tmp_path / 'opened')
    ft.save(closed, tmp_path / 'closed')
    for name in ('', '_slides'):
        a, b = ((tmp_path / f'{stem}{name}.pdf').stat().st_size for stem in ('opened', 'closed'))
        assert abs(a - b) < 200   # the same drawing, but for the file's own entries
    closed.text(1.2, 0.5, 'off the edge')
    with pytest.raises(RuntimeError, match='runs off'):
        ft.save(closed, tmp_path / 'bad')
    plt.close(opened)


def test_a_figure_made_without_pyplot_is_checked_and_saved(tmp_path):
    ft.setup()
    fig = matplotlib.figure.Figure(figsize=(5.9, 3.0))
    ax = fig.subplots()
    ax.plot([2000, 2010], [0, 1], label='a')
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    ft.save(fig, tmp_path / 'f')
    assert (tmp_path / 'f.pdf').exists()


@pytest.mark.parametrize('backend', ['pdf', 'svg', 'ps'])
def test_a_figure_of_a_backend_for_files_is_checked_and_saved(backend, tmp_path):
    """Their canvases have no renderer to measure text with. The figure keeps
    its own all the same, by which `savefig` knows what to write."""
    ft.setup()
    canvases = importlib.import_module(f'matplotlib.backends.backend_{backend}')
    plain = _crowded_figure()
    fig, ax = plt.subplots(figsize=(5.9, 3.0))
    canvas = canvases.FigureCanvas(fig)   # as under matplotlib.use(backend)
    for y in (0.50, 0.51, 0.90):
        ax.plot([2000, 2010], [0.2, y], label=f'series {y:.2f}')
    ft.label_lines(ax)
    assert ft.collisions(fig) == ft.collisions(plain) == []
    for other, here in zip(plain.axes[0].texts, ax.texts):
        assert here.get_position() == pytest.approx(other.get_position(), abs=1e-6)
    assert fig.canvas is canvas
    ft.save(fig, tmp_path / 'f')
    assert (tmp_path / 'f.pdf').is_file() and (tmp_path / 'f_slides.pdf').is_file()
    fig.text(1.2, 0.5, 'off the edge')
    with pytest.raises(RuntimeError, match='runs off'):
        ft.save(fig, tmp_path / 'bad')
    assert fig.canvas is canvas
    plt.close(fig)
    plt.close(plain)


def test_dotplot_keeps_a_limit_set_before_it():
    ft.setup()
    fig, ax = plt.subplots()
    ax.set_ylim(-2, 5)
    ft.dotplot(ax, ['a', 'b'], [0.2, 0.4])
    assert ax.get_ylim() == (-2, 5)
    plt.close(fig)


def test_collisions_reports_text_that_runs_off_the_figure():
    """A y-title taller than the figure is cut without a word: matplotlib's
    tight bounding box grows for most text but never for an axis title's
    height. Measured, it is a finding like any other."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 1.6))
    ax.plot([0, 1], [0, 1], label='a')
    ax.set_ylabel('a y-axis title far taller than this small panel')
    hits = ft.collisions(fig)
    assert any(kind == 'text/edge' for _, kind, _ in hits)
    ax.set_ylabel('')
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_save_refuses_text_that_runs_off_the_figure(tmp_path):
    ft.setup()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot([0, 1], [0, 1], label='a')
    ax.set_ylabel('a y-axis title far taller than the slide-sized panel')
    with pytest.raises(RuntimeError, match='off the figure'):
        ft.save(fig, tmp_path / 'tall')
    assert not (tmp_path / 'tall_slides.pdf').exists()
    plt.close(fig)


def test_a_label_that_cannot_move_is_rejected_rather_than_left_in_place():
    """Sliding a label moves its anchor, which only carries the text along
    when the text is positioned as an offset from it. Anchored any other
    way, the placement would quietly optimise a box that never moves."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    ann = ax.annotate('pinned', xy=(0.5, 0.9), xycoords='axes fraction')
    with pytest.raises(ValueError, match='offset'):
        _rules._slide(fig.canvas.get_renderer(), ax=ax, ann=ann, axis='x',
                  order=np.arange(0.9, 0.1, -0.1), fixed=[])
    plt.close(fig)


def test_label_points_separates_a_cluster():
    ft.setup()
    fig, ax = plt.subplots(figsize=(5, 4))
    x = [3.0, 3.4, 4.1, 2.8, 9.0, -12.0]
    y = [17.0, 17.6, 18.0, 13.5, 18.0, 0.5]
    names = ['Netherlands', 'United Kingdom', 'Finland', 'France',
             'Germany', 'Italy']
    ax.scatter(x, y, s=18)
    ft.label_points(ax, x, y, names)
    assert ft.collisions(fig) == []
    assert {t.get_text() for t in ax.texts} == set(names)
    plt.close(fig)


def test_a_marker_only_series_occupies_its_markers_not_the_gaps():
    """Joining up scattered markers would invent segments never drawn, and
    push labels out of space that is in fact empty."""
    ft.setup()
    fig, ax = plt.subplots()
    dots, = ax.plot([0, 10], [0, 10], lw=0, marker='o', label='dots')
    line, = ax.plot([0, 10], [0, 10], label='line')
    fig.canvas.draw()   # which sets the limits
    assert len(_measure._curve(ax, dots)) == 2
    assert len(_measure._curve(ax, line)) > 50
    plt.close(fig)


def test_data_lines_excludes_reference_rules_and_curves():
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='series')
    ax.axhline(0.5)
    ax.axvline(0.5)
    ft.refcurve(ax, [0, 1], [1, 0])
    assert [ln.get_label() for ln in _measure._data_lines(ax)] == ['series']
    plt.close(fig)


def test_key_moves_to_a_corner_the_data_leaves_free():
    ft.setup()
    fig, ax = plt.subplots(figsize=(5, 3))
    x = np.linspace(0, 1, 50)
    # Fills the lower left, leaving the upper left free.
    ax.plot(x, 1 - x, color=ft.PALETTE[0], label='a')
    ax.plot(x, 0.9 - x, color=ft.PALETTE[1], label='b')
    ft.key(ax, [('a', ft.PALETTE[0]), ('b', ft.PALETTE[1])])
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_key_avoids_strokes_drawn_as_collections():
    """Dumbbell connectors and dot-plot stems are LineCollections, outside
    `ax.lines`: a corner search blind to them would park a key on them."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # A data line through the upper left, dumbbell strokes filling the
    # upper right: the first genuinely free corner is the lower right.
    ax.plot([0.0, 0.3], [0.97, 0.85], color=ft.PALETTE[0], label='a')
    ax.hlines([0.85, 0.9, 0.95], 0.6, 1.0, color=ft.GREY['grid'])
    anns = ft.key(ax, [('Portugal', ft.PALETTE[0]),
                       ('North mean', ft.PALETTE[1])])
    fig.canvas.draw()
    assert (anns[0].get_ha(), anns[0].get_va()) == ('right', 'bottom')
    plt.close(fig)


def test_key_avoids_reference_rules():
    """A short direct label may sit across a reference rule; a key block
    parked across one reads as clutter, so the corner search treats rules
    as obstacles."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # Data through the upper left; a vertical rule near the right edge
    # crosses both right-hand corners: only the lower left is clear.
    ax.plot([0.0, 0.3], [0.95, 0.80], color=ft.PALETTE[0], label='a')
    ft.refline(ax, 0.85, axis='x')
    anns = ft.key(ax, [('own deflators', ft.PALETTE[0]),
                       ('harmonized', ft.PALETTE[1])])
    fig.canvas.draw()
    assert (anns[0].get_ha(), anns[0].get_va()) == ('left', 'bottom')
    plt.close(fig)


def test_collisions_sees_collection_strokes():
    """hlines/vlines strokes are data ink: a label sitting on one must be
    reported, or the save-time check waves through dumbbell overlaps."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.hlines([0.5], 0.0, 1.0)
    ax.annotate('on the stem', xy=(0.5, 0.5), xycoords='data',
                ha='center', va='center')
    hits = ft.collisions(fig)
    assert any(kind == 'label/line' for _, kind, _ in hits)
    plt.close(fig)


def _packed_key(ax, **kw):
    """A key read as a sentence with only some words coloured, which `key`
    cannot draw: pieces of text packed into rows and anchored on the axes."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker

    def row(parts):
        return HPacker(children=[TextArea(t, textprops={'color': c}) for t, c in parts],
                       pad=0, sep=0, align='baseline')
    rows = [row([('●  ', ft.PALETTE[0]), ('observed', ft.PALETTE[0])]),
            row([('without the ', ft.GREY['text']), ('workers', ft.PALETTE[1]),
                 (' term', ft.GREY['text'])])]
    box = AnchoredOffsetbox(child=VPacker(children=rows, align='left', pad=0, sep=4),
                            frameon=False, borderpad=0.2, **kw)
    ax.add_artist(box)
    return box


@pytest.mark.parametrize('case, found', [
    ('clear', set()),               # in a corner the data leaves free
    ('on text', {'label/label'}),
    ('on a line', {'label/line'}),
    ('past the edge', {'text/edge'}),
])
def test_collisions_measures_a_key_packed_from_offset_boxes(case, found):
    """A key built from offset boxes sits on the axes as one artist, outside
    `ax.texts`, so a check reading only `ax.texts` would pass it wherever
    it sat. It is one label: its
    pieces abut by construction, so they are not tested against each other,
    and the block they make is tested like any other label."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    ax.plot([0, 1], [0, 1], label='rise')
    if case == 'clear':
        _packed_key(ax, loc='lower right')
    elif case == 'on text':
        _packed_key(ax, loc='upper left')
        ax.text(0.03, 0.95, 'a note', transform=ax.transAxes, va='top')
    elif case == 'on a line':
        _packed_key(ax, loc='center')
    else:
        # hung past the panel's right edge and left out of the layout,
        # which would otherwise shrink the panel to make room for it
        _packed_key(ax, loc='upper left', bbox_to_anchor=(1, 1),
                    bbox_transform=ax.transAxes).set_in_layout(False)
    hits = ft.collisions(fig)
    assert {kind for _, kind, _ in hits} == found
    if case == 'on text':
        assert hits[0][2] == "'a note' over '● observed without the workers term'"
    plt.close(fig)


def test_lines_against_category_names_are_measured_where_they_are_plotted():
    """A line plotted against names sits at the names' positions on the
    axis; the check and the direct labels read those positions rather than
    trying to convert the names themselves to numbers."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    ax.plot([0.2, 0.5, 0.8], ['Portugal', 'Spain', 'Italy'])
    assert ft.collisions(fig) == []
    ax.text(0.5, 'Spain', 'across the line', ha='center', va='center')
    assert {kind for _, kind, _ in ft.collisions(fig)} == {'label/line'}
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    ax.plot(['1995', '2005', '2015'], [1, 2, 3], label='rise')
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    plt.close(fig)


def _unit_panel():
    """A panel whose data coordinates are its axes fractions."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig, ax


def _kinds(fig):
    return {kind for _, kind, _ in ft.collisions(fig)}


@pytest.mark.parametrize('where, found', [('upper left', set()),
                                          ('center', {'label/shape'})])
def test_collisions_measures_an_arrow_by_its_outline(where, found):
    """A key beside a diagonal arrow, which leaves most of its bounding box
    empty: a key there is clear, one across the shaft is not."""
    fig, ax = _unit_panel()
    ax.arrow(0.1, 0.1, 0.8, 0.8, width=0.03, length_includes_head=True,
             color=ft.PALETTE[1], lw=0)
    _packed_key(ax, loc=where)
    assert _kinds(fig) == found
    plt.close(fig)


@pytest.mark.parametrize('scale, form', [(1, '{:.1f}'), (100, '{:,.0f}')], ids=['decimals', 'thousands'])
@pytest.mark.parametrize('write', [
    lambda ax, i, y, text: ax.text(i, y, text, ha='center'),
    lambda ax, i, y, text: ax.annotate(text, (i, y), ha='center')], ids=['text', 'annotate'])
def test_a_value_written_clear_above_its_bar_passes(write, scale, form):
    """Its box keeps room for a comma's tail under the digits, which met the
    bar where the digits, or the comma itself, stood clear of it."""
    ft.setup()
    for width in (5.9, 4.1):
        for points, found in ((3.2, set()), (-1, {'label/shape'})):
            fig, ax = plt.subplots(figsize=(width, width * 0.75))
            heights = scale * np.array([12.34, 10.1, 18.4, 9.9, 11.0])
            ax.bar(list('abcde'), heights)
            fig.canvas.draw()
            unit = np.diff(ax.get_ylim())[0] / (ax.bbox.height / fig.dpi * 72)
            for i, y in enumerate(heights):
                note = write(ax, i, y + points * unit, form.format(y))
                if points < 0:   # a text pinned in a bar belongs to it, wherever it reaches
                    note.remove()
                    ax.annotate(form.format(y), (i, y + 9 * unit), (0, -10), textcoords='offset points', ha='center')
            assert _kinds(fig) == found
            plt.close(fig)


@pytest.mark.parametrize('x, y, text, kw, found', [
    (0.5, 0.72, 'North', {'va': 'baseline'}, set()),
    (0.5, 0.685, 'North', {'va': 'baseline'}, {'label/shape'}),
    (0.5, 0.715, 'going', {'va': 'baseline'}, {'label/shape'}),     # a tail reaches into the shape
    (0.7, 0.5, 'North South', {'va': 'center'}, {'label/shape'}),   # its edge passes between the words
    (0.7, 0.5, 'North South', {'va': 'center', 'rotation': 90}, {'label/shape'}),
    (0.66, 0.66, 'North', {'ha': 'left'}, {'label/shape'}),
    (0.5, 0.713, 'N = 234', {'va': 'baseline', 'bbox': {'fc': 'w', 'ec': 'k'}}, {'label/shape'}),
    (0.5, 0.5, 'O', {'va': 'center', 'fontsize': 150}, {'label/shape'})],
    ids=['above', 'across', 'its tail across', 'between words', 'turned', 'over a corner', 'in a frame', 'around it'])
def test_a_label_near_a_filled_shape_is_judged_by_its_letters(x, y, text, kw, found):
    """One whose letters are on both sides of the edge is reported, and one
    whose box alone meets it is not; a frame is as good as its box."""
    fig, ax = _unit_panel()
    half = 0.05 if text == 'O' else 0.2
    ax.add_patch(matplotlib.patches.Rectangle((0.5 - half, 0.5 - half), 2 * half, 2 * half, color='0.8'))
    ax.text(x, y, text, transform=ax.transAxes, **{'ha': 'center', **kw})
    assert _kinds(fig) - {'text/text'} == found
    plt.close(fig)


@pytest.mark.parametrize('sideways', [False, True])
def test_a_label_may_cross_a_recession_drawn_with_fill_between(sideways):
    """Told to measure its height by the panel, `fill_between` draws the
    shaded span `axvspan` does, and a label may cross either. An area of
    values is another matter."""
    fig, ax = _unit_panel()
    t = np.linspace(0, 1, 101)
    shaded = (abs(t - 0.3) < 0.06) | (abs(t - 0.6) < 0.06)
    fill, across = ((ax.fill_betweenx, ax.get_yaxis_transform()) if sideways
                    else (ax.fill_between, ax.get_xaxis_transform()))
    area = fill(t, 0, 1, where=shaded, transform=across, color='0.85', lw=0)
    for middle, level in ((0.3, 0.4), (0.6, 0.6)):
        ax.text(*((level, middle) if sideways else (middle, level)), 'across its edges', ha='center', va='center',
                rotation=90 * sideways, transform=ax.transAxes)
    assert ft.collisions(fig) == []
    area.remove()
    fill(t, 0, 1, where=shaded, color='0.85', lw=0)
    assert _kinds(fig) == {'label/shape'}
    plt.close(fig)


def test_the_name_of_a_period_drawn_with_fill_between_stays_inside_it():
    fig, ax = _unit_panel()
    area = ax.fill_between([0.3, 0.7], 0, 1, transform=ax.get_xaxis_transform(), color='0.85', lw=0)
    name, = ft.label_area(ax, area, 'a slump')
    assert ft.collisions(fig) == []
    fig._figtools_jobs.clear()
    name.set_position((0.7, 0.5))
    assert _kinds(fig) == {'label/shape'}
    plt.close(fig)


def test_names_inside_keep_off_a_recession_drawn_either_way():
    """A name stands on white where it can, and across no span's edge."""
    places = []
    for how in ('axvspan', 'fill_between'):
        ft.setup()
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        t = np.linspace(0, 1, 101)
        if how == 'axvspan':
            ax.axvspan(0.2, 0.4, color='0.85', lw=0)
        else:
            ax.fill_between([0.2, 0.4], 0, 1, transform=ax.get_xaxis_transform(), color='0.85', lw=0)
        for k, name in enumerate(('North', 'Centre', 'South')):
            ax.plot(t, k + 0.2 * np.sin(9 * t + k), label=name)
        ft.label_lines_inside(ax)
        assert ft.collisions(fig) == []
        places.append(_where(fig))
        plt.close(fig)
    np.testing.assert_allclose(*places, atol=0.5)


def test_a_label_over_a_minus_sign_is_reported():
    """A minus is a single pixel high, which passed for two texts touching."""
    fig, ax = _unit_panel()
    ax.set_ylim(-20, 20)
    ax.set_yticks([-10, 10])
    fig.canvas.draw()
    tick = ax.get_yticklabels()[0]
    box = _text_box(tick, fig)
    x, y = fig.transFigure.inverted().transform((box.x0 + 2, (box.y0 + box.y1) / 2))
    fig.text(x, y, 'employment', rotation=90, ha='center', va='center')
    assert (0, 'text/text', f"'employment' over {tick.get_text()!r}") in [(0, k, w) for _, k, w in ft.collisions(fig)]
    plt.close(fig)


def test_a_label_may_sit_on_its_own_bar_but_not_across_another():
    """Values written at their bars' ends (`bar_label`) and inside a bar are
    pinned to the bar they name, so they belong to it; a label placed
    between two bars, across both edges, belongs to neither."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    bars = ax.bar([0, 1, 2], [3, 5, 4], width=0.6)
    ax.set_ylim(0, 6)
    ax.bar_label(bars)
    ax.text(1, 2.5, 'inside', ha='center', va='center')
    assert ft.collisions(fig) == []
    ax.text(0.5, 2.0, 'between the two bars', ha='center', va='center')
    hits = ft.collisions(fig)
    assert {kind for _, kind, _ in hits} == {'label/shape'}
    assert all(msg.startswith("'between the two bars'") for _, _, msg in hits)
    plt.close(fig)


@pytest.mark.parametrize('shape, found', [('around the key', set()),
                                          ('under its edge', {'label/shape'})])
def test_a_key_may_sit_wholly_inside_a_shape_but_not_across_its_edge(shape, found):
    """A key has no anchor, so only its extent decides: inside a pale
    rectangle it is written on it, across a polygon's edge it is not."""
    fig, ax = _unit_panel()
    if shape == 'around the key':
        ax.add_patch(matplotlib.patches.Rectangle((0, 0.4), 0.9, 0.6,
                                                  color=ft.GREY['shade']))
    else:
        ax.fill([0.3, 0.6, 0.45], [0.2, 0.2, 0.95], color=ft.PALETTE[2])
    _packed_key(ax, loc='upper left')
    assert _kinds(fig) == found
    plt.close(fig)


@pytest.mark.parametrize('size, found', [(36, set()), (400, {'label/marker'})])
def test_collisions_measures_markers_at_their_drawn_size(size, found):
    """A note 8 points above a dot's centre clears a default-sized dot (3
    points across the radius) and not one of 400 square points (10)."""
    fig, ax = _unit_panel()
    ax.scatter([0.5], [0.5], s=size)
    ax.annotate('a note', xy=(0.5, 0.5), xycoords='axes fraction',
                xytext=(0, 8), textcoords='offset points',
                ha='center', va='bottom')
    assert _kinds(fig) == found
    plt.close(fig)


def test_point_labels_clear_large_markers_their_check_measures():
    """`label_points` dodges markers at their drawn size, so its labels pass
    the check that measures them so."""
    fig, ax = _unit_panel()
    ax.scatter([0.3, 0.36, 0.6], [0.5, 0.5, 0.5], s=400)
    ft.label_points(ax, [0.3, 0.6], [0.5, 0.5], ['left', 'right'],
                    avoid=[(0.36, 0.5)])
    assert ft.collisions(fig) == []
    plt.close(fig)


@pytest.mark.parametrize('draw', ['line', 'stroke'])
@pytest.mark.parametrize('x', [0.5, 0.97])
def test_point_labels_clear_the_lines_and_strokes_their_check_measures(draw, x):
    """`label_points` dodges plotted lines and stroke collections (dumbbell
    connectors, dot-plot stems), which `collisions` measures. A point on a
    line has the line on both sides; a point at the end of a stroke that
    reaches the panel's edge has no room on the open side, so the spot
    level with it on the other side lies on the stroke."""
    fig, ax = _unit_panel()
    if draw == 'line':
        ax.plot([0.2, 0.97], [0.5, 0.5], label='level')
    else:
        ax.hlines([0.5], 0.2, 0.97)
    ft.label_points(ax, [x], [0.5], ['a point'])
    assert ft.collisions(fig) == []
    plt.close(fig)


@pytest.mark.parametrize('y, found', [(0.9, set()),                # clear of it
                                      (0.47, set()),               # wholly inside
                                      (0.7, {'label/shape'})])     # across the top
def test_collisions_measures_a_band_by_its_edge(y, found):
    fig, ax = _unit_panel()
    ax.plot([0, 1], [0.55, 0.55], label='level')
    ft.band(ax, [0, 1], [0.4, 0.4], [0.7, 0.7])
    ax.text(0.3, y, 'a note', transform=ax.transAxes, va='center')
    # pinned inside the band, a label is the band's own and may cross its edge
    ax.annotate('its band', xy=(0.7, 0.68), xytext=(0, 0),
                textcoords='offset points', va='bottom')
    assert _kinds(fig) == found
    plt.close(fig)


def test_a_label_may_cross_a_shaded_span():
    """Spans are background furniture, like reference rules."""
    fig, ax = _unit_panel()
    ft.shade(ax, 0.2, 0.4)
    ax.text(0.4, 0.5, 'across the span', ha='center', va='center')
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_key_between_error_bars_takes_a_corner_that_passes():
    """No corner leaves it the distance it should keep from the caps. It went
    to the first, over the data, and the figure was refused, though in
    another corner it touched nothing."""
    ft.setup()
    fig, ax = plt.subplots()
    r = np.random.default_rng(4)
    for level in (5, 8):
        ax.errorbar(np.arange(11), level + np.cumsum(r.normal(0, 0.3, 11)), yerr=0.5, fmt='o-', capsize=2)
    ft.key(ax, [('Treated', ft.PALETTE[0]), ('Control', ft.PALETTE[1])])
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 0.75)
        assert ft.collisions(fig) == []
        before = _where(fig)
        fig.canvas.draw()
        np.testing.assert_allclose(_where(fig), before, atol=0.5)
    plt.close(fig)


def _extent_and_white(ax, labels):
    """Where a stack of labels begins and ends, in data units, and how far
    from it the middle of a small dot stands two points off it."""
    boxes = ax.transData.inverted().transform(np.vstack([_text_box(t, ax.figure).get_points() for t in labels]))
    return boxes.min(axis=0), boxes.max(axis=0), 2.5 / (ax.bbox.size / ax.figure.dpi * 72)


@pytest.mark.parametrize('ruled', [False, True])
def test_key_with_no_white_to_spare_keeps_off_dots_first_and_rules_next(ruled):
    fig, ax = _unit_panel()
    names = ft.key(ax, [('a', 'C0'), ('longer', 'C1')])
    fig.canvas.draw()
    (_, foot), (_, head), (_, white) = _extent_and_white(ax, names)
    x = np.linspace(0.01, 0.99, 30)
    for y in (foot - white, 0.05 + head - foot + white):   # below it in the upper corners, above it in the lower
        ax.plot(x, 0 * x + y, 'ko', ms=1, mew=0)
    ax.plot([0.05], [0.9], 'ko')   # and on it in the first
    if ruled:
        ax.axvline(0.9)
        ax.plot([0.95], [0.9], 'ko')
    fig.canvas.draw()
    assert ft.collisions(fig) == []
    corner = {False: ('right', 'top'), True: ('left', 'bottom')}[ruled]
    assert (names[0].get_ha(), names[0].get_va()) == corner
    plt.close(fig)


@pytest.mark.parametrize('axis', ['y', 'x'])
def test_a_rules_name_with_no_white_to_spare_takes_a_place_that_passes(axis):
    fig, ax = _unit_panel()   # its limits by hand, so that no room is made for the name
    _, name = ft.refline(ax, 0.5, 'the average', axis=axis)
    fig.canvas.draw()
    _, far, white = _extent_and_white(ax, [name])
    far = far + white
    along = np.linspace(0.01, 0.99, 60)
    if axis == 'y':   # dots two points above the name all along the rule, and one on it at the start
        ax.plot(along, 0 * along + far[1], 'ko', ms=1, mew=0)
        ax.plot([0.05], [(0.5 + far[1]) / 2], 'ko')
    else:
        ax.plot(0 * along + far[0], along, 'ko', ms=1, mew=0)
        ax.plot([(0.5 + far[0]) / 2], [0.95], 'ko')
    assert ft.collisions(fig) == []
    assert ax.axis() == (0, 1, 0, 1)
    plt.close(fig)


def test_key_moves_to_a_corner_the_bars_leave_free():
    """The corner search dodges filled shapes as the check measures them:
    the tall bar fills the upper left, so the key goes upper right."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    ax.bar([0, 1, 2, 3], [9, 2, 2, 2], color=[ft.PALETTE[0]] * 4)
    ax.set_ylim(0, 10)
    anns = ft.key(ax, [('observed', ft.PALETTE[0]), ('modelled', ft.PALETTE[1])])
    fig.canvas.draw()
    assert (anns[0].get_ha(), anns[0].get_va()) == ('right', 'top')
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_key_entries_clear_each_other_in_a_small_panel():
    """The grid-of-small-multiples case: the step must come from measured
    text, or big type in a little panel overprints the stack."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(2.0, 1.6))
    x = np.linspace(0, 1, 30)
    ax.plot(x, 0.05 + 0.02 * x, color=ft.PALETTE[0], label='a')
    ax.set_ylim(0, 1)   # keep the line at the bottom, corners free
    ft.key(ax, [('leaders', ft.PALETTE[0]), ('envelope', ft.PALETTE[2]),
                ('EU', ft.GREY['rule']), ('Portugal', ft.PALETTE[1])])
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_key_entries_clear_each_other_in_a_tall_panel():
    """The opposite case: in a tall panel the entries are small in axes
    fraction, and a step of 15% of their height leaves less than the
    collision pad between them."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 6.6))
    x = np.linspace(0, 1, 30)
    ax.plot(x, 0.05 + 0.02 * x, color=ft.PALETTE[0], label='a')
    ax.set_ylim(0, 1)
    ft.key(ax, [('Capital humano', ft.PALETTE[2]),
                ('Capital físico', ft.PALETTE[3]), ('PTF', ft.PALETTE[0])])
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_dotplot_sorts_values_and_carries_labels_and_colours_along():
    ft.setup()
    fig, ax = plt.subplots()
    ft.dotplot(ax, ['a', 'b', 'c'], [0.3, -0.1, 0.2],
               color=[ft.PALETTE[0], ft.PALETTE[1], ft.PALETTE[2]])
    assert [t.get_text() for t in ax.get_yticklabels()] == ['b', 'c', 'a']
    xs = ax.collections[0].get_offsets()[:, 0]
    assert list(xs) == sorted(xs)
    plt.close(fig)


def test_dotplot_rejects_a_mismatched_colour_list():
    ft.setup()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        ft.dotplot(ax, ['a', 'b'], [1.0, 2.0], color=[ft.PALETTE[0]])
    plt.close(fig)


def test_setup_derives_every_text_size_from_the_base():
    """One knob: annotations, key entries and ticks all move with `base`."""
    ft.setup(base=12.0)
    assert plt.rcParams['axes.labelsize'] == 12.0
    assert plt.rcParams['xtick.labelsize'] == 11.5
    assert plt.rcParams['legend.fontsize'] == 11.5
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color=ft.PALETTE[0], label='a')
    ft.key(ax, [('a', ft.PALETTE[0])])
    ft.refline(ax, 0.5, 'half')
    assert {t.get_fontsize() for t in ax.texts} == {11.5}
    whole = [fig.suptitle('t'), fig.supxlabel('x'), fig.supylabel('y'), ax.set_title('p')]
    assert {t.get_fontsize() for t in whole} == {12.0}
    plt.close(fig)
    ft.setup()   # restore the default for the tests that follow


def test_band_inherits_the_colour_of_the_series_it_wraps():
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(10.0)
    ax.plot(x, x, color=ft.PALETTE[1], label='s')
    poly, = ft.band(ax, x, x - 1, x + 1)
    got = matplotlib.colors.to_hex(poly.get_facecolor()[0])
    assert got == ft.PALETTE[1].lower()
    plt.close(fig)


def test_band_without_a_line_requires_an_explicit_colour():
    ft.setup()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='colour'):
        ft.band(ax, [0, 1], [0, 0], [1, 1])
    plt.close(fig)


def test_band_rejects_inverted_bounds():
    ft.setup()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='lower bound'):
        ft.band(ax, [0, 1], [1, 1], [0, 0])
    plt.close(fig)


def test_pointrange_is_labelled_like_any_series_and_checks_clean():
    """The event-study recipe: pointrange + zero line + treatment marker."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    t = np.arange(-4, 5)
    b = 0.05 * t
    ln, _ = ft.pointrange(ax, t, b, b - 0.1, b + 0.1, label='effect')
    ft.refline(ax, 0)
    ft.refline(ax, -0.5, axis='x')
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    assert ln in _measure._plotted_lines(ax)
    # The panel ends past the last estimate by enough that the panel edge
    # does not cut its marker in half.
    r = fig.canvas.get_renderer()
    centre = ax.transData.transform((t[-1], b[-1]))[0]
    radius = ln.get_markersize() / 2 * fig.dpi / 72
    assert centre + radius <= ax.get_window_extent(r).x1
    plt.close(fig)


def test_pointrange_rejects_inverted_bounds():
    ft.setup()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='lower bound'):
        ft.pointrange(ax, [0], [1.0], [2.0], [0.5])
    plt.close(fig)


def test_dotplot_with_intervals_reorders_them_with_the_values():
    ft.setup()
    fig, ax = plt.subplots()
    ft.dotplot(ax, ['a', 'b'], [2.0, 1.0], ci=([1.5, 0.4], [2.5, 1.6]))
    segs = ax.collections[0].get_segments()
    # Sorted ascending, so row 0 is 'b' and carries b's interval.
    assert segs[0][0][0] == pytest.approx(0.4)
    assert segs[1][0][0] == pytest.approx(1.5)
    plt.close(fig)


def test_label_scatter_marks_are_data_not_labels():
    """Coincident names are overlapping observations, not a placement bug."""
    ft.setup()
    fig, ax = plt.subplots()
    ft.label_scatter(ax, [1.0, 1.001, 3.0], [1.0, 1.001, 3.0],
                     ['a', 'b', 'c'], fit=True, note=True)
    assert ft.collisions(fig) == []
    assert ax.get_xlim()[1] >= 3.0   # text alone does not autoscale
    plt.close(fig)


def test_a_label_over_a_scatter_name_is_a_collision():
    """Names sit on lines and markers as dots would, and overprint one
    another as the observations they mark do; a note printed over a name
    hides an observation."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    ax.plot([0.5, 1.5], [1.0, 1.0], label='through two names')
    ax.scatter([1.0], [1.0])
    ft.label_scatter(ax, [1.0, 1.001, 2.0, 3.0], [1.0, 1.001, 2.0, 3.0],
                     ['a', 'b', 'c', 'd'])
    assert ft.collisions(fig) == []
    ax.annotate('a note', xy=(2.0, 2.0), ha='center', va='center')
    assert ft.collisions(fig) == [(0, 'label/label', "'c' over 'a note'")]
    plt.close(fig)


def test_binscatter_bins_and_recovers_the_slope():
    ft.setup()
    fig, ax = plt.subplots()
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = 2.0 * x + rng.normal(scale=0.1, size=400)
    xm, _, slope = ft.binscatter(ax, x, y, bins=20)
    assert len(xm) == 20
    assert slope == pytest.approx(2.0, abs=0.05)
    plt.close(fig)


def test_binscatter_controls_remove_a_confounder():
    ft.setup()
    fig, ax = plt.subplots()
    rng = np.random.default_rng(1)
    c = rng.normal(size=500)
    x = c + rng.normal(scale=0.5, size=500)
    y = 3.0 * c + rng.normal(scale=0.1, size=500)
    _, _, raw = ft.binscatter(ax, x, y, bins=10)
    _, _, partial = ft.binscatter(ax, x, y, controls=c, bins=10)
    assert abs(partial) < 0.1 < abs(raw)
    plt.close(fig)


def test_binscatter_refuses_missings():
    ft.setup()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='missings'):
        ft.binscatter(ax, [1.0, np.nan], [1.0, 2.0])
    plt.close(fig)


# Years of schooling: five support points, as a survey records them.
SCHOOLING = (4.0, 6.0, 9.0, 12.0, 16.0)


def _schooling(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.choice(SCHOOLING, size=n, p=[0.1, 0.2, 0.3, 0.25, 0.15])
    return x, 0.1 * x + rng.normal(size=n)


def test_binscatter_gives_a_discrete_x_one_bin_per_value():
    """Twenty equal-count bins would put several bins at x = 12 whose y
    means differ only by sampling noise, and others astride two values at
    an x no observation takes. Each value is its own bin instead."""
    ft.setup()
    fig, ax = plt.subplots()
    x, y = _schooling()
    xm, ym, _ = ft.binscatter(ax, x, y, bins=20)
    assert list(xm) == list(SCHOOLING)
    assert ym == pytest.approx([y[x == v].mean() for v in SCHOOLING])
    plt.close(fig)


def test_binscatter_keeps_a_mass_point_in_one_bin():
    """Half the observations at zero fill ten of the twenty quantile bins:
    they make one bin, the bins they empty are dropped, and the other ten
    stay."""
    ft.setup()
    fig, ax = plt.subplots()
    rng = np.random.default_rng(1)
    x = np.concatenate([np.zeros(1000), rng.uniform(1, 2, 1000)])
    xm, _, _ = ft.binscatter(ax, x, x + rng.normal(size=2000), bins=20)
    assert len(xm) == 11
    assert xm[0] == 0 and (xm[1:] >= 1).all()
    plt.close(fig)


def test_binscatter_gives_continuous_x_every_bin():
    ft.setup()
    fig, ax = plt.subplots()
    rng = np.random.default_rng(3)
    for n in (400, 1003):    # bins of equal and of unequal counts
        x = rng.normal(size=n)
        xm, _, _ = ft.binscatter(ax, x, x + rng.normal(size=n), bins=20)
        assert len(xm) == 20 and (np.diff(xm) > 0).all()
    plt.close(fig)


def test_binscatter_does_not_depend_on_the_order_of_the_rows():
    """Rounded data, so many values are tied and more than `bins` remain:
    the bin means and the slope come out the same to the last digit
    whatever order the rows arrive in."""
    ft.setup()
    fig, ax = plt.subplots()
    rng = np.random.default_rng(4)
    x = np.round(rng.normal(size=3000), 1)
    y = x + rng.normal(size=3000)
    first = ft.binscatter(ax, x, y, bins=20)
    for _ in range(3):
        o = rng.permutation(len(x))
        again = ft.binscatter(ax, x[o], y[o], bins=20)
        assert np.array_equal(again.x, first.x)
        assert np.array_equal(again.y, first.y)
        assert again.slope == first.slope
    plt.close(fig)


def test_binscatter_draws_its_fit_across_the_bin_means():
    """With skewed x the largest observations sit far beyond the last bin
    mean. A fit drawn out to them would run where no dot is shown and set
    the panel's width by the single most extreme observation."""
    ft.setup()
    fig, ax = plt.subplots()
    rng = np.random.default_rng(5)
    x = np.exp(rng.normal(size=2000))
    xm, _, _ = ft.binscatter(ax, x, x + rng.normal(size=2000))
    fit, = [ln for ln in ax.get_lines() if ln._figtools_refcurve]
    assert list(fit.get_xdata()) == [xm[0], xm[-1]]
    assert ax.get_xlim()[1] < x.max()
    plt.close(fig)


def test_panels_keep_the_document_width():
    ft.setup()
    fig, axes = ft.panels(2)
    assert fig.get_size_inches()[0] == pytest.approx(
        plt.rcParams['figure.figsize'][0])
    assert len(axes) == 2
    plt.close(fig)


def test_save_writes_each_target_and_restores_the_figure(tmp_path):
    ft.setup()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    yr = np.arange(2000, 2020)
    ax.plot(yr, np.linspace(1, 2, 20), label='a')
    ax.plot(yr, np.linspace(2, 1, 20), label='b')
    ft.label_lines(ax)
    ft.save(fig, tmp_path / 'demo')
    assert (tmp_path / 'demo.pdf').exists()
    assert (tmp_path / 'demo_slides.pdf').exists()
    assert tuple(fig.get_size_inches()) == pytest.approx((6.4, 4.8))
    plt.close(fig)


def test_save_rejects_an_unknown_target(tmp_path):
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    with pytest.raises(ValueError, match='unknown targets'):
        ft.save(fig, tmp_path / 'x', targets=('poster',))
    plt.close(fig)


def test_save_takes_targets_from_any_iterable_and_refuses_none_or_a_string(tmp_path):
    """The checks and the writing each pass over `targets`, so a generator
    would be spent after the first and nothing written, with no error."""
    ft.setup()
    fig = _small_figure()
    written = ft.save(fig, tmp_path / 'gen', targets=(t for t in ['paper']))
    assert [p.name for p in written] == ['gen.pdf']
    with pytest.raises(ValueError, match='targets is empty'):
        ft.save(fig, tmp_path / 'none', targets=[])
    with pytest.raises(ValueError, match=r"\('paper',\)"):
        ft.save(fig, tmp_path / 'str', targets='paper')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['gen.digest.txt', 'gen.pdf']
    plt.close(fig)


def test_widths_naming_a_new_target_adds_its_file(tmp_path):
    ft.setup()
    fig = _small_figure()
    written = ft.save(fig, tmp_path / 'fig', widths={'poster': 9.0})
    assert [p.name for p in written] == ['fig.pdf', 'fig_slides.pdf',
                                         'fig_poster.pdf']
    assert _width_in(written[2]) == pytest.approx(9.0, abs=0.01)
    plt.close(fig)


def test_widths_can_resize_paper_or_slides(tmp_path):
    ft.setup()
    fig = _small_figure()
    paper, slides = ft.save(fig, tmp_path / 'fig', widths={'paper': 6.2})
    assert _width_in(paper) == pytest.approx(6.2, abs=0.01)
    assert _width_in(slides) == pytest.approx(4.1, abs=0.01)
    poster, = ft.save(fig, tmp_path / 'big', targets=('poster',),
                      widths={'poster': 9.0})
    assert poster.name == 'big_poster.pdf'
    plt.close(fig)


def test_a_width_for_a_target_left_out_is_refused(tmp_path):
    """Ignored, the poster width would leave the caller expecting a file
    that was never written."""
    ft.setup()
    fig = _small_figure()
    with pytest.raises(ValueError, match=r"widths names \['poster'\]"):
        ft.save(fig, tmp_path / 'fig', targets=('paper',),
                widths={'poster': 9.0})
    assert list(tmp_path.iterdir()) == []
    plt.close(fig)


def test_save_refuses_a_missing_directory(tmp_path):
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    with pytest.raises(FileNotFoundError):
        ft.save(fig, tmp_path / 'nope' / 'x')
    plt.close(fig)


# --- whole-number ticks -------------------------------------------------------

# An interval and tick count where matplotlib's default steps go fractional:
# sixteen years in one panel of a pair, whose direct labels ("new
# regulation", country names) leave the axis room for seven ticks.
YEARS, NBINS = (2007.25, 2023.18), 7


def _year_axes(nbins=NBINS):
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot(np.arange(2008, 2024), np.linspace(20, 45, 16), label='Portugal')
    ax.set_xlim(*YEARS)
    ax.xaxis.get_major_locator().set_params(nbins=nbins)
    return fig, ax


def test_the_default_locator_would_put_half_years_on_this_axis():
    """The companion to the tests below: a rule that never fires would pass
    a figure full of 2007.5s."""
    bare = matplotlib.ticker.AutoLocator()
    bare.set_params(nbins=NBINS)
    ticks = bare.tick_values(*YEARS)
    assert not np.array_equal(ticks, np.round(ticks))


def test_whole_number_data_gets_whole_number_ticks():
    fig, ax = _year_axes()
    ticks = ax.get_xticks()
    assert np.array_equal(ticks, np.round(ticks)), ticks
    plt.close(fig)


def test_a_reference_rule_at_a_half_year_is_furniture_not_data():
    """The rule marking a break between two regimes sits at 2020.5; it is
    not a reason to label the axis in halves."""
    fig, ax = _year_axes()
    ft.refline(ax, 2020.5, axis='x', label='new regulation')
    ticks = ax.get_xticks()
    assert np.array_equal(ticks, np.round(ticks)), ticks
    plt.close(fig)


def test_whole_numbers_plotted_as_points_count_too():
    """Scatter and dot-plot marks live in collections, not in `ax.lines`."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.scatter(np.arange(2008, 2024), np.linspace(20, 45, 16))
    ax.set_xlim(*YEARS)
    ax.xaxis.get_major_locator().set_params(nbins=NBINS)
    ticks = ax.get_xticks()
    assert np.array_equal(ticks, np.round(ticks)), ticks
    plt.close(fig)


def test_fractional_data_keeps_its_fractional_ticks():
    """The rule is about ticks the data cannot occupy, not about round
    numbers: an axis of elasticities still gets its halves."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot(np.linspace(2007.25, 2023.18, 16), np.linspace(20, 45, 16))
    ax.set_xlim(*YEARS)
    ax.xaxis.get_major_locator().set_params(nbins=NBINS)
    ticks = ax.get_xticks()
    assert not np.array_equal(ticks, np.round(ticks)), ticks
    plt.close(fig)


def test_an_axes_with_nothing_readable_is_left_alone():
    """Circles drawn by hand are patches `_axis_data` does not read; with
    nothing to judge by the default ticks stand."""
    ft.setup()
    fig, ax = plt.subplots()
    for year in range(2008, 2024):
        ax.add_patch(matplotlib.patches.Circle((year, 30), 0.4))
    ax.set_xlim(*YEARS)
    ax.xaxis.get_major_locator().set_params(nbins=NBINS)
    ticks = ax.get_xticks()
    assert not np.array_equal(ticks, np.round(ticks)), ticks
    plt.close(fig)


def _grouped(ax, yr, width, at, **kw):
    """Calls of `bar` side by side over each of the years, one per offset."""
    for k, off in enumerate(at):
        ax.bar(yr + off, np.linspace(1.5, 4.5, len(yr)) + k, width, **kw)


_BARS = {
    'bars': lambda ax, yr: ax.bar(yr, yr % 5 + 0.5),
    'bars from the year on': lambda ax, yr: ax.bar(yr, yr % 5 + 0.5, align='edge'),
    'stacked': lambda ax, yr: (ax.bar(yr, yr % 3 + 1.5), ax.bar(yr, yr % 2 + 1, bottom=yr % 3 + 1.5)),
    'two a year': lambda ax, yr: _grouped(ax, yr, 0.4, (-0.2, 0.2)),
    'three a year with error bars': lambda ax, yr: _grouped(ax, yr, 0.25, (-0.27, 0, 0.27), yerr=0.3),
    'three from the year on': lambda ax, yr: _grouped(ax, yr, 0.25, (0, 0.25, 0.5)),
    'two a year, one with years missing': lambda ax, yr: (
        ax.bar(yr - 0.2, yr % 5 + 0.5, 0.4), ax.bar(yr[3:9:2] + 0.2, [2, 3, 4], 0.4)),
    'two a year on two axes': lambda ax, yr: (
        ax.bar(yr - 0.2, yr % 5 + 0.5, 0.35), ax.twinx().bar(yr + 0.2, yr % 3 + 0.5, 0.35)),
    'a histogram': lambda ax, yr: ax.hist(np.repeat(yr, 3), bins=np.arange(2008, 2025)),
    'a histogram of two': lambda ax, yr: ax.hist([yr, yr[:9]], bins=np.arange(2008, 2025)),
    'a histogram in outline': lambda ax, yr: ax.hist(yr, bins=np.arange(2008, 2025), histtype='step'),
    'names': lambda ax, yr: ft.label_scatter(ax, yr[::3], yr[::3] % 5 + 0.5, list('abcdef')),
}


@pytest.mark.parametrize('limits', [False, True])
@pytest.mark.parametrize('kind', _BARS)
def test_bars_over_years_get_whole_years_for_ticks(kind, limits):
    """At the width of a slide matplotlib's steps label sixteen bars 2007.5,
    2010.0, 2012.5, years no bar stands on."""
    ft.setup()
    yr = np.arange(2008, 2024)
    fig, ax = plt.subplots(figsize=(4.1, 3.1))
    if limits:
        ax.set_xlim(2007.4, 2024.1)
    _BARS[kind](ax, yr)
    bare = matplotlib.ticker.AutoLocator()
    bare.set_axis(ax.xaxis)
    for width in (4.1, 5.9, 4.1):
        fig.set_size_inches(width, 3.1)
        fig.canvas.draw()
        assert np.array_equal(ax.get_xticks(), np.round(ax.get_xticks()))
    if kind != 'names':
        assert not np.array_equal(bare(), np.round(bare()))   # the case is one
    plt.close(fig)


@pytest.mark.parametrize('draw', [
    lambda ax: ax.bar(['a', 'b', 'c'], [1, 2, 3]),
    lambda ax: (ax.bar([0, 1, 2], [1, 2, 1]), ax.bar([0, 1, 2], [1, 0, 2], bottom=[1, 2, 1])),
    lambda ax: ax.bar(np.array(['2020', '2021'], 'datetime64[Y]').astype('datetime64[D]'), [1, 3], 90),
    lambda ax: ax.hist([1, 1, 2, 2, 2, 3], bins=3),
    lambda ax: ax.hist([1, 1, 2, 2, 2, 3], bins=3, histtype='step'),
])
def test_counts_shown_as_bars_get_whole_ticks(draw):
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 3.1))
    draw(ax)
    fig.canvas.draw()
    assert [t for t in ax.get_yticks() if t <= 3] == [0, 1, 2, 3]
    plt.close(fig)


@pytest.mark.parametrize('draw', [
    lambda ax: ax.bar(range(3), [0.2, 0.55, 0.8]),
    lambda ax: (ax.bar(range(3), [0.2, 0.5, 0.9]), ax.bar(range(3), [0.8, 0.5, 0.1], bottom=[0.2, 0.5, 0.9])),
    lambda ax: ax.hist(np.linspace(-1, 1, 40) ** 3, density=True),
    lambda ax: ft.label_scatter(ax, [0.2, 0.5], [0.3, 0.6], ['PT', 'ES']),
])
def test_shares_beside_a_line_from_0_to_1_keep_ticks_between_them(draw):
    """The line alone is whole numbers, and would leave only 0 and 1."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 3.1))
    draw(ax)
    ft.refcurve(ax, [0, 1], [0, 1])
    fig.canvas.draw()
    assert sum(0 < t < 1 for t in ax.get_yticks()) >= 3
    plt.close(fig)


@pytest.mark.parametrize('where, step', [(np.arange(0.5, 4, 0.5), 0.4), (np.arange(2.5, 20, 5), 4)])
def test_bars_that_stand_between_whole_numbers_keep_their_ticks(where, step):
    """Bars at 2.5, 7.5, 12.5, the middle of each class of five, may be
    labelled there, and bars at 0.5, 1.0, 1.5 too, stacked as well."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 4))
    ax.bar(where, where + 1, step)
    ax.bar(where, where, step, bottom=where + 1)
    fig.canvas.draw()
    ticks = ax.get_xticks()
    assert not np.array_equal(ticks, np.round(ticks)), ticks
    plt.close(fig)


@pytest.mark.parametrize('shares_first', [True, False])
def test_panels_sharing_an_axis_take_ticks_that_suit_them_all(shares_first):
    ft.setup()
    fig, axs = ft.panels(2, sharey=True)
    for ax, y in zip(axs, ([0.2, 0.55, 0.8], [0, 1, 0]) if shares_first else ([0, 1, 0], [0.2, 0.55, 0.8])):
        ax.plot(range(3), y)
    fig.canvas.draw()
    assert all(sum(0 < t < 1 for t in ax.get_yticks()) >= 3 for ax in axs)
    plt.close(fig)


def test_bars_with_nothing_to_read_leave_the_ticks_alone():
    """Bars on 3D axes have no edges, and a call may draw none."""
    ft.setup()
    fig = plt.figure()
    fig.add_subplot(121, projection='3d').bar([1, 2, 3], [1, 2, 3])
    ax = fig.add_subplot(122)
    ax.bar([], [])
    ax.bar([1, 2], [np.nan, np.nan])
    fig.canvas.draw()
    plt.close(fig)


def test_a_value_hidden_by_a_mask_does_not_decide_the_ticks():
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 3.1))
    ax.scatter(range(4), np.ma.masked_equal([1, 2.5, 2, 3], 2.5))
    fig.canvas.draw()
    assert np.array_equal(ax.get_yticks(), np.round(ax.get_yticks()))
    plt.close(fig)


# --- export size ----------------------------------------------------------------

def _width_in(pdf):
    """A PDF's page width in inches, read from its MediaBox."""
    box = re.search(rb'/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)'
                    rb'\s+([-\d.]+)\s*\]', pdf.read_bytes())
    x0, _, x1, _ = (float(v) for v in box.groups())
    return (x1 - x0) / 72


def test_save_writes_each_target_at_its_exact_width(tmp_path):
    """Cropped to its drawn content and padded, a figure meant for 5.9in
    comes out about 6.02in wide."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    yr = np.arange(2000, 2020)
    for name, end in [('first', 2.0), ('second', 1.5), ('third', 1.0)]:
        ax.plot(yr, np.linspace(1, end, 20), label=name)
    ft.label_lines(ax)
    paper, slides = ft.save(fig, tmp_path / 'demo')
    assert _width_in(paper) == pytest.approx(5.9, abs=0.01)
    assert _width_in(slides) == pytest.approx(4.1, abs=0.01)
    plt.close(fig)


def test_figures_built_alike_save_at_one_size(tmp_path):
    """The one-scale recipe: one figure size and one axes box, so figures
    differing only in their tick labels stack aligned. Cropped to their
    content, as a plain savefig crops them, the two differ."""
    ft.setup()
    saved, cropped = [], []
    for top in (1, 50000):
        fig = plt.figure(figsize=(5.9, 3.0), layout='none')
        ax = fig.add_axes([0.15, 0.15, 0.8, 0.8])
        ax.plot([0, 1], [0, top])
        saved.append([_width_in(p) for p in ft.save(fig, tmp_path / f'{top}')])
        fig.savefig(tmp_path / f'{top}_cropped.pdf')
        cropped.append(_width_in(tmp_path / f'{top}_cropped.pdf'))
        plt.close(fig)
    assert saved[0] == pytest.approx([5.9, 4.1], abs=0.01)
    assert saved[1] == pytest.approx([5.9, 4.1], abs=0.01)
    assert abs(cropped[0] - cropped[1]) > 0.05


# --- the digest switch ----------------------------------------------------------

def _without_lines(path):
    """A companion without the lines that say where in the code the figure
    was made, whose line numbers hold any figure a test may look for."""
    return '\n'.join(ln for ln in digest.read_companion(path).splitlines() if not ln.startswith(('source:', 'created:')))


def _carries_digest(pdf):
    """Whether the companion of a PDF `save` wrote holds the figure's values."""
    text = digest.read_companion(digest.find_companion(pdf))
    return 'digest: off' not in text and '\nseries 1: ' in text


def _small_figure():
    fig, ax = plt.subplots(figsize=(5.9, 3.0))
    ax.plot([2000, 2010], [0, 1], label='a')
    return fig


def test_save_leaves_the_digest_out_when_told(tmp_path):
    ft.setup()
    fig = _small_figure()
    on, = ft.save(fig, tmp_path / 'on', targets=('paper',))
    off, = ft.save(fig, tmp_path / 'off', targets=('paper',), digest=False)
    assert _carries_digest(on)
    assert not _carries_digest(off)
    plt.close(fig)


def test_setup_without_the_digest_reaches_save(tmp_path):
    """Turned off in `setup`, the digest stays out of what `save` writes
    unless a call asks for it."""
    try:
        ft.setup(digest=False)
        fig = _small_figure()
        off, = ft.save(fig, tmp_path / 'off', targets=('paper',))
        on, = ft.save(fig, tmp_path / 'on', targets=('paper',), digest=True)
        assert not _carries_digest(off)
        assert _carries_digest(on)
        plt.close(fig)
    finally:
        ft.setup(digest=True)


def test_a_figure_drawn_with_the_digest_off_keeps_its_values_out(tmp_path):
    """Saved after the `style` block that drew it, or once the digest is on
    again, it had its values written: confidential ones, as that is what the
    digest is turned off for."""
    def kept(fig, **kw):
        path, = ft.save(fig, tmp_path / 'fig', targets=('paper',), **kw)
        return _carries_digest(path)

    try:
        ft.setup()
        before, drawn_on, reused = (_small_figure() for _ in range(3))
        plt.figure(before.number)
        with ft.style(digest=False):
            assert plt.gcf() is before
            inside = _small_figure()
            drawn_on.axes[0].scatter([2001], [0.5])
            plt.figure(reused.number, clear=True).add_subplot().plot([2000, 2010], [0, 1])
            before.canvas.draw()   # shown, not drawn on
            with ft.style(base=14):   # a choice of type alone
                larger = _small_figure()
            with ft.style(digest=True):
                asked_for = _small_figure()
        ft.setup(digest=False)
        between = _small_figure()
        with ft.style(base=14):
            slide = _small_figure()
            assert not kept(slide)
        ft.setup(digest=True)
        with ft.style(base=14):
            assert kept(_small_figure())
        assert [kept(f) for f in (inside, larger, between, slide, drawn_on, reused)] == [False] * 6
        # A copy, and a figure another process sent, are marked too.
        assert not kept(copy.deepcopy(inside))
        assert not kept(pickle.loads(pickle.dumps(inside)))
        assert [kept(f) for f in (before, asked_for, _small_figure())] == [True] * 3
        assert kept(inside, digest=True)
        assert not kept(before, digest=False)
        # Told once to hold its values, or not, `save` forgets it.
        assert not kept(inside)
        assert kept(before)
    finally:
        ft.setup()
        plt.close('all')


def _open_figure():
    """A figure to be drawn on later: a line, points, a text, an inset, a
    line not shown and bars beside named ticks."""
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(5.9, 3.0))
    ax.plot([1, 2, 3], [1, 2, 3], label='a')
    ax.plot([1, 2, 3], [3, 2, 1], visible=False)
    ax.scatter([1, 2, 3], [2, 2, 2])
    ax.text(2, 1, 'a note')
    ax.inset_axes([.1, .6, .3, .3]).plot([1, 2], [1, 2])
    bars.bar([0, 1], [1, 2])
    bars.set_xticks([0, 1], ['North', 'South'])
    bars.set_yticks([0, 1, 2, 3], ['none', 'one', 'two', 'three'])
    return fig


# What a figure can be given while the digest is off: 77, which is then to be
# in no companion.
_GIVEN = {
    'points': lambda fig: fig.axes[0].scatter([1, 2], [77, 2]),
    'an axes': lambda fig: fig.add_axes([.5, .5, .2, .2]).plot([1, 77]),
    'an inset': lambda fig: fig.axes[0].inset_axes([.6, .1, .3, .3]).plot([1, 77]),
    'points in an inset there was': lambda fig: fig.axes[0].child_axes[0].scatter([1, 2], [77, 2]),
    'data on a line there was': lambda fig: fig.axes[0].lines[0].set_data([1, 2, 3], [1, 77, 3]),
    'places on points there were': lambda fig: fig.axes[0].collections[0].set_offsets([[1, 77], [2, 2]]),
    'a height on a bar there was': lambda fig: fig.axes[1].patches[0].set_height(77),
    'words in a text there was': lambda fig: fig.axes[0].texts[0].set_text('the mean is 77'),
    'a place for a text there was': lambda fig: fig.axes[0].texts[0].set_position((2.77, 1)),
    'a name for a line there was': lambda fig: fig.axes[0].lines[0].set_label('firm 77'),
    'a title': lambda fig: fig.axes[0].set_title('mean 77'),
    'an axis label': lambda fig: fig.axes[0].set_xlabel('mean 77'),
    'a title of the figure': lambda fig: fig.suptitle('mean 77'),
    'a legend of the figure': lambda fig: fig.legend(['mean 77']),
    'names on ticks': lambda fig: fig.axes[1].set_xticks([0, 1], ['firm 77', 'firm 78'])}


@pytest.mark.parametrize('closed', [False, True], ids=['open', 'closed'])
@pytest.mark.parametrize('give', _GIVEN.values(), ids=_GIVEN)
def test_what_a_figure_is_given_with_the_digest_off_stays_out(give, closed, tmp_path, monkeypatch):
    """Whether the figure is open or a notebook has closed it after showing
    it, and whatever was there before."""
    monkeypatch.setattr(_save, 'collisions', lambda fig: fig.canvas.draw())   # what was given may overlap
    try:
        ft.setup()
        fig, other = _open_figure(), _open_figure()
        if closed:
            plt.close('all')
        with ft.style(digest=False):
            give(fig)
        ft.save(fig, tmp_path / 'fig', targets=('paper',))
        text = _without_lines(tmp_path / 'fig.digest.txt')
        assert 'digest: off' in text and '77' not in text
        other, = ft.save(other, tmp_path / 'other', targets=('paper',))
        assert _carries_digest(other)
    finally:
        ft.setup()
        plt.close('all')


@pytest.mark.parametrize(('hide', 'show'), [
    (lambda fig: fig.axes[0].lines[1].set_ydata([1, 77, 3]), lambda fig: fig.axes[0].lines[1].set_visible(True)),
    (lambda fig: fig.axes[0].plot([1, 77], visible=False), lambda fig: fig.axes[0].lines[-1].set_visible(True)),
    (lambda fig: fig.axes[1].set_yticks([0, 1, 2, 3], ['0', '1', '2', 'firm 77']),
     lambda fig: fig.axes[1].plot([0, 1], [3, 3]))], ids=['a hidden line', 'a new hidden line', 'a name on a tick'])
def test_what_is_hidden_with_the_digest_off_and_shown_later_stays_out(hide, show, tmp_path, monkeypatch):
    monkeypatch.setattr(_save, 'collisions', lambda fig: fig.canvas.draw())
    try:
        ft.setup()
        fig = _open_figure()
        fig.axes[1].set_yticks([0, 1, 2, 3], ['0', '1', '2', '3'])
        with ft.style(digest=False):
            hide(fig)
        show(fig)
        ft.save(fig, tmp_path / 'fig', targets=('paper',))
        assert '77' not in _without_lines(tmp_path / 'fig.digest.txt')
    finally:
        ft.setup()
        plt.close('all')


def test_a_figure_left_alone_with_the_digest_off_keeps_its_values(tmp_path):
    """Shown, saved, drawn at another size or closed meanwhile, it was given
    nothing: it is written as it would have been."""
    def area(ax):
        x = np.arange(10)
        drawn, = ft.band(ax, x, x / 10, 1 + x / 5, color='.8')
        ft.label_area(ax, drawn, 'the range of the estimates')
        ft.shade(ax, 2, 4, 'a crisis of some length')
        ft.refline(ax, 1, 'the mean')

    def inside(ax):
        ax.plot([0, 10], [0, 1], label='a long name to be broken')
        ax.plot([0, 10], [3, 2], label='another')
        ft.label_lines_inside(ax)

    def ends(ax):
        ax.plot([0, 10], [0, 1], label='a long name to be broken in the margin')
        ax.plot([0, 10], [.1, 1.01], label='another')
        ft.label_lines(ax)
        ax.scatter([1, 2, 3], [1, 2, 3], c=[1, 2, np.nan])
        ft.label_points(ax, [1, 2], [1, 2], ['p', 'q'])

    def table(ax):
        ax.plot([1, 2], [1, 2])
        ax.table([['a', 'b']], loc='top')

    def three(ax):
        ax.remove()
        plt.gcf().add_subplot(projection='3d').plot([1, 2], [1, 2], [1, 2])
        plt.gcf().add_axes([.1, .1, .2, .2]).plot([1, 2])

    try:
        ft.setup()
        figs = []
        for draw in (area, inside, ends, table, three):
            figs.append(plt.figure(figsize=(5.9, 4)))
            draw(figs[-1].add_subplot())
        figs.append(_open_figure())
        with ft.style(digest=False):
            for fig in figs:
                fig.canvas.draw()
                ft.save(fig, tmp_path / 'inside', targets=('paper',))
                fig.set_size_inches(4, 3)
                fig.canvas.draw()
            plt.close('all')
        for i, fig in enumerate(figs):
            fig.set_size_inches(5.9, 4)
            path, = ft.save(fig, tmp_path / f'fig{i}', targets=('paper',))
            assert _carries_digest(path)
    finally:
        ft.setup()
        plt.close('all')


def test_a_figure_made_without_pyplot_with_the_digest_off_stays_out(tmp_path, monkeypatch):
    """By matplotlib's own class, from a pickle or as a copy, and by pyplot
    once other settings took the place of figtools'."""
    from matplotlib.figure import Figure

    def drawn(fig):
        (fig.axes[0] if fig.axes else fig.add_subplot()).plot([1, 77])
        return fig
    monkeypatch.setattr(_save, 'collisions', lambda fig: fig.canvas.draw())
    try:
        ft.setup()
        kept = pickle.dumps(_open_figure())
        before, left_alone, given = Figure(), Figure(), _open_figure()
        left_alone.add_subplot().plot([1, 2])
        with ft.style(digest=False):
            figs = [drawn(Figure()), drawn(before), drawn(pickle.loads(kept)), drawn(copy.deepcopy(given))]
            with plt.style.context('default'):
                figs.append(drawn(plt.figure()))
            drawn(given)
            sent = pickle.dumps(given)   # to another process, or to be opened later
        figs.append(pickle.loads(sent))
        for fig in figs:
            ft.save(fig, tmp_path / 'fig', targets=('paper',))
            assert '77' not in _without_lines(tmp_path / 'fig.digest.txt')
        path, = ft.save(left_alone, tmp_path / 'left', targets=('paper',))
        assert _carries_digest(path)
    finally:
        ft.setup()
        plt.close('all')


def test_a_figure_that_cannot_be_read_stays_out():
    """Nothing says then whether it was given anything; the block runs."""
    try:
        ft.setup()
        fig, broken = _open_figure(), _open_figure()
        broken.axes[0].lines[0].get_xydata = broken.axes[0].lines[0].get_xdata = None
        with ft.style(digest=False):
            pass
        assert _style._digest_on
        assert [getattr(f, '_figtools_digest_off', False) for f in (fig, broken)] == [False, True]
    finally:
        ft.setup()
        plt.close('all')


def test_setup_and_save_refuse_a_digest_that_is_not_true_or_false(tmp_path):
    with pytest.raises(TypeError, match='setup: digest'):
        ft.setup(digest='no')
    ft.setup()
    fig = _small_figure()
    with pytest.raises(TypeError, match='save: digest'):
        ft.save(fig, tmp_path / 'x', digest=0)
    plt.close(fig)


# --- fingerprints: a current PDF is left as it is ---------------------------------

def _labelled_figure(colour='#009988', size=None, lw=None, label='first',
                     formatter=None):
    """The same figure on every call with the same arguments, as a document
    run again draws it."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    yr = np.arange(2000, 2020)
    ax.plot(yr, np.linspace(1, 2, 20), color=colour, lw=lw, label=label)
    ax.plot(yr, np.linspace(2, 1, 20), color='#0077BB', label='second')
    ft.label_lines(ax)
    if size is not None:
        ax.set_xlabel('year', fontsize=size)
    if formatter is not None:
        ax.yaxis.set_major_formatter(formatter)
    return fig


def _saved(tmp_path, **kw):
    """Save a freshly drawn figure to `tmp_path`/fig and return each PDF's
    (fingerprint, modification time, bytes)."""
    rc = kw.pop('rc', {})
    save_kw = {k: kw.pop(k) for k in ('widths', 'targets') if k in kw}
    fig = _labelled_figure(**kw)
    with matplotlib.rc_context(rc):
        paths = ft.save(fig, tmp_path / 'fig', **save_kw)
    plt.close(fig)
    return {p.name: (_fingerprint._stored_key(p), p.stat().st_mtime_ns, p.read_bytes())
            for p in sorted(tmp_path.glob('fig*.pdf'))}, paths


def test_save_leaves_the_pdfs_of_a_figure_drawn_again_as_they_are(tmp_path):
    ft.setup()
    first, paths = _saved(tmp_path)
    assert all(key for key, _, _ in first.values())
    again, paths_again = _saved(tmp_path)
    assert again == first   # same fingerprint, untouched: time and bytes
    assert [p.name for p in paths_again] == [p.name for p in paths]


@pytest.mark.parametrize('change', [
    {'colour': '#EE7733'}, {'size': 14}, {'lw': 2.5}, {'label': 'renamed'},
    {'rc': {'pdf.fonttype': 42}},
])
def test_save_rewrites_the_pdfs_of_a_changed_figure(tmp_path, change):
    """A change only of how the figure looks, or of a setting the PDF backend
    reads as it writes, makes the files stale."""
    ft.setup()
    first, _ = _saved(tmp_path, **({'size': 10} if 'size' in change else {}))
    changed, _ = _saved(tmp_path, **change)
    for name in first:
        assert changed[name][0] != first[name][0]
        assert changed[name][1] != first[name][1]


def test_save_rewrites_only_the_target_whose_width_changed(tmp_path):
    ft.setup()
    first, _ = _saved(tmp_path)
    wider, _ = _saved(tmp_path, widths={'paper': 6.2})
    assert wider['fig.pdf'][1] != first['fig.pdf'][1]
    assert wider['fig_slides.pdf'] == first['fig_slides.pdf']


def test_save_writes_a_missing_pdf_and_leaves_the_current_one(tmp_path):
    ft.setup()
    first, _ = _saved(tmp_path)
    (tmp_path / 'fig_slides.pdf').unlink()
    again, _ = _saved(tmp_path)
    assert again['fig.pdf'] == first['fig.pdf']
    assert again['fig_slides.pdf'][0] == first['fig_slides.pdf'][0]


def test_save_rewrites_a_pdf_that_carries_no_fingerprint(tmp_path):
    """A file written some other way under the same name is not taken as
    current, whatever it holds."""
    ft.setup()
    fig = _labelled_figure()
    fig.savefig(tmp_path / 'fig.pdf')
    plt.close(fig)
    assert _fingerprint._stored_key(tmp_path / 'fig.pdf') is None
    saved, _ = _saved(tmp_path, targets=('paper',))
    assert saved['fig.pdf'][0] is not None


def test_a_figure_that_cannot_be_pickled_is_written_every_time(tmp_path):
    ft.setup()
    lambda_ticks = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.1f}')
    assert _fingerprint._figure_fingerprint(_labelled_figure(formatter=lambda_ticks)) is None
    plt.close('all')
    first, _ = _saved(tmp_path, formatter=lambda_ticks)
    again, _ = _saved(tmp_path, formatter=lambda_ticks)
    for name in first:
        assert first[name][0] is None
        assert again[name][1] != first[name][1]


def test_a_figure_is_written_again_when_a_formatter_of_the_users_changes(tmp_path, monkeypatch):
    """A function goes into the fingerprint's pickle by name alone, so with
    its body changed the figure on disk would pass for current."""
    ft.setup()
    path = tmp_path / 'my_ticks.py'
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    for body in ("f'{v:.0f} km'", "f'{v:.0f} miles'"):
        path.write_text('import matplotlib.ticker as mt\n'
                        f'def ticks(v, p):\n    return {body}\n'
                        f'class Ticks(mt.ScalarFormatter):\n'
                        f'    def __call__(self, v, p=None):\n        return {body}\n')
        sys.modules.pop('my_ticks', None)
        importlib.invalidate_caches()
        module = importlib.import_module('my_ticks')
        for name, formatter in (('function', matplotlib.ticker.FuncFormatter(module.ticks)),
                                ('class', module.Ticks())):
            fig = _small_figure()
            fig.axes[0].yaxis.set_major_formatter(formatter)
            assert _fingerprint._figure_fingerprint(fig) is None
            before = (tmp_path / f'{name}.pdf').read_bytes() if body.endswith("miles'") else b''
            ft.save(fig, tmp_path / name, targets=('paper',))
            assert (tmp_path / f'{name}.pdf').read_bytes() != before
            plt.close(fig)
    monkeypatch.delitem(sys.modules, 'my_ticks')


def test_code_of_the_users_is_known_behind_a_cache_and_from_a_notebook(monkeypatch):
    """`functools.cache` hides a function in an object of its own, and a
    notebook's `__main__` is a module without a file."""
    ft.setup()

    def ticks(v, p=None):
        return f'{v}'

    typed = types.ModuleType('__main__')
    monkeypatch.setitem(sys.modules, '__main__', typed)
    ticks.__module__, ticks.__qualname__ = '__main__', 'ticks'
    typed.ticks = ticks
    cached = functools.lru_cache(ticks)
    for function in (ticks, cached, functools.partial(cached)):
        fig = _small_figure()
        typed.ticks = getattr(function, 'func', function)
        fig.axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(function))
        assert _fingerprint._figure_fingerprint(fig) is None
        plt.close(fig)


def test_a_figure_that_calls_code_of_the_users_is_written_every_time():
    """A function called when a limit changes, as in matplotlib's example of
    two scales, does not go into the figure's pickle, though it may set what
    the figure shows. Matplotlib's own, and figtools', are no reason."""
    ft.setup()
    fig = _small_figure()
    ax = fig.axes[0]
    ft.refline(ax, 0.5, 'rule')
    twin = ax.twinx()
    assert _fingerprint._figure_fingerprint(fig) is not None

    def follow(ax):
        twin.set_ylim(*(2 * v for v in ax.get_ylim()))

    for call in (follow, functools.partial(follow)):
        cid = ax.callbacks.connect('ylim_changed', call)
        assert _fingerprint._figure_fingerprint(fig) is None
        ax.callbacks.disconnect(cid)
        assert _fingerprint._figure_fingerprint(fig) is not None
    plt.close(fig)


@pytest.mark.parametrize('draw', [
    lambda ax: ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)),
    lambda ax: ax.yaxis.set_major_formatter('{x:.1f}'),
    lambda ax: ax.set_yscale('log'),
    lambda ax: ax.twinx().bar(['a', 'b'], [1, 2]),   # a counter Python 3.14 does not pickle
], ids=['percent', 'format string', 'log', 'categories'])
def test_library_formatters_and_scales_leave_a_figure_its_fingerprint(draw):
    ft.setup()
    fig = _small_figure()
    draw(fig.axes[0])
    assert _fingerprint._figure_fingerprint(fig) is not None
    plt.close(fig)


def test_the_fingerprint_is_the_same_in_two_fresh_processes():
    """Memory addresses differ between processes; the canonical pickle
    leaves out the one place a figure's pickle holds them."""
    script = (
        'import matplotlib; matplotlib.use("Agg")\n'
        'import matplotlib.pyplot as plt, numpy as np, figtools as ft\n'
        'from figtools import _fingerprint\n'
        'ft.setup()\n'
        'fig, ax = plt.subplots()\n'
        'yr = np.arange(2000, 2020)\n'
        'ax.plot(yr, np.linspace(1, 2, 20), label="a")\n'
        'ax.plot(yr, np.linspace(2, 1, 20), label="b")\n'
        'ft.label_lines(ax)\n'
        'print(_fingerprint._figure_fingerprint(fig))\n'
    )
    runs = [subprocess.run([sys.executable, '-c', script], capture_output=True,
                           text=True, check=True).stdout.strip() for _ in range(2)]
    assert re.fullmatch('[0-9a-f]{64}', runs[0])
    assert runs[0] == runs[1]


def test_the_fingerprint_does_not_move_when_the_figure_is_pickled_again():
    """matplotlib's callback registries take a new callback id each time
    they are pickled; up to 0.11 that made a figure's fingerprint change
    with every call, so a figure fingerprinted once before `save` was
    written again although nothing in it had changed."""
    ft.setup()
    fig = _labelled_figure()
    fig.canvas.draw()
    assert len({_fingerprint._figure_fingerprint(fig) for _ in range(3)}) == 1
    plt.close(fig)


# --- what a saved PDF carries, and its companion -------------------------------

def test_a_saved_pdf_carries_nothing_figtools_wrote_but_its_fingerprint(tmp_path):
    """The digest and the source go to the companion. The one entry left is
    the fingerprint, in the catalog, which LaTeX never copies into a
    document that includes the figure; the document information, which
    pdfLaTeX and LuaLaTeX copy, holds only matplotlib's own entries."""
    ft.setup()
    fig = _labelled_figure()
    for pdf in ft.save(fig, tmp_path / 'fig'):
        data = pdf.read_bytes()
        assert data.count(b'figtools') == 1
        assert b'/figtools-digest' not in data and b'/figtools-source' not in data
        trailer, _, _, start, end, _ = _fingerprint._pdf_catalog(data)
        assert b'/figtools-fingerprint' in data[start:end] and b'/Type /Catalog' in data[start:end]
        info = re.search(rb'/Info\s+(\d+)\s+0\s+R', trailer)[1]
        at = _fingerprint._pdf_object_offset(data, int(trailer.split(b'/Prev ')[1].split()[0]), int(info))
        body = data[at:data.index(b'endobj', at)]
        assert b'Matplotlib' in body and b'figtools' not in body
        assert _fingerprint._stored_key(pdf) is not None
    plt.close(fig)


def test_the_fingerprint_goes_in_by_an_incremental_update_any_reader_takes(tmp_path):
    """The update appends a new version of the catalog, a cross-reference
    table holding it and a trailer pointing back; the original bytes stay
    as matplotlib wrote them."""
    ft.setup()
    fig = _labelled_figure()
    plain = tmp_path / 'plain.pdf'
    with matplotlib.rc_context({'savefig.bbox': 'standard'}):
        fig.savefig(plain)
    original = plain.read_bytes()
    data = _fingerprint._with_fingerprint(original, 'ab' * 32)
    plain.write_bytes(data)
    assert data.startswith(original) and data.endswith(b'%%EOF\n')
    assert _fingerprint._stored_key(plain) == 'ab' * 32
    with pytest.raises(ValueError, match='already carries'):
        _fingerprint._with_fingerprint(data, 'cd' * 32)
    if shutil.which('qpdf'):
        check = subprocess.run(['qpdf', '--check', str(plain)], capture_output=True,
                               text=True, check=False)
        assert check.returncode == 0, check.stdout + check.stderr
    plt.close(fig)


def test_a_pdf_with_its_fingerprint_in_the_document_information_is_rewritten(tmp_path):
    """figtools 0.9 kept the fingerprint, and the digest, in the document
    information, which a paper including the figure copies; such a PDF is
    not taken as current, so the first run after upgrading rewrites it."""
    ft.setup()
    first, _ = _saved(tmp_path, targets=('paper',))
    key = first['fig.pdf'][0]
    fig = _labelled_figure()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unknown infodict keyword')
        fig.savefig(tmp_path / 'fig.pdf', metadata={'figtools-fingerprint': key})
    plt.close(fig)
    assert _fingerprint._stored_key(tmp_path / 'fig.pdf') is None
    again, _ = _saved(tmp_path, targets=('paper',))
    assert again['fig.pdf'][0] == key
    assert b'figtools' not in again['fig.pdf'][2].split(b'/Type /Catalog')[0]


def _companion_text(path):
    return (path.parent / f'{path.name}.digest.txt').read_bytes().decode('utf-8')


def test_save_writes_a_companion_holding_every_value(tmp_path):
    ft.setup()
    fig = _labelled_figure()
    ft.save(fig, tmp_path / 'fig')
    plt.close(fig)
    text = _companion_text(tmp_path / 'fig')
    head = text.split('\n\n')[0].splitlines()
    assert head[0] == 'figure: fig' and head[1].startswith('source: ')
    assert head[2].startswith('created: ')
    assert head[3:5] == ['file: fig.pdf, 5.9 x 4.425 in', 'file: fig_slides.pdf, 4.1 x 3.075 in']
    rows = text.split('series 1: first (line, #009988)\nx\ty\n')[1].split('\n\n')[0].splitlines()
    assert len(rows) == 20 and rows[0] == '2000\t1' and rows[-1] == '2019\t2'
    assert '\nseries 2: second (line, #0077bb)\n' in text
    assert b'\r' not in (tmp_path / 'fig.digest.txt').read_bytes()


def test_the_companion_is_the_same_in_two_fresh_processes(tmp_path):
    """Nothing in the companion depends on the run: no time, no memory
    address, no order a set or a dict could change."""
    script = tmp_path / 'make.py'
    script.write_text(
        'import matplotlib; matplotlib.use("Agg")\n'
        'import sys\n'
        'import matplotlib.pyplot as plt, numpy as np, figtools as ft\n'
        'ft.setup()\n'
        'fig, ax = plt.subplots()\n'
        'yr = np.arange(2000, 2020)\n'
        'ax.plot(yr, np.sin(yr / 3), label="a")\n'
        'ax.scatter(yr, np.cos(yr / 3), label="b")\n'
        'ft.refline(ax, 0, "zero")\n'
        'ft.label_lines(ax)\n'
        'ft.save(fig, sys.argv[1])\n', encoding='utf-8')
    texts = []
    for run in ('one', 'two'):
        folder = tmp_path / run
        folder.mkdir()
        subprocess.run([sys.executable, str(script), str(folder / 'fig')], check=True)
        texts.append((folder / 'fig.digest.txt').read_bytes())
    assert texts[0] == texts[1]
    assert b'\nseries 2: b (points, #0077bb)\nx\ty\n2000\t' in texts[0]


def test_save_leaves_a_current_companion_and_restores_a_missing_one(tmp_path):
    """The companion is written on every call, through the comparison, so
    one deleted or left stale comes back though the PDFs are current."""
    ft.setup()
    _saved(tmp_path)
    companion = tmp_path / 'fig.digest.txt'
    before = companion.stat().st_mtime_ns, companion.read_bytes()
    pdfs, _ = _saved(tmp_path)
    assert (companion.stat().st_mtime_ns, companion.read_bytes()) == before
    companion.unlink()
    again, _ = _saved(tmp_path)
    assert again == pdfs   # the PDFs current, untouched
    assert companion.read_bytes() == before[1]
    companion.write_bytes(before[1].replace(b'2019\t2', b'2019\t3'))
    _saved(tmp_path)
    assert companion.read_bytes() == before[1]


def test_a_companion_without_the_digest_keeps_the_source(tmp_path):
    ft.setup()
    fig = _small_figure()
    ft.save(fig, tmp_path / 'off', targets=('paper',), digest=False)
    plt.close(fig)
    lines = _companion_text(tmp_path / 'off').splitlines()
    assert lines[0] == 'figure: off' and lines[1].startswith('source: ')
    assert lines[2].startswith('created: ')
    assert lines[3:] == ['file: off.pdf, 5.9 x 3 in', 'digest: off, so no values are recorded']


# --- the source record: where in the code each figure was saved from ----------

def _pdf_source(pdf, label='source'):
    """The `source:` line, or the line `label` names, of the companion of a
    PDF `save` wrote, without its label, or None when the companion has
    none."""
    for line in digest.read_companion(digest.find_companion(pdf)).splitlines():
        if line.startswith(f'{label}: '):
            return line[len(label) + 2:]
    return None


def test_save_records_the_file_and_line_that_called_it(tmp_path):
    ft.setup()
    folder = tmp_path / 'figures'
    folder.mkdir()
    fig = _labelled_figure()
    line = inspect.currentframe().f_lineno + 1
    paths = ft.save(fig, folder / 'fig')
    plt.close(fig)
    for pdf in paths:
        file, _, at = _pdf_source(pdf).rpartition(':')
        assert int(at) == line
        assert '\\' not in file
        # Relative to the companion's folder, the PDFs' too; absolute where
        # the test file and the temporary folder lie on different drives, as
        # on Windows CI.
        assert (folder / file).resolve() == Path(__file__).resolve()


def _run_script(script, out):
    """Run `script` as Python runs a file, with a freshly drawn figure to
    save to `out`."""
    fig = _labelled_figure()
    runpy.run_path(str(script), init_globals={'ft': ft, 'fig': fig, 'out': out})
    plt.close(fig)


def test_a_figure_follows_its_script_but_not_the_line_of_the_call(tmp_path):
    """Code moved within its file leaves a current PDF and its companion as
    they are, the companion with the line it recorded; a script moved or
    renamed writes both again."""
    ft.setup()
    code, figures = tmp_path / 'code', tmp_path / 'figures'
    code.mkdir()
    figures.mkdir()
    script, pdf = code / 'make.py', figures / 'fig.pdf'
    companion = figures / 'fig.digest.txt'
    call = 'ft.save(fig, out, targets=("paper",))\n'
    script.write_text(call)
    _run_script(script, figures / 'fig')
    assert _pdf_source(pdf) == '../code/make.py:1'
    before = [(f.stat().st_mtime_ns, f.read_bytes()) for f in (pdf, companion)]
    script.write_text('\n\n\n' + call)
    _run_script(script, figures / 'fig')
    assert [(f.stat().st_mtime_ns, f.read_bytes()) for f in (pdf, companion)] == before
    renamed = script.rename(code / 'draw.py')
    _run_script(renamed, figures / 'fig')
    assert _pdf_source(pdf) == '../code/draw.py:4'
    assert pdf.stat().st_mtime_ns != before[0][0]


def test_the_source_record_keeps_a_path_beyond_ascii(tmp_path):
    ft.setup()
    code, figures = tmp_path / 'código', tmp_path / 'figuras ção'
    code.mkdir()
    figures.mkdir()
    script, pdf = code / 'make.py', figures / 'fig.pdf'
    script.write_text('ft.save(fig, out, targets=("paper",))\n')
    _run_script(script, figures / 'fig')
    assert _pdf_source(pdf) == '../código/make.py:1'
    assert '../código/make.py:1'.encode() in (figures / 'fig.digest.txt').read_bytes()   # UTF-8


# --- the creation record: where in the code each figure was created ----------

_DRAW_IN_FUNCTIONS = '''\
def first():
    fig, axes = ft.panels(2)
    axes[0].plot([1, 2, 3], [1, 3, 2])
    return fig

def second():
    fig = plt.figure()
    fig.add_subplot().plot([1, 2, 3], [2, 1, 3])
    return fig

for name, draw in (('first', first), ('second', second)):
    fig = draw()
    ft.save(fig, out / name, targets=('paper',))
    plt.close(fig)
'''


def test_each_figure_records_the_function_that_created_it(tmp_path):
    """Figures drawn in functions of their own and saved in one loop share
    the source line, the loop's, and each names its function as the place
    it was created: past `panels` and pyplot, at the user's own line."""
    ft.setup()
    code, figures = tmp_path / 'code', tmp_path / 'figures'
    code.mkdir()
    figures.mkdir()
    script = code / 'make.py'
    script.write_text(_DRAW_IN_FUNCTIONS)
    runpy.run_path(str(script), init_globals={'ft': ft, 'plt': plt, 'out': figures})
    assert _pdf_source(figures / 'first.pdf') == _pdf_source(figures / 'second.pdf') == '../code/make.py:13'
    assert _pdf_source(figures / 'first.pdf', 'created') == '../code/make.py:2'
    assert _pdf_source(figures / 'second.pdf', 'created') == '../code/make.py:7'
    head = (figures / 'first.digest.txt').read_text().splitlines()[:4]
    assert head == ['figure: first', 'source: ../code/make.py:13', 'created: ../code/make.py:2',
                    'file: first.pdf, 5.9 x 2.006 in']


def test_moving_the_code_that_created_a_figure_rewrites_nothing(tmp_path):
    """The creation's line number is kept off the figure and out of the
    comparison, so code moved above it leaves the PDF and the companion as
    they are; the companion keeps the line it recorded."""
    ft.setup()
    script, figures = tmp_path / 'make.py', tmp_path / 'figures'
    figures.mkdir()
    script.write_text(_DRAW_IN_FUNCTIONS)
    runpy.run_path(str(script), init_globals={'ft': ft, 'plt': plt, 'out': figures})
    files = [figures / 'first.pdf', figures / 'first.digest.txt']
    before = [(f.stat().st_mtime_ns, f.read_bytes()) for f in files]
    script.write_text('\n\n' + _DRAW_IN_FUNCTIONS)
    runpy.run_path(str(script), init_globals={'ft': ft, 'plt': plt, 'out': figures})
    assert [(f.stat().st_mtime_ns, f.read_bytes()) for f in files] == before
    assert _pdf_source(figures / 'first.pdf', 'created') == '../make.py:2'


def test_a_figure_created_without_the_hook_has_no_creation_line(tmp_path):
    ft.setup()
    with matplotlib.rc_context({'figure.hooks': []}):
        fig = plt.figure()
    fig.add_subplot().plot([1, 2], [1, 2])
    ft.save(fig, tmp_path / 'fig', targets=('paper',))
    plt.close(fig)
    assert _pdf_source(tmp_path / 'fig.pdf') is not None
    assert _pdf_source(tmp_path / 'fig.pdf', 'created') is None


def test_setup_adds_its_hooks_once_and_style_takes_them_away():
    with matplotlib.rc_context({'figure.hooks': ['some.module:hook']}):
        ft.setup()
        ft.setup(digest=False)
        ft.setup()
        assert matplotlib.rcParams['figure.hooks'] == [
            'some.module:hook', _style._CREATION_HOOK, _engine._STYLE_HOOK]
        matplotlib.rcParams['figure.hooks'] = ['some.module:hook']
        with ft.style(digest=False):
            assert _style._CREATION_HOOK in matplotlib.rcParams['figure.hooks']
        assert matplotlib.rcParams['figure.hooks'] == ['some.module:hook']


# A script marked into cells, and one of its cells as an editor sends it to a
# notebook kernel, the cell well below the top.
_DOCUMENT = '''\
"""Draw the figure."""

# %%
import figtools as ft

# %%
# the figure

ft.save(fig, out, targets=('paper',))
'''
_CELL = '''\
# the figure

ft.save(fig, out, targets=('paper',))
'''
_SAVE_LINE = _DOCUMENT.splitlines().index("ft.save(fig, out, targets=('paper',))") + 1


def _run_cell(monkeypatch, tmp_path, out, cell=_CELL):
    """Run `cell` as a notebook kernel runs one: compiled under the name of
    a temporary file that does not exist, its source registered in
    linecache with no modification time, as IPython registers it."""
    name = str(tmp_path / 'ipykernel_1' / '2674709693.py')
    monkeypatch.setitem(linecache.cache, name,
                        (len(cell), None, cell.splitlines(keepends=True), name))
    fig = _labelled_figure()
    exec(compile(cell, name, 'exec'), {'ft': ft, 'fig': fig, 'out': out})
    plt.close(fig)


@pytest.fixture
def project(tmp_path):
    """A project holding `code/doc.py` and an empty `figures/`."""
    (tmp_path / 'code').mkdir()
    (tmp_path / 'figures').mkdir()
    (tmp_path / 'code' / 'doc.py').write_text(_DOCUMENT, encoding='utf-8')
    ft.setup()
    return tmp_path


def test_a_cell_is_placed_in_the_document_of_the_working_directory(project, monkeypatch):
    (project / 'code' / 'helpers.py').write_text('def f():\n    pass\n')
    monkeypatch.chdir(project / 'code')
    _run_cell(monkeypatch, project, project / 'figures' / 'fig')
    assert _pdf_source(project / 'figures' / 'fig.pdf') == f'../code/doc.py:{_SAVE_LINE}'


def test_a_figure_created_in_a_cell_is_placed_in_its_document(project, monkeypatch):
    """The hook notes the cell and its line, and `save` places them in the
    document as it places its own call."""
    cell = 'fig, ax = plt.subplots()\nax.plot([1, 2], [1, 2])\nft.save(fig, out, targets=("paper",))\n'
    (project / 'code' / 'doc.py').write_text(_DOCUMENT + '\n# %%\n' + cell, encoding='utf-8')
    line = (_DOCUMENT + '\n# %%\n').count('\n') + 1
    monkeypatch.chdir(project / 'code')
    name = str(project / 'ipykernel_1' / '1234.py')
    monkeypatch.setitem(linecache.cache, name, (len(cell), None, cell.splitlines(keepends=True), name))
    exec(compile(cell, name, 'exec'), {'ft': ft, 'plt': plt, 'out': project / 'figures' / 'fig'})
    pdf = project / 'figures' / 'fig.pdf'
    assert _pdf_source(pdf, 'created') == f'../code/doc.py:{line}'
    assert _pdf_source(pdf) == f'../code/doc.py:{line + 2}'


@pytest.mark.parametrize('layout', ['in no document', 'in two documents',
                                    'twice in one document'])
def test_a_cell_placed_without_certainty_records_nothing(project, monkeypatch, layout):
    code = project / 'code'
    doc = code / 'doc.py'
    if layout == 'in no document':
        doc.write_text(_DOCUMENT.replace('# the figure', '# a figure'), encoding='utf-8')
    elif layout == 'in two documents':
        (code / 'copy.qmd').write_text(f'```{{python}}\n{_CELL}```\n', encoding='utf-8')
    else:
        doc.write_text(_DOCUMENT + '\n# %%\n' + _CELL, encoding='utf-8')
    monkeypatch.chdir(code)
    _run_cell(monkeypatch, project, project / 'figures' / 'fig')
    pdf = project / 'figures' / 'fig.pdf'
    assert _pdf_source(pdf) is None
    assert _fingerprint._stored_key(pdf) is not None   # written, with its fingerprint


def _matplotlib_linear_scale():
    """Put matplotlib's own linear scale back, as a process that never ran
    `setup` has it. From matplotlib 3.11 registering it warns that its
    constructor takes the axis, which is matplotlib's business, not the
    test's."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PendingDeprecationWarning)
        matplotlib.scale.register_scale(matplotlib.scale.LinearScale)


def test_style_undoes_the_rcparams_and_the_scale_on_leaving():
    """Inside the block the style holds; after it, matplotlib is as it was,
    its own linear scale included, so other plotting in the process is
    untouched."""
    matplotlib.rcdefaults()
    _matplotlib_linear_scale()
    before = dict(plt.rcParams)
    try:
        with ft.style(base=14):
            assert plt.rcParams['axes.labelsize'] == 14
            fig, ax = plt.subplots()
            assert isinstance(ax.xaxis.get_major_locator(),
                              _style._WholeNumberLocator)
            plt.close(fig)
        assert dict(plt.rcParams) == before
        fig, ax = plt.subplots()
        assert not isinstance(ax.xaxis.get_major_locator(),
                              _style._WholeNumberLocator)
        plt.close(fig)
        # After `setup`, the block leaves the figtools scale in place.
        ft.setup()
        with ft.style():
            pass
        fig, ax = plt.subplots()
        assert isinstance(ax.xaxis.get_major_locator(), _style._WholeNumberLocator)
        plt.close(fig)
    finally:
        ft.setup()


def test_style_puts_back_the_digest_choice_as_it_found_it():
    """After the block, `save` follows the choice made before it."""
    try:
        ft.setup(digest=False)
        with ft.style():
            assert not _style._digest_on
        with ft.style(digest=True):
            assert _style._digest_on
            with ft.style(base=14):
                assert _style._digest_on
        assert not _style._digest_on
        ft.setup(digest=True)
        with ft.style(digest=False):
            ft.setup()   # which keeps the block's choice, in the block alone
            assert not _style._digest_on
        assert _style._digest_on
    finally:
        ft.setup(digest=True)


# A notebook kernel's shell with the inline backend named and not started, as
# before a notebook's first figure. In an interpreter of its own, since the
# backend is the process's.
_NOTEBOOK = '''
import sys
import matplotlib
from IPython.core.interactiveshell import InteractiveShell
from traitlets.config import Config
ip = InteractiveShell.instance(config=Config(InlineBackend={'rc': {'font.size': 20.0}}))
ip.kernel = object()
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import figtools as ft
assert 'matplotlib_inline.backend_inline' not in sys.modules   # still to start
'''


def _in_a_notebook(code):
    env = os.environ | {'MPLBACKEND': 'module://matplotlib_inline.backend_inline'}
    run = subprocess.run([sys.executable, '-c', _NOTEBOOK + textwrap.dedent(code)],
                         env=env, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr


def test_in_a_notebook_the_style_has_the_last_word_over_the_kernel():
    """The inline backend applies its own rc settings when it starts, which
    is at the first figure unless `setup` starts it before the style."""
    _in_a_notebook('''
        ft.setup()
        plt.subplots()
        assert plt.rcParams['font.size'] == ft.BASE_SIZE
        ''')


def test_a_notebook_whose_first_figure_is_in_a_style_block_shows_later_ones():
    """The inline backend shows figures only in interactive mode, which it
    switches on when it starts. Started inside the block, the mode would be
    switched off again on leaving it."""
    _in_a_notebook('''
        with ft.style():
            plt.subplots()
        assert matplotlib.is_interactive()
        ''')


def test_a_figure_a_notebook_has_shown_keeps_out_what_is_added_with_the_digest_off(tmp_path):
    """The inline backend closes each cell's figures once it has shown them,
    and pyplot no longer knows the one a later cell draws on."""
    _in_a_notebook(f'''
        import io, contextlib
        def cell(code):
            with contextlib.redirect_stdout(io.StringIO()):   # the figure's own text
                ip.run_cell(textwrap.dedent(code)).raise_error()
        import textwrap
        cell("""
            import matplotlib.pyplot as plt, figtools as ft
            ft.setup()
            shown, ax = plt.subplots(); ax.plot([1, 2, 3], [1, 2, 3])
            left, also = plt.subplots(); also.plot([1, 2, 3], [1, 2, 3])
            plt.show()
            """)
        cell("""
            assert plt.get_fignums() == []
            with ft.style(digest=False):
                ax.scatter([1, 2, 3], [77, 1, 2])
            """)
        cell("""
            ft.save(shown, {(tmp_path / 'shown').as_posix()!r})
            ft.save(left, {(tmp_path / 'left').as_posix()!r})
            """)
        ''')
    texts = [_without_lines(tmp_path / f'{name}.digest.txt') for name in ('shown', 'left')]
    assert ['digest: off' in text for text in texts] == [True, False]
    assert '77' not in texts[0]


def test_a_notebook_that_runs_setup_again_keeps_the_digest_off(tmp_path):
    """Turned off in one cell, it stays off in every later one whose `setup()`
    says nothing of it, and the figure drawn then stays without its values
    once it is on again."""
    _in_a_notebook(f'''
        import io, contextlib
        def cell(code):
            with contextlib.redirect_stdout(io.StringIO()):   # the figure's own text
                ip.run_cell(textwrap.dedent(code)).raise_error()
        import textwrap
        cell("""
            import matplotlib.pyplot as plt, figtools as ft
            def draw(name, save=True):
                fig, ax = plt.subplots(); ax.plot([1, 2, 3], [77, 1, 2])
                if save: ft.save(fig, {tmp_path.as_posix()!r} + '/' + name, targets=('paper',))
                return fig
            ft.setup(digest=False)
            first = draw('first', save=False)
            """)
        cell("""
            ft.setup()
            draw('second')
            """)
        cell("""
            ft.setup(base=13)
            ft.save(first, {(tmp_path / 'first').as_posix()!r}, targets=('paper',))
            """)
        cell("""
            ft.setup(digest=True)
            draw('asked')
            ft.save(first, {(tmp_path / 'first again').as_posix()!r}, targets=('paper',))
            """)
        ''')
    texts = {name: _without_lines(tmp_path / f'{name}.digest.txt')
             for name in ('first', 'second', 'asked', 'first again')}
    assert [name for name, text in texts.items() if '77' in text] == ['asked']


def test_setup_leaves_how_a_notebook_displays_figures_alone():
    _in_a_notebook('''
        import matplotlib_inline.backend_inline   # starts the backend
        def shown():
            fmts = ip.display_formatter.formatters
            return {m: f.for_type(Figure) for m, f in fmts.items()}
        before = shown()
        assert before['image/png'] is not None
        ft.setup()
        assert shown() == before
        ''')


def test_setup_leaves_terminal_ipython_with_its_own_backend(monkeypatch):
    """Its shell has no kernel; started there, the inline backend would keep
    `plt.show()` from opening a window."""
    from types import SimpleNamespace

    import IPython
    calls = []
    monkeypatch.setattr(IPython, 'get_ipython',
                        lambda: SimpleNamespace(enable_matplotlib=calls.append))
    monkeypatch.setattr(matplotlib, 'get_backend', lambda *a, **k: None)
    ft.setup()
    assert calls == []


def test_leaving_style_puts_matplotlib_scale_back_without_a_warning():
    """Putting back matplotlib's own linear scale makes matplotlib 3.11 warn
    that its constructor takes the axis; under `-W error` that warning
    would crash the exit and leave the digest choice as the block set it.
    New axes still get matplotlib's scale afterwards."""
    try:
        # A process that never ran `setup`: matplotlib's scale, digest on.
        ft.setup()
        _matplotlib_linear_scale()
        with warnings.catch_warnings():
            warnings.simplefilter('error', PendingDeprecationWarning)
            with ft.style(digest=False):
                assert not _style._digest_on
        assert _style._digest_on
        assert (matplotlib.scale._scale_mapping['linear']
                is matplotlib.scale.LinearScale)
        fig, ax = plt.subplots()
        assert not isinstance(ax.xaxis.get_major_locator(),
                              _style._WholeNumberLocator)
        plt.close(fig)
    finally:
        ft.setup()


def test_style_puts_back_the_digest_before_the_scale(monkeypatch):
    """Should putting the scale back fail, the digest choice is already
    restored, so `save` does not keep following the block's choice."""
    def broken(scale):
        raise RuntimeError('register_scale failed')

    try:
        ft.setup(digest=False)
        with (pytest.raises(RuntimeError, match='register_scale failed'),
              ft.style(digest=True)):
            monkeypatch.setattr(matplotlib.scale, 'register_scale', broken)
        assert not _style._digest_on
    finally:
        monkeypatch.undo()
        ft.setup(digest=True)


# --- naming an area in place ------------------------------------------------------

def _route_map(boundary=(4.0, 7.0)):
    """A region map of three routes over x in [0, 10] and y in [0, 5], split
    where x passes `boundary`, with its boundaries drawn as contour lines."""
    x, y = np.linspace(0, 10, 81), np.linspace(0, 5, 41)
    gx = np.meshgrid(x, y)[0]
    route = np.where(gx > boundary[1], 2.0, np.where(gx > boundary[0], 1.0, 0.0))
    fig, ax = plt.subplots()
    cs = ax.contourf(x, y, route, levels=[-0.5, 0.5, 1.5, 2.5],
                     colors=['#0077bb', '#cc3311', '#009988'], alpha=0.25)
    ax.contour(x, y, route, levels=[0.5, 1.5], colors='0.35', linewidths=0.8)
    return fig, ax, cs


def _text_box(text, fig):
    """A text's drawn extent, in pixels."""
    return matplotlib.text.Text.get_window_extent(text, fig.canvas.get_renderer())


def test_label_area_names_each_layer_of_a_contour_map_inside_it():
    ft.setup()
    fig, ax, cs = _route_map()
    names = {0: 'search', 1: 'suspend', 2: 'program'}
    texts = {v: ft.label_area(ax, cs, name, value=v)[0] for v, name in names.items()}
    fig.canvas.draw()   # an annotation moves its text when drawn
    edges = {0: (0, 4), 1: (4, 7), 2: (7, 10)}
    for v, t in texts.items():
        box = ax.transData.inverted().transform(_text_box(t, fig).get_points())
        assert edges[v][0] < box[0, 0] and box[1, 0] < edges[v][1], (names[v], box)
    assert ft.collisions(fig) == []
    p = digest.describe(fig)['panels'][0]
    regions = [s for s in p['series'] if s['kind'] == 'region']
    assert [(s['label'], s['named_by']) for s in regions] == [
        ('search', 'label'), ('suspend', 'label'), ('program', 'label')]
    assert 'points' not in p   # the names are not loose labelled points
    text = digest.companion('fig', None, [('fig.pdf', 5.9, 4.4)], digest.describe(fig))
    assert 'series 2: suspend (region, levels 0.5 to 1.5, named in place, #cc3311)' in text
    plt.close(fig)


def test_label_area_names_a_band_and_keeps_clear_of_a_line_through_it():
    """The band between two curves is named inside it, away from a third
    line drawn across its middle, and the band's series takes the name."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.linspace(0, 10, 50)
    ax.plot(x, np.full_like(x, 1.0), color='0.3')
    ax.plot(x, np.full_like(x, 4.0), color='0.3')
    ax.plot(x, 2.5 + 0 * x, color='#0077bb')   # through the band's middle
    (shade,) = ft.band(ax, x, np.full_like(x, 1.0), np.full_like(x, 4.0), color='#cc3311')
    (name,) = ft.label_area(ax, [shade], 'gap')
    fig.canvas.draw()
    (_, y0), (_, y1) = ax.transData.inverted().transform(_text_box(name, fig).get_points())
    assert 1 < y0 < y1 < 4 and (y1 < 2.5 or y0 > 2.5)   # inside the band, off the line
    assert ft.collisions(fig) == []
    band = next(s for s in digest.describe(fig)['panels'][0]['series'] if s['kind'] == 'band')
    assert band['label'] == 'gap' and band['named_by'] == 'label'
    assert name.get_color() == ft.GREY['text']
    plt.close(fig)


def test_label_area_wraps_a_name_too_wide_for_its_area():
    ft.setup()
    fig, ax, cs = _route_map(boundary=(4.0, 6.0))   # a tall, narrow middle layer
    (name,) = ft.label_area(ax, cs, 'suspends the benefit', value=1)
    fig.canvas.draw()
    whole = matplotlib.text.Text(text='suspends the benefit', fontsize=name.get_fontsize())
    whole.set_figure(fig)
    layer = ax.transData.transform([(4.0, 0), (6.0, 0)])
    assert _text_box(whole, fig).width > layer[1, 0] - layer[0, 0]   # whole, it cannot fit
    assert name.get_text().count('\n') == 1
    assert ft.collisions(fig) == []
    plt.close(fig)


@pytest.mark.parametrize('name, ways', [
    ('real wage growth', ['real wage growth', 'real wage\ngrowth', 'real\nwage\ngrowth']),
    ('labour market institutions', ['labour market institutions', 'labour market\ninstitutions',
                                    'labour\nmarket\ninstitutions']),
    ('men and deindustrialization', ['men and deindustrialization', 'men and\ndeindustrialization']),
    ('North West', ['North West', 'North\nWest']),
    ('wages', ['wages']), ('wages of\nmen and women', ['wages of\nmen and women']),
    ('growth in $y_t$ since', ['growth in $y_t$ since'])],
    ids=['three words', 'long ones', 'no narrower on three', 'two words', 'one', 'broken by hand', 'math'])
def test_a_name_is_set_whole_then_on_two_lines_then_on_three(name, ways):
    """Of three words or more, only the cut in three was tried."""
    ft.setup()
    fig, ax = plt.subplots()
    fig.canvas.draw()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        warnings.filterwarnings('ignore', message='.*deprecated')   # older matplotlibs' use of pyparsing
        found = _measure._wordings(fig.canvas.get_renderer(), ax.text(0, 0, ''), name)
    assert [text for text, _, _ in found] == ways
    assert all(a[1] > b[1] and a[2] < b[2] for a, b in pairwise(found))   # narrower, and taller
    plt.close(fig)


def test_a_name_of_three_words_takes_two_lines_where_they_fit():
    ft.setup()
    fig, ax, cs = _route_map(boundary=(3.5, 6.5))
    (name,) = ft.label_area(ax, cs, 'labour market institutions', value=1)
    assert ft.collisions(fig) == []
    assert name.get_text() == 'labour market\ninstitutions' and not name.arrow_patch.get_visible()
    plt.close(fig)


@pytest.mark.parametrize('rule', [
    lambda ax: ft.refline(ax, 0), lambda ax: ft.refline(ax, 0, 'no effect'), lambda ax: ft.refline(ax, 2010, axis='x'),
    lambda ax: ax.vlines([2010], 0, 1, transform=ax.get_xaxis_transform())],
    ids=['level', 'named', 'upright', 'strokes'])
@pytest.mark.parametrize('invert', [False, True])
def test_an_areas_name_stands_beside_a_rule_where_it_has_as_much_room(rule, invert):
    """A band around zero had its name struck through by the zero rule."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    x = np.arange(2000, 2021)
    area = ax.fill_between(x, 0 * x - 0.5, 0 * x + 0.5, color='0.9', lw=0)
    ax.set_ylim(-1, 1)
    if invert:
        ax.invert_yaxis()
    rule(ax)
    (name,) = ft.label_area(ax, area, 'interval under the null')
    for _ in range(2):
        assert ft.collisions(fig) == []
        assert not name.arrow_patch.get_visible()
        panel = _measure._Panel(ax, fig.canvas.get_renderer())
        around = _measure._pad_box(panel.box(name), 0.004)
        assert panel.rules and not any(_measure._crosses(around, r) for r in panel.rules)
    plt.close(fig)


def test_of_two_sides_of_a_rule_alike_a_name_keeps_to_one():
    """Else the last digits of the layout decide, and the name changes sides
    from one draw to the next."""
    from matplotlib.path import Path as Outline
    for rule, lean in (([(150, 0), (150, 200)], (0.1, 0)), ([(0, 100), (300, 100)], (0, 0.1))):
        places = []
        for off in (-1e-6, 0, 1e-6):
            area = np.array([(20, 40), (280, 40), (280, 160), (20, 160), (20, 40)], float)
            area[[0, 3, 4], 0] += off
            area[[0, 1, 4], 1] += off
            grid = np.zeros((261, 361), bool)
            for path in (area, np.array(rule, float)):
                _measure._mark_points(grid, _measure._densify(path, 0.5), -30, -30)
            places.append(_label_area._roomiest(60.0, 10.0, [Outline(area, closed=True)],
                                                (_measure._counts(grid), -30, -30),
                                                matplotlib.transforms.Bbox([(0, 0), (300, 200)]), lean=lean))
        assert places[0] == pytest.approx(places[1], abs=1e-3) and places[2] == pytest.approx(places[1], abs=1e-3)
        assert places[1][1] > 180 if lean[0] else places[1][2] > 105   # to the right, or above


def test_a_rule_moves_an_areas_name_only_out_of_its_way():
    """In a band too thin for the name beside the rule, it is named across
    it; and a rule elsewhere in the area leaves the name where it was."""
    def place(half, *rules):
        ft.setup()
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        x = np.arange(2000, 2021)
        area = ax.fill_between(x, 0 * x - half, 0 * x + half, color='0.9', lw=0)
        ax.set_ylim(-1, 1)
        for y in rules:
            ft.refline(ax, y)
        (name,) = ft.label_area(ax, area, 'interval')
        assert ft.collisions(fig) == []
        out = (*_measure._to_axes(ax, [name.get_position()])[0], name.arrow_patch.get_visible())
        plt.close(fig)
        return out

    assert place(0.1, 0) == place(0.1)
    assert place(0.5, 0.2, -0.3, 0.8) == place(0.5)
    assert place(0.5, 0) != place(0.5)


def test_a_band_too_thin_for_its_name_gets_a_callout():
    """A name that fits nowhere inside goes outside, clear of the band,
    with a leader to a point inside it."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.linspace(0, 10, 50)
    ax.plot(x, x, color='#0077bb')
    (shade,) = ft.band(ax, x, x - 0.05, x + 0.05)
    (name,) = ft.label_area(ax, shade, 'a name too long for this thin band')
    fig.canvas.draw()
    assert name.arrow_patch.get_visible()
    ax_, ay = name.xy
    assert abs(ay - ax_) < 0.05   # the leader ends inside the band
    assert ft.collisions(fig) == []
    assert not shade.get_paths()[0].contains_point(name.xyann)
    plt.close(fig)


def test_thin_areas_a_coarse_grid_misses_still_get_their_callout():
    """A thin ring and a thin curved band slip between the coarse candidate
    centres; their names are still placed, with the leader ending inside,
    and the ring's hole counts as outside it."""
    ft.setup()
    gx, gy = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201))
    ring = np.where(np.abs(np.hypot(gx, gy) - 0.6) < 0.015, 1.0, 0.0)
    fig, ax = plt.subplots()
    cs = ax.contourf(gx, gy, ring, levels=[-0.5, 0.5, 1.5], colors=['white', '#0077bb'])
    (name,) = ft.label_area(ax, cs, 'thin ring', value=1)
    fig.canvas.draw()
    assert name.arrow_patch.get_visible()
    assert abs(float(np.hypot(*name.xy)) - 0.6) < 0.03   # the leader ends in the ring
    assert ft.collisions(fig) == []
    plt.close(fig)
    x = np.linspace(0, 10, 200)
    fig, ax = plt.subplots()
    (band,) = ft.band(ax, x, x ** 2 / 10 - 0.03, x ** 2 / 10 + 0.03, color='#cc3311')
    (name,) = ft.label_area(ax, band, 'thin curved band')
    fig.canvas.draw()
    assert name.arrow_patch.get_visible()
    assert abs(name.xy[1] - name.xy[0] ** 2 / 10) < 0.1
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_a_name_whose_area_is_out_of_view_is_reported():
    """With no pixel of its area in the panel, a name cannot be placed, and
    must not pass for one that was."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.linspace(0, 10, 50)
    ax.plot(x, x)
    (band,) = ft.band(ax, x, x - 1, x + 1)
    ax.set_xlim(20, 30)   # the band lies off to the left
    ft.label_area(ax, band, 'out of view')
    assert {kind for _, kind, _ in ft.collisions(fig)} >= {'label/area'}
    plt.close(fig)


def test_a_name_that_fits_nowhere_is_reported():
    """No allowance for crossing its own area's edge, as a value written on
    a bar has: a name too long for the whole panel, in one word that cannot
    be broken, is left for the check."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(3, 2))
    x = np.linspace(0, 10, 50)
    (shade,) = ft.band(ax, x, x * 0, x * 0 + 1, color='#0077bb')
    ax.set_ylim(0, 1)   # the band fills the panel: there is no outside
    ft.label_area(ax, shade, 'a-name-far-longer-than-the-panel-that-holds-this-band')
    assert ft.collisions(fig) != []
    plt.close(fig)


@pytest.mark.parametrize('call, error, message', [
    (lambda ax, cs, lines, band: ft.label_area(ax, lines, 'x', value=1), TypeError, 'enclose no area'),
    (lambda ax, cs, lines, band: ft.label_area(ax, cs, 'x'), ValueError, 'pass value='),
    (lambda ax, cs, lines, band: ft.label_area(ax, cs, 'x', value=0.5), ValueError, 'lies on a contour level'),
    (lambda ax, cs, lines, band: ft.label_area(ax, cs, 'x', value=9), ValueError, 'lies in no layer'),
    (lambda ax, cs, lines, band: ft.label_area(ax, band, 'x', value=1), ValueError, 'a band has none'),
    (lambda ax, cs, lines, band: ft.label_area(ax, ax.lines[0], 'x'), TypeError, 'not Line2D'),
    (lambda ax, cs, lines, band: ft.label_area(plt.figure().add_subplot(), band, 'x'),
     ValueError, 'another axes'),
])
def test_label_area_refuses_what_is_not_an_area(call, error, message):
    ft.setup()
    fig, ax, cs = _route_map()
    lines = next(c for c in ax.collections if isinstance(c, matplotlib.contour.ContourSet)
                 and not c.filled)
    ax.plot([0, 10], [1, 1])
    (band,) = ft.band(ax, [0, 10], [0.5, 0.5], [1.5, 1.5])
    with pytest.raises(error, match=message):
        call(ax, cs, lines, band)
    plt.close('all')


def test_save_writes_a_named_map_at_every_size_and_leaves_it_current(tmp_path):
    """The names re-solve at each size `save` writes, the figure comes back
    as the document left it, its fingerprint holds (the names' state
    pickles), and a second identical figure leaves both PDFs as they are."""
    ft.setup()

    def draw():
        # pyplot's figure number is part of the figure, and so of its
        # fingerprint: each map is drawn as the first figure open, as a
        # document's first figure is on every run.
        plt.close('all')
        fig, ax, cs = _route_map(boundary=(4.0, 6.0))
        for value, name in ((0, 'search'), (1, 'suspends the benefit'), (2, 'program')):
            ft.label_area(ax, cs, name, value=value)
        return fig

    fig = draw()
    fig.canvas.draw()
    on_screen = [t.get_text() for t in fig.axes[0].texts]
    assert _fingerprint._figure_fingerprint(fig) is not None
    paths = ft.save(fig, tmp_path / 'map')
    assert [p.name for p in paths] == ['map.pdf', 'map_slides.pdf']
    fig.canvas.draw()
    assert [t.get_text() for t in fig.axes[0].texts] == on_screen
    plt.close(fig)
    before = {p: p.stat().st_mtime_ns for p in paths}
    again = draw()
    again.canvas.draw()   # as the first was, so the two are drawn alike
    ft.save(again, tmp_path / 'map')
    plt.close(again)
    assert {p: p.stat().st_mtime_ns for p in paths} == before


def test_the_files_save_writes_show_the_names_where_the_check_put_them(tmp_path, monkeypatch):
    """Each renderer lays a figure out by its own measure of the text, so a
    name re-solved for the PDF or the PNG could land elsewhere than in the
    figure the check passed; while `save` writes, the names hold still."""
    ft.setup()
    fig, ax, cs = _route_map(boundary=(4.0, 6.0))
    for value, name in ((0, 'search'), (1, 'suspends the benefit'), (2, 'program')):
        ft.label_area(ax, cs, name, value=value)
    def state(f):
        return [(t.get_text(), tuple(np.round(t.xyann, 9)), t.arrow_patch.get_visible())
                for t in f.axes[0].texts]

    seen = []   # (drawn for a file, the names before, the names after)
    draw = matplotlib.figure.Figure.draw

    def spy(self, renderer):
        before = state(self)
        drawn = draw(self, renderer)
        seen.append((self in _engine._writing, before, state(self)))
        return drawn

    monkeypatch.setattr(matplotlib.figure.Figure, 'draw', spy)
    ft.save(fig, tmp_path / 'map', targets=('paper',), widths={'paper': 6.4}, png=150)
    files = [(before, after) for writing, before, after in seen if writing]
    assert len(files) >= 2   # the PNG's draws and the PDF's
    checked = files[0][0]    # as the check's draw left them
    assert all(before == after == checked for before, after in files)
    plt.close(fig)


def test_collisions_sees_contour_lines_and_holds_area_names_to_their_layer():
    """Up to 0.11 a contour set was invisible to the check, so a label across
    a drawn boundary passed. Contour lines are now lines to every label;
    the layers of a filled map are shapes to an area's name alone."""
    ft.setup()
    fig, ax, _ = _route_map()
    ax.text(4.0, 2.5, 'straddles the boundary', ha='center', va='center')
    assert {kind for _, kind, _ in ft.collisions(fig)} == {'label/line'}
    plt.close(fig)
    fig, ax = plt.subplots()   # the same map without its boundary lines
    x, y = np.linspace(0, 10, 81), np.linspace(0, 5, 41)
    route = np.where(np.meshgrid(x, y)[0] > 4.0, 1.0, 0.0)
    cs = ax.contourf(x, y, route, levels=[-0.5, 0.5, 1.5], alpha=0.25)
    (name,) = ft.label_area(ax, cs, 'search', value=0)
    fig.canvas.draw()
    assert ft.collisions(fig) == []
    # Moved across the layer's edge, with its placement stopped, which
    # would otherwise move it back on the check's draw.
    fig._figtools_jobs.clear()
    name.xyann = name.xy = (4.0, 2.5)
    assert {kind for _, kind, _ in ft.collisions(fig)} == {'label/shape'}
    plt.close(fig)


def test_a_continuous_contour_surface_is_a_field_to_other_labels():
    """On a surface of many levels, layer edges run everywhere: a key, a
    named rule and the numbers on contour lines sit across them, as they
    sit on heatmap cells, and the figure passes, as it did up to 0.11."""
    ft.setup()
    x, y = np.linspace(0, 10, 101), np.linspace(0, 6, 61)
    gx, gy = np.meshgrid(x, y)
    z = np.sin(gx / 2) * np.cos(gy / 1.5) + 0.1 * gx
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    ax.contourf(x, y, z, levels=12, cmap='Blues', alpha=0.8)
    # matplotlib places the contour lines' numbers itself, and where they
    # fall changes between its versions, so no series is drawn across the
    # surface for one to land on, and three lines leave the key a corner.
    ax.clabel(ax.contour(x, y, z, levels=3, colors='0.35', linewidths=0.6), fontsize=8)
    ft.refline(ax, 5, 'upper bound')
    ft.key(ax, [('a series', ft.PALETTE[1])])
    assert ft.collisions(fig) == []
    plt.close(fig)


# --- naming lines inside the panel --------------------------------------------------

def _white(name, line, half=True):
    """The white between a drawn name and a line, in points, worked out from
    the letters' outlines and the line's own points rather than from the
    placement's grids: from each point's width of the letters, the distance
    to the line's edge, averaged over the nearer half; the least with
    `half=False`."""
    fig, ax = name.get_figure(), name.axes
    points = 72 / fig.dpi
    x, y = name.get_transform().transform(name.get_position()) * points
    path = matplotlib.textpath.TextPath((0, 0), name.get_text(), prop=name.get_fontproperties())
    width = matplotlib.textpath.text_to_path.get_text_width_height_descent(
        name.get_text(), name.get_fontproperties(), False)[0]
    large = matplotlib.transforms.Affine2D().scale(50)   # curves are cut to the pixel
    ink = np.vstack([_measure._densify(r / 50, 0.2) for r in path.to_polygons(large)]) + (x - width / 2, y)
    drawn = _measure._densify(ax.transData.transform(line.get_xydata()) * points, 0.2)
    gap = np.sqrt(((ink[:, None] - drawn[None]) ** 2).sum(axis=2)).min(axis=1) - line.get_linewidth() / 2
    column = np.floor(ink[:, 0]).astype(int)
    columns = np.sort([gap[column == c].min() for c in np.unique(column)])
    return float(columns[:(len(columns) + 1) // 2].mean() if half else columns[0])


def _lines(size=(5.9, 3.2), **named):
    """A figure of the series given by name, over 2000 to 2024."""
    ft.setup()
    fig, ax = plt.subplots(figsize=size)
    x = np.arange(2000, 2025)
    for label, y in named.items():
        ax.plot(x, np.broadcast_to(y, x.shape), label=label)
    return fig, ax, x


YEAR = np.arange(25.0)


def test_names_sit_at_one_distance_from_level_and_sloping_lines():
    """The complaint the function answers: at one offset, a name over a
    level line looks much nearer than one touching a steep line at a corner.
    The distances are measured here anew, and names with and without letters
    below the baseline are among them."""
    fig, ax, _ = _lines(Level=30, Gap=22, Rising=YEAR * 0.9, Falling=52 - YEAR * 0.8)
    names = ft.label_lines_inside(ax)
    assert ft.collisions(fig) == []
    gaps = [_white(t, ln) for t, ln in zip(names, ax.lines)]
    assert max(gaps) - min(gaps) < 0.8, gaps
    assert all(5.8 < g < 7.5 for g in gaps), gaps   # 0.6 of the text size is 6.3
    plt.close(fig)


@pytest.mark.parametrize('kink', [0, 0.5, 1, 2])
def test_no_letter_comes_near_enough_its_line_to_seem_to_touch(kink):
    """The common distance is an average, which a corner of a name on a
    slope, or a kink in the line under one letter, can undercut: beside it,
    no letter comes nearer than 0.4 of the text size. The kinks come every
    third year, closer than any name is wide, so no place is free of them."""
    bump = kink * (YEAR % 3 == 0)
    fig, ax, _ = _lines(Unemployment=10 + bump, Inactivity=30 - bump,
                        Rising=34 + YEAR * 1.3 + bump, Falling=100 - YEAR * 1.5)
    names = ft.label_lines_inside(ax)
    assert ft.collisions(fig) == []
    for t, ln in zip(names, ax.lines):
        assert _white(t, ln, half=False) > 0.4 * t.get_fontsize() - 0.15, t.get_text()
    plt.close(fig)


def _past(name):
    """The white past a drawn name, to the nearer of the panel's top and
    bottom, in points."""
    fig, ax = name.get_figure(), name.axes
    box, panel = _measure._box(name, fig.canvas.get_renderer(), ax.transAxes.inverted()), ax.get_window_extent()
    return min(box.y0, 1 - box.y1) * panel.height * 72 / fig.dpi


def test_a_name_is_not_squeezed_between_its_line_and_the_axis():
    """Most of the line runs so low that a name under it stands against the
    axis and its tick labels; further along, it leaves the name as near it
    and with room to spare."""
    fig, ax, _ = _lines(size=(5.9, 2.9), Investment=np.where(YEAR < 19, 2.2, 12))
    ax.set_ylim(0, 25)
    (name,) = ft.label_lines_inside(ax, at={'Investment': 'below'})
    assert ft.collisions(fig) == []
    assert _past(name) > 20
    assert 5.8 < _white(name, ax.lines[0]) < 7.5
    plt.close(fig)


def test_a_little_less_room_does_not_cost_a_name_a_good_place():
    """These names stand at the lines' ends, a point or two short of the room
    past them that would be ideal, and nowhere else would they stand as near
    their lines: they keep the place."""
    fig, ax, _ = _lines(Exports=10 + YEAR * 0.8, Imports=30 - YEAR * 0.8)
    for t in ft.label_lines_inside(ax):
        fig.canvas.draw()
        assert t.get_position()[0] > 0.8
        assert _past(t) > 3
    plt.close(fig)


def test_the_room_a_name_asks_for_leaves_white_past_it():
    """Where the limits make room, a name does not end up against the axis."""
    fig, ax, _ = _lines(size=(5.9, 2.2), top=1.0, under=0.94, above=0.06, bottom=0.0)
    top, *_, bottom = ft.label_lines_inside(ax)
    assert ft.collisions(fig) == []
    for name, line in ((top, ax.lines[0]), (bottom, ax.lines[-1])):
        assert _past(name) > 0.8 * _white(name, line)
    plt.close(fig)


def test_a_line_end_pointing_at_the_middle_of_a_letter_is_kept_off_it():
    """A name put by hand just past its line's end, level with it, would have
    the tip between its first letter's foot and head: near, though far from
    both. It moves up or down until the letter is clear."""
    ft.setup()
    fig = plt.figure(figsize=(6, 3), layout='none')
    ax = fig.add_axes([0, 0, 1, 1])   # 432 points across, 43.2 to a unit
    ax.axis('off')
    ax.plot([0, 4], [5, 5], label='Hill')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    font = matplotlib.font_manager.FontProperties(size=_style._text_size())
    width = matplotlib.textpath.TextPath((0, 0), 'Hill', prop=font).get_extents().width
    past = 4 + (3.5 + width / 2) / 43.2   # the first letter 3.5 points past the tip's middle
    (name,) = ft.label_lines_inside(ax, at={'Hill': past})
    assert ft.collisions(fig) == []
    assert _white(name, ax.lines[0], half=False) > 0.4 * name.get_fontsize() - 0.15
    plt.close(fig)


def test_where_every_place_is_steep_the_other_names_stand_back_too():
    """A name that cannot come near sets the distance of the rest, up to a
    limit: the name of a level line stands farther off beside a steep line's
    than alone, and never beyond the limit."""
    fig, ax, _ = _lines(Level=5)
    (alone,) = ft.label_lines_inside(ax)
    fig.canvas.draw()
    near = _white(alone, ax.lines[0])
    plt.close(fig)
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.2))
    ax.plot([0, 10], [5, 5], label='Level')
    ax.plot([4, 5], [6, 60], label='A long name for a steep line')
    level, steep = ft.label_lines_inside(ax)
    fig.canvas.draw()
    far = _white(level, ax.lines[0])
    assert near + 1.5 < far < level.get_fontsize() + 0.5
    assert _white(steep, ax.lines[1]) > far
    plt.close(fig)


def test_each_name_is_nearest_its_own_line_and_away_from_the_crossing():
    fig, ax, _ = _lines(Exports=10 + YEAR * 0.8, Imports=30 - YEAR * 0.8, Services=12 + YEAR * 0.1)
    names = ft.label_lines_inside(ax)
    assert ft.collisions(fig) == []
    for t, own in zip(names, ax.lines):
        assert t.get_color() == own.get_color()
        others = [_white(t, ln, half=False) for ln in ax.lines if ln is not own]
        assert min(others) >= 1.4 * _white(t, own, half=False), t.get_text()
    crossing = ax.transAxes.inverted().transform(ax.transData.transform((2012.5, 20)))
    for t in names[:2]:
        assert np.hypot(*(np.array(t.get_position()) - crossing)) > 0.15
    plt.close(fig)


def test_names_keep_clear_of_rules_spans_and_other_texts():
    """Tighter than `collisions`, which lets a label across a rule or a
    span's edge: a name in the plot has the whole line to choose from."""
    fig, ax, _ = _lines(Services=100 + YEAR, Farming=100 - YEAR * 0.7)
    names = ft.label_lines_inside(ax)   # before the furniture, which it still dodges
    ft.refline(ax, 104, '2000 level')
    ft.shade(ax, 2008, 2012, 'recession')
    ax.text(2008.5, 119, 'a note over the line')
    assert ft.collisions(fig) == []
    r = fig.canvas.get_renderer()
    boxes = [_measure._box(t, r, ax.transAxes.inverted()) for t in names]
    rule = ax.transAxes.inverted().transform(ax.transData.transform((2000, 104)))[1]
    edges = [ax.transAxes.inverted().transform(ax.transData.transform((x, 100)))[0] for x in (2008, 2012)]
    for b in boxes:
        assert 0 < b.x0 and b.x1 < 1 and 0 < b.y0 and b.y1 < 1
        assert not b.y0 < rule < b.y1
        assert not any(b.x0 < e < b.x1 for e in edges)
    plt.close(fig)


def test_no_rule_runs_between_a_name_and_its_line():
    """Above this line there is room only past the rule just over it, from
    where the name would seem to be the rule's."""
    fig, ax, _ = _lines(Coast=9.6, Capital=30)
    ft.refline(ax, 10)
    coast, _ = ft.label_lines_inside(ax)
    assert ft.collisions(fig) == []
    assert ax.transData.inverted().transform(ax.transAxes.transform(coast.get_position()))[1] < 9.6
    plt.close(fig)


def test_no_other_label_moves_for_a_name_inside():
    """The names give way to every other text, whichever helper is called
    first; were both to dodge, they would chase each other between draws."""
    def draw(first):
        fig, ax, x = _lines(North=YEAR * 0.5, South=10 - YEAR * 0.3)
        if first:
            ft.label_lines_inside(ax)
        (shade,) = ft.band(ax, x, YEAR * 0 + 13, YEAR * 0 + 20, color='0.5')
        texts = [ft.label_area(ax, shade, 'safe')[0], ft.refline(ax, 5, 'par')[1],
                 *ft.key(ax, [('North', ft.PALETTE[0])]), *ft.label_lines(ax, texts=['12', '3'])]
        assert ft.collisions(fig) == []
        inv = ax.transAxes.inverted()
        boxes = [_measure._box(t, fig.canvas.get_renderer(), inv).extents for t in texts]
        plt.close(fig)
        return np.array(boxes)

    np.testing.assert_allclose(draw(True), draw(False), atol=1e-3)


def test_the_ends_take_values_while_the_names_stand_inside():
    fig, ax, _ = _lines(North=YEAR * 0.5, South=10 - YEAR * 0.3)
    names = ft.label_lines_inside(ax)
    ends = ft.label_lines(ax, texts=['12.0', '2.8'])
    assert ft.collisions(fig) == []
    assert [t.get_text() for t in names] == ['North', 'South']
    assert [t.get_text() for t in ends] == ['12.0', '2.8']
    panel = digest.describe(fig)['panels'][0]
    assert [s['label'] for s in panel['series']] == ['North', 'South']
    assert 'points' not in panel and 'notes' not in panel   # the names are the series'
    plt.close(fig)
    # Naming each line in both places is refused, in either order.
    fig, ax, _ = _lines(North=YEAR)
    ft.label_lines_inside(ax)
    with pytest.raises(ValueError, match='named twice; pass texts='):
        ft.label_lines(ax)
    plt.close(fig)
    fig, ax, _ = _lines(North=YEAR)
    ft.label_lines(ax)
    with pytest.raises(ValueError, match='already names these lines'):
        ft.label_lines_inside(ax)
    plt.close(fig)


def _bundle(apart=0.4):
    """Five lines a few points apart: the middle ones leave a name no room."""
    return _lines(size=(4, 2.4), **{n: YEAR * 0.5 + i * apart for i, n in
                                    enumerate(['one', 'two', 'three', 'four', 'five'])})


def test_a_name_with_no_place_is_reported_and_never_silent(tmp_path):
    fig, ax, _ = _bundle()
    ft.label_lines_inside(ax)
    with pytest.warns(UserWarning) as caught:
        fig.canvas.draw()   # a figure only shown, never checked
    assert any(re.match(r"label_lines_inside: 'three' .*with at=", str(w.message)) for w in caught)
    with warnings.catch_warnings():
        warnings.simplefilter('error')   # the check and `save` report; they do not warn as well
        found = ft.collisions(fig)
        with pytest.raises(RuntimeError, match='label/place'):
            ft.save(fig, tmp_path / 'bundle', targets=('paper',), widths={'paper': 4})
    assert not list(tmp_path.glob('*.pdf'))
    lost = [what for _, kind, what in found if kind == 'label/place']
    assert any(what.startswith("'three' ") for what in lost)
    assert not any(what.startswith(("'one' ", "'five' ")) for what in lost)   # the outer two have room
    plt.close(fig)


def test_collisions_measures_a_name_inside_as_any_other_label():
    """Nothing about these names is taken on trust: moved over its own line,
    or out of the panel, with its placement stopped, a name is reported."""
    fig, ax, _ = _lines(North=YEAR, South=30 - YEAR)
    north, _ = ft.label_lines_inside(ax)
    assert ft.collisions(fig) == []
    fig._figtools_jobs.clear()
    on_line = ax.transAxes.inverted().transform(ax.transData.transform((2005, 5)))
    north.set_position(on_line)
    assert (0, 'label/line', "'North' over the 'North' line") in ft.collisions(fig)
    north.set_position((0.5, 1.02))
    assert 'label/outside' in {kind for _, kind, _ in ft.collisions(fig)}
    plt.close(fig)


def test_at_places_one_name_and_leaves_the_others_automatic():
    def centres(at=None):
        fig, ax, _ = _lines(North=20 + YEAR * 0.1, South=10 - YEAR * 0.1)
        names = ft.label_lines_inside(ax, at=at)
        assert ft.collisions(fig) == []
        out = [ax.transData.inverted().transform(ax.transAxes.transform(t.get_position())) for t in names]
        gap = _white(names[0], ax.lines[0])
        plt.close(fig)
        return out, gap

    (_, south), gap = centres()
    for at, side in (({'North': 2004}, None), ({'North': (2004, 'below')}, -1), ({'North': [2004, 'below']}, -1),
                     ({'North': (2004, 'above')}, 1), ({'North': 'below'}, -1)):
        (moved, other), by_hand = centres(at)
        if at['North'] != 'below':
            assert moved[0] == pytest.approx(2004, abs=0.05)
        if side:
            assert np.sign(moved[1] - (20 + (moved[0] - 2000) * 0.1)) == side
        assert by_hand == pytest.approx(gap, abs=0.6)   # still at the common distance
        np.testing.assert_allclose(other, south, atol=1e-6)


def test_at_overrules_judgement_but_not_the_check():
    """By hand a name may stand on a rule or by another line, where the
    automatic placement would not put it; over a line it is still reported."""
    fig, ax, _ = _lines(North=20, South=10)
    ft.refline(ax, 2010, axis='x')
    ft.label_lines_inside(ax, at={'North': 2010})
    assert ft.collisions(fig) == []
    plt.close(fig)
    fig, ax, _ = _bundle(apart=1.2)   # nowhere at that year is clear of the lines
    ft.label_lines_inside(ax, at={'three': 2012})
    assert (0, 'label/place', "'three' has no room at the place given for it") in ft.collisions(fig)
    plt.close(fig)


def test_at_reads_dates_and_categories():
    ft.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3))
    days = np.arange('2020-01', '2022-01', dtype='datetime64[M]')
    a.plot(days, np.exp(np.linspace(0, 5, 24)), label='Cases')
    a.set_yscale('log')
    a.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    b.plot(['20s', '30s', '40s', '50s'], [1, 2, 3, 3], label='Wages')
    (cases,) = ft.label_lines_inside(a, at={'Cases': np.datetime64('2020-09-01')})
    (wages,) = ft.label_lines_inside(b, at={'Wages': '40s'})
    fig.canvas.draw()
    x = a.transData.inverted().transform(a.transAxes.transform(cases.get_position()))[0]
    assert x == pytest.approx(matplotlib.dates.date2num(np.datetime64('2020-09-01')), abs=6)
    x = b.transData.inverted().transform(b.transAxes.transform(wages.get_position()))[0]
    assert x == pytest.approx(2, abs=0.03)
    assert ft.collisions(fig) == []
    plt.close(fig)


@pytest.mark.parametrize('kw, error, message', [
    ({'at': [2004]}, TypeError, 'at is a dict'),
    ({'at': {'West': 2004}}, ValueError, "'West', the label of 0 lines; the lines are"),
    ({'at': {'North': (2004, 'left')}}, ValueError, "'above' or 'below'"),
    ({'at': {'North': (2004, 'below', 3)}}, ValueError, "'above' or 'below'"),
    ({'at': {'North': [2004, 2008]}}, ValueError, "'above' or 'below'"),
    ({'at': {'North': []}}, ValueError, "'above' or 'below'"),
    ({'at': {'North': 'middle'}}, ValueError, 'is no position on the x-axis'),
    ({'at': {'North': np.array([2004, 2008])}}, ValueError, 'is no position on the x-axis'),
    ({'at': {'North': (np.nan, 'below')}}, ValueError, 'nan, the place of .North., is no position on the x-axis'),
    ({'texts': ['one']}, ValueError, '1 texts for 2 lines'),
    ({'texts': ['one', ' ']}, ValueError, 'a blank name'),
])
def test_label_lines_inside_refuses_what_it_cannot_place(kw, error, message):
    fig, ax, _ = _lines(North=1, South=2)
    with pytest.raises(error, match=message):
        ft.label_lines_inside(ax, **kw)
    assert not ax.texts   # refused before anything was drawn
    plt.close(fig)


def test_label_lines_inside_refuses_what_label_lines_does():
    fig, ax, x = _lines()
    with pytest.raises(ValueError, match='no labelled lines'):
        ft.label_lines_inside(ax)
    ax.plot(x, YEAR, color='#0077BB', label='a')
    ax.plot(x, YEAR + 9, color='#0077BB', label='b')
    with pytest.raises(ValueError, match=r"label_lines_inside: series 'a' and 'b' are drawn alike"):
        ft.label_lines_inside(ax)
    ax.lines[1].set_linestyle('--')
    ft.label_lines_inside(ax)
    with pytest.raises(ValueError, match='already labelled'):
        ft.label_lines_inside(ax)
    plt.close(fig)


def test_the_limits_make_room_only_while_they_autoscale():
    """Autoscale leaves 5% of the panel above the top line, less than a name
    needs, and lines close beneath may leave the top as the only place."""
    def draw(by_hand):
        fig, ax, _ = _lines(size=(5.9, 2.2), top=1.0, under=0.94, bottom=0.0)
        if by_hand:
            ax.set_ylim(-0.05, 1.05)
        (top, *_) = ft.label_lines_inside(ax)
        kinds = {kind for _, kind, _ in ft.collisions(fig)}
        return fig, ax, top, kinds

    fig, ax, top, kinds = draw(by_hand=False)
    assert not kinds
    assert ax.get_ylim()[1] > 1.06
    above = ax.transData.inverted().transform(ax.transAxes.transform(top.get_position()))[1]
    assert 1.0 < above < ax.get_ylim()[1]
    limits = ax.get_ylim()
    for _ in range(3):   # settled: another draw asks for no more
        fig.canvas.draw()
    assert ax.get_ylim() == limits
    plt.close(fig)
    fig, ax, top, kinds = draw(by_hand=True)
    assert ax.get_ylim() == (-0.05, 1.05)
    assert 'label/place' in kinds
    plt.close(fig)


def test_beside_a_line_with_a_band_the_distance_is_to_the_band():
    fig, ax, x = _lines(Wages=YEAR * 0 + 10)
    ax.plot(x, YEAR * 0 + 30, label='Hours')
    ft.band(ax, x, YEAR * 0 + 28.5, YEAR * 0 + 31.5)   # no room for a name within
    wages, hours = ft.label_lines_inside(ax, at={'Hours': 'below'})
    assert ft.collisions(fig) == []
    edge = matplotlib.lines.Line2D(x, YEAR * 0 + 28.5, lw=0)
    assert _white(hours, edge) == pytest.approx(_white(wages, ax.lines[0]), abs=0.4)
    plt.close(fig)


def test_lines_behind_the_named_ones_cost_no_measuring_each(monkeypatch):
    """A name keeps off all of them alike, so one distance to the nearest
    does; each measured apart, a hundred made every draw take two seconds.
    One with a band, which stands for the line, is measured with it."""
    plain, calls, places = _label_inside._distances, [], []
    monkeypatch.setattr(_label_inside, '_distances', lambda *a: calls.append(a) or plain(*a))
    for grey in (1, 40):
        fig, ax, x = _lines(North=30 + YEAR * 0.1, South=10 - YEAR * 0.1)
        for k in range(grey):
            ax.plot(x, 20 + np.sin(YEAR / 3) * (k + 1) / grey, color='0.8', lw=0.6)
        ax.plot(x, YEAR * 0 + 40, color='0.5')
        ax.fill_between(x, 38.5, 41.5, color='0.5', alpha=0.3, lw=0)
        names = ft.label_lines_inside(ax)
        calls.clear()
        assert ft.collisions(fig) == []
        places.append([len(calls), *(t.get_position() for t in names)])
        plt.close(fig)
    assert places[0] == places[1]


def test_a_name_stands_beside_what_its_line_draws_not_across_a_gap():
    """Between two stretches parted by missing values nothing is drawn, so a
    name there would name nothing."""
    y = np.where((YEAR > 5) & (YEAR < 21), np.nan, 10.0)
    fig, ax, _ = _lines(Survey=y, Register=YEAR * 0.2)
    survey, _ = ft.label_lines_inside(ax)
    assert ft.collisions(fig) == []
    b = _measure._box(survey, fig.canvas.get_renderer(), ax.transAxes.inverted())
    x0, x1 = (ax.transData.inverted().transform(ax.transAxes.transform((x, 0)))[0] for x in (b.x0, b.x1))
    assert x0 < 2005 or x1 > 2021
    plt.close(fig)


def test_a_long_name_breaks_where_it_has_no_room_whole():
    ft.setup()
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    ax.plot([0, 1, 2], [0, 3, 0], label='Employment of the self-employed')
    ax.set_ylim(0, 6)
    (name,) = ft.label_lines_inside(ax)
    assert ft.collisions(fig) == []
    assert '\n' in name.get_text()
    assert ' '.join(name.get_text().split()) == 'Employment of the self-employed'
    plt.close(fig)


def test_save_places_the_names_at_each_size_and_leaves_the_files_current(tmp_path, monkeypatch):
    def draw():
        plt.close('all')
        fig, ax, _ = _lines(Exports=10 + YEAR * 0.8, Imports=30 - YEAR * 0.8, Services=2 + YEAR * 0.1)
        ft.label_lines_inside(ax)
        return fig

    def state(f):
        return [(t.get_text(), t.get_position()) for t in f.axes[0].texts]

    seen = []   # (width drawn, for a file, before, after)
    plain = matplotlib.figure.Figure.draw

    def spy(self, renderer):
        before = state(self)
        drawn = plain(self, renderer)
        seen.append((self.get_size_inches()[0], self in _engine._writing, before, state(self)))
        return drawn

    fig = draw()
    monkeypatch.setattr(matplotlib.figure.Figure, 'draw', spy)
    paths = ft.save(fig, tmp_path / 'trade', png=100)
    monkeypatch.setattr(matplotlib.figure.Figure, 'draw', plain)
    files = {w: [s for s in seen if s[0] == w and s[1]] for w in (5.9, 4.1)}
    for drawn in files.values():   # each file shows the names where the check put them
        assert len(drawn) >= 2 and all(before == after == drawn[0][2] for *_, before, after in drawn)
    assert files[5.9][0][2] != files[4.1][0][2]   # worked out anew at each size
    before = {p: p.stat().st_mtime_ns for p in paths}
    ft.save(draw(), tmp_path / 'trade', png=100)
    assert {p: p.stat().st_mtime_ns for p in paths} == before
    plt.close('all')


def test_the_grids_the_names_are_placed_on_agree_with_direct_computation():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 30, (12, 2)).round()
    grid = _label_inside._distances(pts, (31, 31), 40)
    gx, gy = np.meshgrid(np.arange(31), np.arange(31))
    direct = np.sqrt((gx[..., None] - pts[:, 0]) ** 2 + (gy[..., None] - pts[:, 1]) ** 2).min(axis=2)
    np.testing.assert_allclose(grid, direct, atol=1e-4)
    star = rng.uniform(-5, 35, (15, 2))   # crosses itself and the grid's edge
    hole = np.array([[10.3, 10.2], [20.1, 10.4], [20.2, 20.3], [10.1, 20.4]])
    rings = [np.vstack([r, r[:1]]) for r in (star, hole)]
    inside = _measure._inside([matplotlib.path.Path(r) for r in rings], np.column_stack([gx.ravel(), gy.ravel()]))
    assert (_measure._filled(rings, (31, 31)) == inside.reshape(31, 31)).all()


# --- palette ----------------------------------------------------------------------

def test_the_colour_cycle_runs_through_all_seven_colours():
    ft.setup()
    assert len(ft.PALETTE) == 7
    assert 'PALETTE_LONG' not in ft.__all__
    fig, ax = plt.subplots()
    lines = [ax.plot([0, 1], [i, i])[0] for i in range(7)]
    assert ([matplotlib.colors.to_hex(ln.get_color()) for ln in lines]
            == [c.lower() for c in ft.PALETTE])
    plt.close(fig)


def test_label_lines_refuses_two_series_drawn_alike():
    """The eighth series of an unstyled plot comes round to the first
    colour, and two labels in one blue would each name both lines."""
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(2000, 2021)
    for i in range(8):
        ax.plot(x, np.full(x.shape, float(i)), label=f's{i}')
    with pytest.raises(ValueError, match=r"'s0' and 's7'.*colours explicitly"):
        ft.label_lines(ax)
    plt.close(fig)


@pytest.mark.parametrize('rule, advice', [
    (lambda ax: ax.axhline(5, label='target', color='C1'), r"refline\(ax, y, 'target'\)"),
    (lambda ax: ax.axhline(5, 0.5, 1, label='target', color='C1'), r"refline\(ax, y, 'target'\)"),
    (lambda ax: ax.axvline(2010, label='target', color='C1'), r"refline\(ax, x, 'target', axis='x'\)"),
    (lambda ax: ax.axline((2000, 1), slope=0.2, label='target', color='C1'), 'between two points of the data'),
    (lambda ax: ax.plot([0, 1], [0.5, 0.5], transform=ax.transAxes, label='target'), 'between two points'),
], ids=['horizontal', 'half across', 'vertical', 'slanted', 'in shares of the panel'])
@pytest.mark.parametrize('side', ['right', 'left'])
def test_label_lines_refuses_a_rule_that_carries_a_label(rule, advice, side):
    """Its ends are shares of the panel: read as values, they put its name at
    x = 1, or asked for wider limits where the years start at 2000."""
    ft.setup()
    for x in (np.arange(2000, 2021), np.linspace(0, 10, 21)):
        fig, ax = plt.subplots()
        ax.plot(x, np.linspace(0, 10, 21), label='trade')
        ax.tick_params(labelleft=False)
        rule(ax)
        with pytest.raises(ValueError, match=f"'target' is a rule drawn across the panel.*{advice}"):
            ft.label_lines(ax, side=side)
        assert not ax.texts
        plt.close(fig)


@pytest.mark.parametrize('nonpositive', ['clip', 'mask'])
@pytest.mark.parametrize('last', [0.0, -1.0])
@pytest.mark.filterwarnings('ignore')   # matplotlib's own, of a layout with a text a thousand decades off
def test_a_line_that_ends_where_a_log_axis_has_no_place_is_refused(last, nonpositive):
    """Whether the scale is set before the labels or after them: then the
    label stood a thousand decades off, or the draw stopped on an error of
    its own."""
    says = f"'a' ends at .2020, {last:g}., and the y-axis, on a log scale, has no place for {last:g}"
    for first in (True, False):
        ft.setup()
        fig, ax = plt.subplots()
        ax.plot([2000, 2010, 2020], [3, 2, last], label='a')
        ax.plot([2000, 2010, 2020], [1, 2, 3], label='b')
        if first:
            ax.set_yscale('log', nonpositive=nonpositive)
            with pytest.raises(ValueError, match=f'{says}; end the line at its last positive value'):
                ft.label_lines(ax)
        else:
            ft.label_lines(ax)
            ax.set_yscale('log', nonpositive=nonpositive)
            try:
                fig.canvas.draw()
            except ValueError as error:
                assert re.search(says, str(error))
            except StopIteration:   # older matplotlibs stop on the label's leader, before figtools is asked
                assert nonpositive == 'mask' and last < 0 and matplotlib.__version_info__ < (3, 11)
            else:
                pytest.fail('drawn without an error')
        plt.close(fig)
    fig, ax = plt.subplots()   # a zero on the way, or at the other end, is no matter
    ax.plot([0, 1, 10, 100], [0, 1, 0, 3], label='a')
    ax.tick_params(labelleft=False)
    ft.label_lines(ax)
    ax.set_xscale('log', nonpositive=nonpositive)
    ax.set_yscale('log', nonpositive=nonpositive)
    fig.canvas.draw()
    with pytest.raises(ValueError, match='starts at .0, 0., and the x-axis.*start the line at its first positive'):
        ft.label_lines(ax, side='left', texts=['0'])
    plt.close(fig)


def test_label_lines_tells_lines_in_one_colour_apart_by_dashes_or_markers():
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    x = np.arange(2000, 2021)
    blue = ft.PALETTE[0]
    ax.plot(x, np.full(x.shape, 0.0), color=blue, label='observed')
    ax.plot(x, np.full(x.shape, 1.0), color=blue, ls='--', label='projected')
    # A custom pattern reports the line style '--' too.
    ax.plot(x, np.full(x.shape, 2.0), color=blue, ls=(0, (1, 1)),
            label='dotted')
    ax.plot(x, np.full(x.shape, 3.0), color=blue, marker='o', label='marked')
    assert len(ft.label_lines(ax)) == 4
    plt.close(fig)


def test_key_takes_entries_in_one_colour_whose_words_tell_them_apart():
    """A key's colours are chosen by hand, and a key naming line styles
    gives several entries one colour; the cycle wrapping that label_lines
    guards against cannot happen here."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0.0, 0.2], color='black')
    ax.plot([0, 1], [0.1, 0.0], color='black', ls='--')
    ax.set_ylim(0, 1)   # the upper corners free for the key
    anns = ft.key(ax, [('WCDE, solid', 'black'), ('census rounds, dashed', 'black')])
    assert [a.get_text() for a in anns] == ['WCDE, solid', 'census rounds, dashed']
    assert ft.collisions(fig) == []
    plt.close(fig)


# --- what the helpers return ------------------------------------------------------

def _shows_nothing(result):
    return DisplayFormatter().format(result) == ({}, {})


def test_a_plain_list_shows_in_a_notebook():
    """The companion to the tests below: an ordinary list of artists is
    displayed, so an empty display is the helpers' doing."""
    assert not _shows_nothing([1])


def test_line_helpers_return_what_they_drew_and_show_nothing():
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    x = np.arange(2000, 2021)
    ax.plot(x, np.linspace(0, 1, 21), label='a')
    ax.plot(x, np.linspace(1, 0, 21), label='b')
    got = {
        'band': ft.band(ax, x, np.linspace(-0.1, 0.9, 21),
                        np.linspace(0.1, 1.1, 21)),
        'refcurve': ft.refcurve(ax, [2000, 2020], [0.5, 0.5]),
        'rule': ft.refline(ax, 0.2),
        'named rule': ft.refline(ax, 0.8, 'target'),
        'span': ft.shade(ax, 2005, 2008),
        'named span': ft.shade(ax, 2010, 2012, 'recession'),
        'labels': ft.label_lines(ax),
        'last': ft.label_last(ax, 2020, 0.5, 'note', 'black'),
    }
    for name, r in got.items():
        assert _shows_nothing(r), name
    Line2D, Annotation = matplotlib.lines.Line2D, matplotlib.text.Annotation
    band, = got['band']
    assert isinstance(band, matplotlib.collections.PolyCollection)
    curve, = got['refcurve']
    assert isinstance(curve, Line2D) and curve._figtools_refcurve
    rule, = got['rule']
    assert isinstance(rule, Line2D)
    rule, ann = got['named rule']
    assert isinstance(rule, Line2D) and ann.get_text() == 'target'
    span, = got['span']
    assert isinstance(span, matplotlib.patches.Patch)
    span, ann = got['named span']
    assert isinstance(span, matplotlib.patches.Patch)
    assert ann.get_text() == 'recession'
    assert [a.get_text() for a in got['labels']] == ['a', 'b']
    last, = got['last']
    assert isinstance(last, Annotation) and last.get_text() == 'note'
    plt.close(fig)


def test_point_helpers_return_what_they_drew_and_show_nothing(tmp_path):
    ft.setup()
    _, axes = plt.subplots(1, 6, figsize=(14, 3))
    Line2D = matplotlib.lines.Line2D
    LineCollection = matplotlib.collections.LineCollection
    PathCollection = matplotlib.collections.PathCollection
    got = {
        'pointrange': ft.pointrange(axes[0], [1, 2, 3], [0.1, 0.2, 0.3],
                                    [0, 0.1, 0.2], [0.2, 0.3, 0.4],
                                    label='beta'),
        'intervals': ft.dotplot(axes[1], ['a', 'b'], [1.0, 2.0],
                                ci=([0.5, 1.5], [1.5, 2.5])),
        'stems': ft.dotplot(axes[2], ['a', 'b'], [1.0, 2.0]),
        'dots': ft.dotplot(axes[3], ['a', 'b'], [1.0, 2.0], stem=False),
        'points': ft.label_points(axes[4], [0, 1], [0, 1], ['p', 'q']),
        'key': ft.key(axes[4], [('p', ft.PALETTE[0]), ('q', ft.PALETTE[1])]),
        'scatter': ft.label_scatter(axes[5], [1.0, 2.0, 3.0], [1.0, 3.0, 2.0],
                                    ['u', 'v', 'w'], fit=True, note=True),
        'save': ft.save(_small_figure(), tmp_path / 'f'),
    }
    for name, r in got.items():
        assert _shows_nothing(r), name
    marks, bars = got['pointrange']
    assert isinstance(marks, Line2D) and marks.get_label() == 'beta'
    assert isinstance(bars, LineCollection)
    for name in ('intervals', 'stems'):
        strokes, dots = got[name]
        assert isinstance(strokes, LineCollection)
        assert isinstance(dots, PathCollection)
    dots, = got['dots']
    assert isinstance(dots, PathCollection)
    assert [a.get_text() for a in got['points']] == ['p', 'q']
    assert [a.get_text() for a in got['key']] == ['p', 'q']
    *names, fit, note = got['scatter']
    assert [a.get_text() for a in names] == ['u', 'v', 'w']
    assert isinstance(fit, Line2D) and fit._figtools_refcurve
    assert note.get_text().startswith('N = 3')
    assert [p.name for p in got['save']] == ['f.pdf', 'f_slides.pdf']
    assert ft.grid_axis(axes[0], 'y') is None
    plt.close('all')


def test_binscatter_returns_named_bin_means_that_unpack_and_show_nothing():
    ft.setup()
    fig, ax = plt.subplots()
    x = np.arange(100.0)
    got = ft.binscatter(ax, x, 2 * x, bins=5)
    xm, ym, slope = got
    assert got.x is xm and got.y is ym and got.slope == slope
    assert len(xm) == 5 and slope == pytest.approx(2.0)
    assert _shows_nothing(got)
    plt.close(fig)


# --- keyword overrides, colours and arguments ---------------------------------

def test_keywords_override_the_helpers_defaults():
    """Passed beside the defaults, each of these would raise 'got multiple
    values for keyword argument'."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='a')
    rule, = ft.refline(ax, 0.5, color='red', linewidth=2)
    assert matplotlib.colors.to_hex(rule.get_color()) == '#ff0000'
    assert rule.get_linewidth() == 2
    span, = ft.shade(ax, 0.1, 0.2, color='0.8')
    assert matplotlib.colors.to_hex(span.get_facecolor()) == '#cccccc'
    curve, = ft.refcurve(ax, [0, 1], [1, 0], zorder=3)
    assert curve.get_zorder() == 3
    last, = ft.label_last(ax, 1, 1, 'end', 'black', va='bottom')
    assert last.get_va() == 'bottom'
    # A face colour replaces the default colour without matplotlib's
    # warning about the two together.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        span, = ft.shade(ax, 0.3, 0.4, facecolor='0.7')
    assert (matplotlib.colors.to_hex(span.get_facecolor())
            == matplotlib.colors.to_hex('0.7'))
    plt.close(fig)


def test_label_last_takes_its_position_from_the_caller():
    """`dx` and `dy` are the default offset; `xytext` and `textcoords`
    replace it, like every other keyword passed to `ax.annotate`."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    near, = ft.label_last(ax, 1, 1, 'near', 'black', dx=6, dy=2)
    assert near.xyann == (6, 2) and near.anncoords == 'offset points'
    on, = ft.label_last(ax, 1, 1, 'on', 'black', xytext=(0, 0))
    assert on.xyann == (0, 0) and on.anncoords == 'offset points'
    there, = ft.label_last(ax, 1, 1, 'there', 'black', xytext=(0.5, 0.2),
                           textcoords='data')
    assert there.xyann == (0.5, 0.2) and there.anncoords == 'data'
    plt.close(fig)


def test_an_rgb_tuple_is_one_colour_for_every_row():
    """Read as one colour per row, a tuple's three numbers would be permuted
    by the sort, turning a red dot plot blue, and six rows would be
    refused."""
    ft.setup()
    red = (0.8, 0.1, 0.1)
    for values in ([3, 1, 2], [3, 1, 2, 6, 5, 4]):
        fig, ax = plt.subplots()
        _, dots = ft.dotplot(ax, [f'r{i}' for i in range(len(values))],
                             values, color=red)
        assert np.allclose(dots.get_facecolor()[:, :3], red)
        plt.close(fig)
    fig, (a, b) = plt.subplots(1, 2)
    for ann in ft.label_points(a, [0, 1, 2], [0, 1, 2], ['a', 'b', 'c'],
                               color=red):
        assert matplotlib.colors.to_rgb(ann.get_color()) == pytest.approx(red)
    for ann in ft.label_scatter(b, [0, 1, 2], [0, 1, 2], ['a', 'b', 'c'],
                                color=red):
        assert matplotlib.colors.to_rgb(ann.get_color()) == pytest.approx(red)
    plt.close(fig)


@pytest.mark.parametrize('call, message', [
    (lambda ax: ft.key(ax, [('a', ft.PALETTE[0])], loc='top left'),
     'key: loc'),
    (lambda ax: ft.refline(ax, 0, axis='z'), 'refline: axis'),
    (lambda ax: ft.grid_axis(ax, 'z'), 'grid_axis: axis'),
    (lambda ax: ft.dotplot(ax, ['a', 'b'], [1.0, 2.0, 3.0]),
     'dotplot: 2 labels for 3 values'),
    (lambda ax: ft.binscatter(ax, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], bins=2.5),
     'binscatter: bins'),
    (lambda ax: ft.binscatter(ax, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], bins=4),
     'binscatter: bins'),
])
def test_bad_arguments_are_refused_with_a_message(call, message):
    ft.setup()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match=message):
        call(ax)
    plt.close(fig)


@pytest.mark.parametrize('name', ['fig.png', 'fig.SVG', 'fig.jpeg', 'fig.tiff',
                                  'fig.webp', 'fig.pgf', 'fig.svgz'])
def test_save_refuses_a_path_naming_another_image_format(tmp_path, name):
    """PDFs are written, and PNGs only through `png`; kept as part of the
    name, the extension would give 'fig.png.pdf'. Every format matplotlib
    saves to counts, the ones researchers rarely type ('.pgf', '.svgz')
    included."""
    ft.setup()
    fig = _small_figure()
    with pytest.raises(ValueError, match='without an extension'):
        ft.save(fig, tmp_path / name)
    assert list(tmp_path.iterdir()) == []
    plt.close(fig)


def _png_size(path):
    """A PNG's width and height in pixels, from its header."""
    data = path.read_bytes()
    return int.from_bytes(data[16:20], 'big'), int.from_bytes(data[20:24], 'big')


def test_save_writes_a_png_beside_each_pdf_at_its_size(tmp_path):
    ft.setup()
    fig = _labelled_figure()
    paths = ft.save(fig, tmp_path / 'fig', png=150)
    plt.close(fig)
    assert [p.name for p in paths] == ['fig.pdf', 'fig.png', 'fig_slides.pdf', 'fig_slides.png']
    for name, (w, h) in (('fig.png', (5.9, 4.425)), ('fig_slides.png', (4.1, 3.075))):
        px, py = _png_size(tmp_path / name)
        assert abs(px - w * 150) <= 1 and abs(py - h * 150) <= 1
        assert _fingerprint._stored_png_key(tmp_path / name) is not None
    head = _companion_text(tmp_path / 'fig').split('\n\n')[0].splitlines()
    assert head[3:7] == ['file: fig.pdf, 5.9 x 4.425 in', 'file: fig.png, 5.9 x 4.425 in, 150 dpi',
                         'file: fig_slides.pdf, 4.1 x 3.075 in',
                         'file: fig_slides.png, 4.1 x 3.075 in, 150 dpi']
    # A saved PNG leads to its companion, as its PDF does.
    assert digest.find_companion(tmp_path / 'fig_slides.png') == tmp_path / 'fig.digest.txt'


def test_a_current_png_is_left_and_a_missing_or_coarser_one_written(tmp_path):
    """A PNG carries its own fingerprint, the resolution in it, so a PNG
    deleted, or wanted at another resolution, is written again while its
    current PDF is left as it is."""
    ft.setup()

    def run(dpi):
        fig = _labelled_figure()
        ft.save(fig, tmp_path / 'fig', targets=('paper',), png=dpi)
        plt.close(fig)
        return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.glob('fig.p*')}

    first = run(150)
    assert run(150) == first
    (tmp_path / 'fig.png').unlink()
    again = run(150)
    assert again['fig.pdf'] == first['fig.pdf']
    assert again['fig.png'][1] == first['fig.png'][1]
    sharper = run(300)
    assert sharper['fig.pdf'] == first['fig.pdf']
    assert abs(_png_size(tmp_path / 'fig.png')[0] - 5.9 * 300) <= 1


def test_a_png_cut_short_is_written_again(tmp_path):
    """Its fingerprint stands before the image data, so a file that a crash
    or a full disk cut off later still carries it."""
    ft.setup()

    def run():
        fig = _labelled_figure()
        ft.save(fig, tmp_path / 'fig', targets=('paper',), png=150)
        plt.close(fig)
        return (tmp_path / 'fig.png').read_bytes()

    whole = run()
    for left in (0, 60, whole.index(b'IDAT'), len(whole) // 2, len(whole) - 12, len(whole) - 1):
        for tail in (b'', b'\0' * (len(whole) - left)):
            (tmp_path / 'fig.png').write_bytes(whole[:left] + tail)
            assert run() == whole


def _narrow_title(last, title='A title that fits the width of the paper but never that of a slide'):
    """A figure that passes the check at the paper's width and not at the slide's."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([2008, 2009, 2010], [1, 2, last], label='a')
    ft.label_lines(ax)
    ax.set_title(title)
    return fig


def _contents(folder):
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.iterdir()}


@pytest.mark.parametrize('before', [True, False])
def test_save_writes_no_file_when_a_later_size_is_refused(tmp_path, before):
    """Otherwise the new paper PDF stood beside the old slide and the old
    record of the values, and no later call put them in step."""
    ft.setup()
    if before:
        ft.save(_narrow_title(3, 'short'), tmp_path / 'fig', png=100)
    files = _contents(tmp_path)
    fig = _narrow_title(6)
    fig.canvas.draw()
    labels = [(t.get_text(), t.xy) for t in fig.axes[0].texts]
    with pytest.raises(RuntimeError, match='at the slides size, no file written'):
        ft.save(fig, tmp_path / 'fig', png=100)
    assert _contents(tmp_path) == files
    assert tuple(fig.get_size_inches()) == (5, 4)
    assert [(t.get_text(), t.xy) for t in fig.axes[0].texts] == labels
    assert fig not in _engine._writing
    # At the size it passes it is written, and run again is left as it is.
    for _ in range(2):
        plt.close('all')
        ft.save(_narrow_title(6), tmp_path / 'fig', targets=('paper',), png=100)
        files, last = _contents(tmp_path), files
    assert files == last
    assert '2010\t6' in _companion_text(tmp_path / 'fig')
    plt.close('all')


def test_save_writes_no_file_when_one_cannot_be_written(tmp_path):
    """As a PDF a viewer holds open on Windows; a read-only file here, which
    refuses a write on every system."""
    ft.setup()
    ft.save(_narrow_title(3, 'short'), tmp_path / 'fig')
    files = _contents(tmp_path)
    (tmp_path / 'fig_slides.pdf').chmod(0o444)
    try:
        if os.access(tmp_path / 'fig_slides.pdf', os.W_OK):
            pytest.skip('this account writes read-only files')
        with pytest.raises(PermissionError, match='fig_slides.pdf'):
            ft.save(_narrow_title(6, 'short'), tmp_path / 'fig')
    finally:
        (tmp_path / 'fig_slides.pdf').chmod(0o644)
    assert _contents(tmp_path) == files
    plt.close('all')


@pytest.mark.parametrize('png, error', [(True, TypeError), ('150', TypeError), (0, ValueError),
                                        (-72, ValueError), (float('nan'), ValueError)])
def test_save_refuses_a_png_resolution_that_is_none(tmp_path, png, error):
    """`png=True` is an int to Python, and would otherwise mean 1 dpi."""
    ft.setup()
    fig = _small_figure()
    with pytest.raises(error, match='png'):
        ft.save(fig, tmp_path / 'fig', png=png)
    assert list(tmp_path.iterdir()) == []
    plt.close(fig)


def test_save_keeps_any_other_suffix_as_part_of_the_name(tmp_path):
    """Taken for an extension, the suffix of 'fig.v2' would send the figure
    to 'fig.pdf'."""
    ft.setup()
    fig = _small_figure()
    written = ft.save(fig, tmp_path / 'fig.v2')
    assert [p.name for p in written] == ['fig.v2.pdf', 'fig.v2_slides.pdf']
    written = ft.save(fig, tmp_path / 'fig.pdf', targets=('paper',))
    assert [p.name for p in written] == ['fig.pdf']
    plt.close(fig)


# --- what is plotted stays in the panel ---------------------------------------

def _limits(fig, ax):
    fig.canvas.draw()
    return (*sorted(ax.get_xlim()), *sorted(ax.get_ylim()))


@pytest.mark.parametrize('name', [
    lambda ax, top: ft.refline(ax, top, 'the top'),
    lambda ax, top: ft.refline(ax, 2010, 'reform', axis='x'),
    lambda ax, top: ft.shade(ax, 2008, 2012, 'crisis'),
    lambda ax, top: ft.label_lines_inside(ax),
], ids=['rule', 'vertical rule', 'shade', 'names inside'])
def test_a_helper_that_makes_room_leaves_room_for_what_is_plotted_later(name):
    """Making room for its label sets the limits, which switches autoscaling
    off unless told otherwise: a taller series drawn next, here or in the
    next panel of a shared axis, was then cut off, with nothing to show it."""
    ft.setup()
    x = np.arange(2000, 2021)
    for sharey in (False, True):
        fig, axes = ft.panels(2, sharey=True) if sharey else plt.subplots()
        first, last = axes if sharey else (axes, axes)
        for i, (ax, top) in enumerate(((first, 1), (last, 3))):
            for k in range(4):
                ax.plot(x, top * np.sin(x / 3 + k) ** 2, label=f'series {k}',
                        color=ft.PALETTE[k], ls='-' if i == 0 else '--')
            if sharey or i == 0:
                name(ax, top)
        *_, low, high = _limits(fig, last)
        assert low <= 0 and high >= 3
        *_, again = _limits(fig, last)
        assert again == high   # settled, not growing from draw to draw
        plt.close(fig)


@pytest.mark.parametrize('more', [
    lambda ax, x: ax.scatter(x, x * 0 + 5),
    lambda ax, x: ax.plot(x, x * 0 + 5, color='0.6'),
    lambda ax, x: ft.refcurve(ax, x, x * 0 + 5),
    lambda ax, x: ax.fill_between(x, 4, 6, color='0.9'),
    lambda ax, x: ax.vlines(x, 4, 6),
    lambda ax, x: ax.bar(x, 5),
    lambda ax, x: ax.pcolorfast((1990, 2030), (0, 5), np.eye(4)),
    lambda ax, x: ax.hexbin(np.tile(x, 5), np.repeat(np.arange(5), len(x)), gridsize=12),
    lambda ax, x: ax.quiver(x[::8], [1] * 6, [1] * 6, [1] * 6),
], ids=['scatter', 'unlabelled line', 'reference curve', 'band', 'intervals', 'bars', 'image',
        'hexagons', 'arrows'])
@pytest.mark.parametrize('side', ['right', 'left'])
@pytest.mark.parametrize('first', [True, False], ids=['before', 'after'])
def test_label_lines_ends_the_panel_where_the_data_do(more, side, first):
    """The panel ends at the data, so that the grid stops with them: at all
    of them, not at the labelled line that ends first."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.tick_params(labelleft=False)
    if first:
        more(ax, np.arange(1990, 2031))
    ax.plot([2000, 2020], [0, 10], label='labelled')
    ft.label_lines(ax, side=side)
    if not first:
        more(ax, np.arange(1990, 2031))
    left, right, *_ = _limits(fig, ax)
    assert left <= 1990 and right >= 2030
    end = right - 2030 if side == 'right' else 1990 - left
    assert end < 1   # and only a hair past them, half a bar at most
    plt.close(fig)


@pytest.mark.parametrize('across', [
    lambda ax: ax.axhline(5, label='target'),
    lambda ax: ax.hlines([5, 6], 0, 1, transform=ax.get_yaxis_transform()),
    lambda ax: ax.fill_betweenx([5, 6], 0, 1, transform=ax.get_yaxis_transform()),
    lambda ax: ft.refline(ax, 5, 'target'),
    lambda ax: ax.vlines(2040, 0, 1, transform=ax.get_xaxis_transform()),
    lambda ax: ax.axvspan(2015, 2040),
    lambda ax: ax.axline((2000, 1), slope=0.2, label='trend'),
    lambda ax: ax.add_artist(matplotlib.patches.ConnectionPatch(
        (2010, 5), (0.9, 0.9), 'data', 'axes fraction', axesA=ax, axesB=ax.figure.axes[1],
        arrowstyle='->', in_layout=False)),
], ids=['labelled rule', 'strokes', 'stripe', 'refline', 'vertical stroke', 'span', 'slanted rule',
        'arrow to another panel'])
@pytest.mark.parametrize('where', ['same panel', 'panel sharing x', 'second axis'])
def test_what_crosses_the_panel_does_not_move_its_end(across, where, tmp_path):
    """Drawn in shares of the panel, it reaches the panel's edge wherever
    that is: taken for data, it moved the edge on at every draw."""
    ft.setup()
    fig, axes = ft.panels(2, sharex=True)
    ax = axes[0]
    ax.plot([2000, 2020], [0, 10], label='series')
    ft.label_lines(ax)
    across({'same panel': ax, 'panel sharing x': axes[1]}.get(where) or ax.twinx())
    ends = [_limits(fig, ax)[1] for _ in range(4)]
    for _ in range(2):
        with contextlib.suppress(RuntimeError):   # a rule's label may find no room
            ft.save(fig, tmp_path / 'f')
        ends.append(_limits(fig, ax)[1])
    assert ends == pytest.approx([2020.24] * 6)
    plt.close(fig)


def test_label_lines_takes_lines_moved_apart_or_hidden_afterwards():
    """Series are kept from covering one another by a shift, in the data's
    units or in pixels, which leaves their transform another than the axes'.
    The panel ends past their markers where the shift leaves them."""
    from matplotlib.transforms import Affine2D, ScaledTranslation
    ft.setup()
    x = np.arange(2000, 2021)
    for shift in (lambda ax, k: Affine2D().translate(k, 0) + ax.transData,
                  lambda ax, k: ax.transData + ScaledTranslation(k, 0, ax.figure.dpi_scale_trans)):
        fig, ax = plt.subplots()
        ax.scatter([2000, 2020], [-10, 30])   # matplotlib leaves lines shifted in pixels out of the limits
        for k in (-0.1, 0, 0.1):
            ax.plot(x, x - 2000 + 80 * k, 'o-', label=f'series {k}', transform=shift(ax, k))
        ft.label_lines(ax)
        assert 2020.1 < _limits(fig, ax)[1] < 2020.7
        marks, _, width = _marks_and_labels(ax)
        assert marks.max() < width
        plt.close(fig)
    fig, ax = plt.subplots()
    line, = ax.plot(x, x, label='series')
    ft.label_lines(ax)
    line.set_visible(False)
    fig.canvas.draw()
    line.remove()
    fig.canvas.draw()
    plt.close(fig)


def test_limits_the_author_widens_after_labelling_are_kept():
    """`set_xticks` and `set_xbound` leave the axis autoscaling, and
    `autoscale(False)` leaves the limits a helper set."""
    ft.setup()
    for widen, right in ((lambda ax: ax.set_xticks([2000, 2010, 2030]), 2030),
                         (lambda ax: ax.set_xbound(1995, 2040), 2040),
                         (lambda ax: ax.set_xlim(1995, 2050), 2050),
                         (lambda ax: (ax.autoscale(False), ax.plot([2000, 2060], [0, 1])), 2020.24),
                         (lambda ax: ax.invert_xaxis(), 1999.76)):   # nothing widened: ends anew
        fig, ax = plt.subplots()
        ax.plot([2000, 2020], [0, 10], label='series')
        ft.label_lines(ax)
        widen(ax)
        for _ in range(3):
            fig.canvas.draw()
            assert ax.get_xlim()[1] == pytest.approx(right, abs=0.01)
        plt.close(fig)
    fig, ax = plt.subplots()   # ticks chosen before do not hold the panel past its data
    ax.plot([2000, 2020], [0, 10], label='series')
    ax.set_xticks([2000, 2010, 2030])
    ft.label_lines(ax)
    assert _limits(fig, ax)[1] == pytest.approx(2020.24)
    plt.close(fig)


@pytest.mark.parametrize('later', [
    lambda ax: None,
    lambda ax: ft.shade(ax, 2008, 2010, 'crisis'),
    lambda ax: ax.scatter(2009, 2),
], ids=['nothing', 'a period', 'a point'])
def test_ticks_the_author_chose_before_the_labels_hold_the_other_end(later, request):
    """Matplotlib widens the limits to ticks when they are chosen, and
    forgets it when the next series is drawn. Those chosen before the labels
    go on holding the end of the panel without any; those chosen after hold
    both until then, as in matplotlib alone."""
    ft.setup()
    after = (1980, 2030) if 'nothing' in request.node.name else (1999, 2020.24)
    for before, ticks, ends in ((True, [1980, 2000, 2030], (1980, 2020.24)),
                                (False, [1980, 2000, 2030], after),
                                (False, [2005, 2015], (1999, 2020.24))):
        fig, ax = plt.subplots()
        ax.plot([2000, 2020], [0, 10], label='series')
        if before:
            ax.set_xticks(ticks)
        ft.label_lines(ax)
        if not before:
            ax.set_xticks(ticks)
        later(ax)
        for _ in range(3):
            fig.canvas.draw()
            assert ax.get_xlim() == pytest.approx(ends, abs=0.01)
        plt.close(fig)
    fig, ax = plt.subplots()   # labelled on both sides, the ticks chosen before hold neither
    ax.plot([2000, 2020], [0, 10], label='series')
    ax.set_xticks([1980, 2000, 2030])
    ax.tick_params(labelleft=False)
    ft.label_lines(ax, texts=['10'])
    ft.label_lines(ax, side='left')
    later(ax)
    for _ in range(3):
        fig.canvas.draw()
        assert ax.get_xlim() == pytest.approx((1999.76, 2020.24), abs=0.01)
    plt.close(fig)


def test_a_long_list_of_ticks_does_not_widen_the_panel():
    """`set_major_locator` leaves the limits alone, which is why one gives it
    more ticks than the data need."""
    ft.setup()
    fig, axes = plt.subplots(1, 2, sharex=True)
    for ax in axes:
        ax.plot([1998, 2024], [0, 10], label='series')
        ft.label_lines(ax)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(range(1960, 2061, 10)))
        ft.shade(ax, 2008, 2010)
    for _ in range(3):
        assert _limits(fig, axes[0])[:2] == pytest.approx((1996.7, 2024.3), abs=0.05)
    plt.close(fig)


def test_panels_sharing_x_with_ticks_of_their_own_agree_on_its_end():
    """Each `set_xticks` widens the axis for all; were some to hold it there
    and others not, they would undo each other at every draw."""
    ft.setup()
    fig, axes = plt.subplots(1, 3, sharex=True, figsize=(9, 3))
    for ax in axes:
        ax.plot([1998, 2024], [0, 10], label='series')
        ax.set_xticks([2000, 2030, 2060])
        ft.label_lines(ax)
        ax.scatter([2000, 2010], [0, 0])
    fig.canvas.draw()
    draws = []
    fig.canvas.mpl_connect('draw_event', draws.append)
    fig.canvas.draw()
    assert len(draws) == 1
    assert _limits(fig, axes[0])[:2] == pytest.approx((1996.7, 2024.3), abs=0.05)
    gaps = [_measure._x_frac(ax, ax.texts[0].xyann[0]) - _measure._x_frac(ax, 2024) for ax in axes]
    assert gaps == pytest.approx([_label_lines._LABEL_GAP] * 3, abs=1e-3)
    plt.close(fig)


def test_an_arrow_from_another_panel_does_not_raise_the_top():
    ft.setup()
    fig, (above, below) = plt.subplots(2, 1, figsize=(5.9, 5))
    above.plot([2000, 2020], [0, 1])
    below.bar(range(2000, 2021), 11, color='0.8')
    below.add_artist(matplotlib.patches.ConnectionPatch(
        (2010, 11), (2010, 0), 'data', 'data', axesA=below, axesB=above, arrowstyle='->', in_layout=False))
    ft.shade(below, 2008, 2013, 'crisis')
    for height in (5, 5, 3.5):
        fig.set_size_inches(5.9, height)
        assert _limits(fig, below)[3] < 14
    plt.close(fig)


def test_a_zero_on_a_log_axis_does_not_move_the_panels_end():
    """The axis has no place for it, and puts it a thousand decades left."""
    ft.setup()
    age = np.arange(101)
    for side, end in (('right', 105.7), ('left', 0.946)):
        fig, ax = plt.subplots()
        first = 0 if side == 'right' else 1   # a line cannot be labelled at a start not shown
        ax.plot(age[first:], 10 + np.sqrt(age[first:]), label='series')
        ax.scatter([0, 1, 10], [10, 11, 13])
        ax.set_xscale('log')
        ax.tick_params(labelleft=False)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='Attempt to set non-positive')
            ft.label_lines(ax, side=side)
            for _ in range(2):
                fig.canvas.draw()
                assert ax.get_xlim()[side == 'right'] == pytest.approx(end, rel=0.01)
        plt.close(fig)


def test_axes_sharing_x_with_margins_of_their_own_end_at_the_data():
    ft.setup()
    year = np.arange(1990, 2021)
    fig, left = plt.subplots()
    left.bar(year, 0 * year + 1, color='0.9')
    right = left.twinx()
    right.margins(x=0)
    right.set_yticks([])
    right.plot(year, year, label='series')
    ft.label_lines(right)
    ends = [_limits(fig, right)[1]]
    left.plot(year, 0 * year + 0.5, color='k')
    ends += [_limits(fig, right)[1] for _ in range(2)]
    assert ends == pytest.approx([ends[0]] * 3) and 2020.4 < ends[0] < 2021
    plt.close(fig)


def test_a_longer_series_costs_label_lines_no_more_measuring(monkeypatch):
    """The two ends of a line are what is placed on the panel: every point
    of it, for every panel sharing the axis, made a grid of daily series six
    times as slow to draw."""
    ft.setup()
    calls = []
    plain = _measure._x_frac
    monkeypatch.setattr(_label_lines, '_x_frac', lambda ax, x: calls.append(x) or plain(ax, x))
    counts = []
    for n in (20, 5000):
        fig, axes = plt.subplots(1, 3, sharex=True)
        for ax in axes:
            ax.plot(np.linspace(0, 1, n), np.linspace(0, 1, n), label='series')
            ft.label_lines(ax)
        calls.clear()
        fig.canvas.draw()
        counts.append(len(calls))
        plt.close(fig)
    assert counts[0] == counts[1] < 200


def _marks_and_labels(ax):
    """The box of each marker and of each margin label of a drawn panel, in
    points from the panel's left edge, and the panel's width."""
    panel = _measure._Panel(ax, ax.figure.canvas.get_renderer())
    width = ax.get_window_extent().width / ax.figure.dpi * 72
    marks = np.vstack([dots.boxes for dots in panel.markers])[:, [0, 2]] * width
    names = np.array([(b.x0, b.x1) for b in panel.boxes(ax.texts)]) * width
    return marks, names, width


@pytest.mark.parametrize('side', ['right', 'left'])
@pytest.mark.parametrize('invert', [False, True], ids=['', 'inverted'])
@pytest.mark.parametrize('n, ms', [(1, 6), (1, 14), (2, 6), (3, 10)])
def test_the_marker_at_a_lines_end_is_whole_and_clear_of_its_label(n, ms, side, invert):
    """A marker is as many points wide in any panel, where the room past the
    data and the gap before the label are shares of the panel: in a narrow
    one the edge cut the marker in half and the label stood on the rest."""
    ft.setup()
    x = np.arange(2000, 2021)
    fig, axes = ft.panels(n)
    for ax in np.ravel(axes):
        ax.plot(x, 1 + 0.05 * (x - 2000), '-o', ms=ms, label='out')
        ax.plot(x, 2 - 0.05 * (x - 2000), '-s', ms=4, label='in')
        ax.tick_params(labelleft=False)
        if invert:
            ax.invert_xaxis()
        ft.label_lines(ax, side=side)
    w, h = fig.get_size_inches()
    for size in (5.9, 4.1, 5.9):
        fig.set_size_inches(size, size * h / w)
        assert ft.collisions(fig) == []
        for ax in np.ravel(axes):
            marks, names, width = _marks_and_labels(ax)
            if side == 'right':
                room, white = width - marks.max(), names.min() - marks.max()
            else:
                room, white = marks.min(), marks.min() - names.max()
            assert 0.4 < room < 2.6 and 1.9 < white < 6.5
    plt.close(fig)


@pytest.mark.parametrize('draw, half', [
    (lambda ax, x: ax.scatter(x, x, s=400, linewidths=0), 10),
    (lambda ax, x: ax.scatter(x, x, s=400, linewidths=4), 12),
    (lambda ax, x: ax.scatter(x, x, s=[9] * 20 + [400], linewidths=0), 10),
    (lambda ax, x: ax.errorbar(x, x, yerr=1, fmt='none', capsize=9, capthick=2), 10),
    (lambda ax, x: ax.plot(x, x, 'o', ms=18, mew=2, color='0.6'), 10),
    (lambda ax, x: ax.plot(x, x, 'o', ms=18, mew=2, color='0.6', markevery=[3, 9]), None),
    (lambda ax, x: ax.plot(x, x + 90, 'o', ms=18, mew=2, color='0.6'), None),
    (lambda ax, x: ax.plot(x, x, 'o', ms=18, mew=2, color='0.6', clip_on=False), None)],
    ids=['scatter', 'its edge', 'its last point', 'caps', 'plotted', 'not the last', 'out of view', 'never cut'])
def test_the_panel_ends_past_the_whole_of_the_last_marker_whatever_drew_it(draw, half):
    """Half a point past the marker, or where it ends without any."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    x = np.arange(21.0)
    ax.plot(x, x, label='series')
    ax.set_ylim(-5, 25)
    ft.label_lines(ax)
    draw(ax, x)
    fig.canvas.draw()
    width = ax.get_window_extent().width / fig.dpi * 72
    room = (1 - _measure._x_frac(ax, 20)) * width
    assert room == pytest.approx(0.012 * _measure._x_frac(ax, 20) * width if half is None else half + 0.5, abs=0.15)
    plt.close(fig)


@pytest.mark.parametrize('sizes', [(4, 16), (16, 4)])
def test_panels_sharing_x_end_past_the_largest_marker_of_any(sizes):
    """Each gives the marker the room it takes in the narrowest panel, so
    that none moves what the other set."""
    ft.setup()
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(5.9, 2.4), width_ratios=(1, 2))
    x = np.arange(2000, 2021)
    for ax, ms in zip(axes, sizes):
        ax.plot(x, x, '-o', ms=ms, label='out')
        ft.label_lines(ax)
    assert ft.collisions(fig) == []
    draws = []
    fig.canvas.mpl_connect('draw_event', draws.append)
    fig.canvas.draw()
    assert len(draws) == 1
    for ax in axes:
        marks, names, width = _marks_and_labels(ax)
        assert marks.max() < width and names.min() - marks.max() > 1.9
    assert axes[0].get_xlim() == axes[1].get_xlim()
    plt.close(fig)


def test_labels_of_lines_that_end_together_start_together_past_the_marker():
    """And a leader stops at the marker, not at the point in its middle."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 2.6))
    for i, end in enumerate((1, 1.01, 1.02, 1.03, 1.04)):
        ax.plot([2000, 2020], [i / 4, end], marker='o' if i % 2 else '', ms=12, label=f'series {i}')
    names = ft.label_lines(ax)
    assert ft.collisions(fig) == []
    starts = [_measure._x_frac(ax, t.get_position()[0]) for t in names]
    assert np.ptp(starts) < 1e-6
    led = [t for t in names if t.arrow_patch.get_visible()]
    assert led == names[:3]
    assert [t.arrow_patch.shrinkB for t in led] == pytest.approx([3, 7.5, 3])
    plt.close(fig)


@pytest.mark.parametrize('side', ['right', 'left'])
@pytest.mark.parametrize('draw', [lambda ax, x, y: ax.scatter(x, y, s=150, color='0.5'),
                                  lambda ax, x, y: ax.plot(x, y, 'o', ms=12, color='0.5')], ids=['scatter', 'plot'])
def test_dots_at_the_panels_end_send_no_label_off_its_line(draw, side):
    """The labels hang past the panel's edge, and go with it when it moves to
    hold the dots: left where they were, they stood beside the last dot and
    stepped off their lines for it."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    x = np.arange(2000, 2021)
    for level, name in ((1, 'North'), (2, 'Centre'), (3, 'South')):
        ax.plot(x, level + 0.0 * x, label=name)
    draw(ax, x[::5], 1.85 + 0 * x[::5])
    ax.tick_params(labelleft=False)
    names = ft.label_lines(ax, side=side)
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 0.6)
        assert ft.collisions(fig) == []
        assert [t.get_position()[1] for t in names] == pytest.approx([1, 2, 3], abs=0.01)
        _, labels, panel = _marks_and_labels(ax)
        assert (labels.min() > panel) if side == 'right' else (labels.max() < 0)
    plt.close(fig)


_YEARS = np.arange(2017, 2025)


def _contributions(ax):
    """Growth and its parts, stacked up from zero and down from it."""
    up, down = np.zeros(8), np.zeros(8)
    for shade, part in zip(('0.55', '0.7', '0.85'), ([1.3, -.8, .3, -.7, 1.6, .6, .7, -1.2],
                                                     [.4, -.7, .7, .9, -.4, 2.1, .4, -.3],
                                                     [-.3, 2.1, -.1, -.1, -.2, 1.1, -.1, -.1])):
        part = np.array(part)
        ax.bar(_YEARS, part, bottom=np.where(part > 0, up, down), color=shade)
        up, down = up + part.clip(0), down + part.clip(max=0)
    return _YEARS, up + down


def _side_by_side(ax):
    for k in (-1, 0, 1):
        ax.bar(_YEARS + 0.27 * k, 3 + k + np.arange(8) % 3, 0.25, color=f'{0.8 + 0.05 * k}')
    return _YEARS, 2 + np.arange(8) % 2


def _one_call_each(ax):
    for name, height in zip('abc', (5, 5, 4)):
        ax.bar(name, height, color='0.85')
    return list('abc'), [4, 4.5, 3.5]


def _by_month(ax):
    months = np.array([dt.date(2023, m, 1) for m in range(1, 13)])
    ax.bar(months, np.linspace(5, 9, 12), width=25, color='0.85')
    return months, np.linspace(8, 7, 12)


def _on_a_second_axis(ax):
    bars = ax.figure.axes[0].twinx()
    bars.bar(_YEARS, np.arange(8) + 1, color='0.85')
    bars.tick_params(labelright=False)
    return _YEARS, np.arange(8) + 0.5


@pytest.mark.parametrize('side', ['right', 'left'])
@pytest.mark.parametrize('bars', [
    _contributions, _side_by_side, _one_call_each, _by_month, _on_a_second_axis,
    lambda ax: (ax.bar(_YEARS, np.arange(8) + 1.0, color='0.85'), ax.invert_xaxis()) and (_YEARS, np.full(8, 0.7)),
    lambda ax: (ax.bar(_YEARS, 5, align='edge', color='0.85'), (_YEARS, np.full(8, 4.9)))[1]],
    ids=['contributions', 'side by side', 'one call each', 'by month', 'second axis', 'inverted', 'from the edge'])
def test_a_line_over_bars_is_named_past_the_last_bar(bars, side):
    """Level with its end, as past a marker. The line ends in the middle of
    the bar, whole in the panel: the name began there, was printed across the
    bar's edge, and was refused for it or sent far from its line."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.5))
    x, y = bars(ax)
    ax.plot(x, y, color='k', marker='o', ms=4, label='growth')
    ax.tick_params(labelleft=False)
    name, = ft.label_lines(ax, side=side)
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 0.6)
        assert [f for f in ft.collisions(fig) if f[1] != 'text/text'] == []
        box = _text_box(name, fig)
        end = ax.transData.transform(matplotlib.dates.date2num(name.xy) if isinstance(name.xy[0], dt.date) else name.xy)
        assert abs((box.y0 + box.y1) / 2 - end[1]) < 0.55 * box.height
        drawn = [r.get_window_extent() for a in fig.axes for c in a.containers for r in c]
        white = box.x0 - max(b.x1 for b in drawn) if side == 'right' else min(b.x0 for b in drawn) - box.x1
        assert 2 < white * 72 / fig.dpi < 8
        before = _where(fig)
        fig.canvas.draw()
        np.testing.assert_allclose(_where(fig), before, atol=0.5)
    plt.close(fig)


def test_bars_a_line_does_not_end_at_leave_its_name_where_it_was():
    """One that stops a bar earlier, or runs past them all, is named beside
    its end, as over no bars; `x` stands; bars that lie along x have no last
    one; and a limit that cuts the bar ends it."""
    ft.setup()
    flat = np.full(8, 9.0)
    for bars, x, kw, ends in (
            (lambda ax: ax.bar(_YEARS, 5), _YEARS[:7], {}, 2023),
            (lambda ax: ax.bar(_YEARS[:5], 5), _YEARS, {}, 2024),
            (lambda ax: ax.bar(_YEARS, 5), _YEARS, {'x': 2024.1}, 2024.1),
            (lambda ax: ax.barh(np.arange(8), _YEARS - 2000, left=2000), _YEARS, {}, 2024),
            (lambda ax: (ax.bar(_YEARS, 5), ax.set_xlim(2016, 2024)), _YEARS, {}, 2024)):
        fig, ax = plt.subplots(figsize=(5.9, 3.5))
        bars(ax)
        ax.plot(x, flat[:len(x)], color='k', label='growth')
        name, = ft.label_lines(ax, **kw)
        fig.canvas.draw()
        start = ax.transAxes.inverted().transform(_text_box(name, fig).get_points())[0, 0]
        assert start == pytest.approx(_measure._x_frac(ax, ends) + _label_lines._LABEL_GAP, abs=0.003)
        plt.close(fig)


@pytest.mark.parametrize('side', ['right', 'left'])
def test_points_at_a_single_x_are_labelled_whatever_the_year(side):
    """The panel's end went to the point itself, which rounding put in or
    out of the limits, year by year."""
    ft.setup()
    for year in range(2000, 2030):
        fig, ax = plt.subplots()
        ax.plot([year], [1], 'o', label='A')
        ax.plot([year], [2], 's', label='B')
        ax.tick_params(labelleft=False)
        ft.label_lines(ax, side=side)
        fig.canvas.draw()
        left, right = ax.get_xlim()
        assert left < year - 50 and right > year + 50   # the room matplotlib gives a single point
        plt.close(fig)
    fig, ax = plt.subplots()   # beside data with a span, the panel ends past the points
    ax.scatter(np.arange(2000, 2021), np.arange(21))
    ax.plot([2020], [5], 'o', color='C1', label='A')
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    assert 2020.1 < ax.get_xlim()[1] < 2020.5
    plt.close(fig)


def test_room_for_a_rules_label_cuts_nothing_off_under_an_equal_aspect(tmp_path):
    """Matplotlib took the room made at the top back from both ends, at each
    draw, and the bottom of the data with it."""
    ft.setup()
    x = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    ax.scatter(x, x ** 1.3, s=10)
    ft.refline(ax, 1.05, 'cap')
    ax.axis('equal')
    for width in (5.9, 4.1, 5.9):
        fig.set_size_inches(width, width * 0.61)
        for _ in range(3):
            assert _limits(fig, ax)[2] < 0
    plt.close(fig)


@pytest.mark.parametrize('draw', [
    lambda ax, t: (ax.plot(t, np.exp(0.08 * (t - 1960))), ax.set_yscale('log'),
                   ft.shade(ax, 2012, 2019, 'Euro crisis')),
    lambda ax, t: (ax.hist(np.random.default_rng(1).normal(size=5000), 40, color='0.75'),
                   ft.refline(ax, 0, 'cutoff', axis='x')),
    lambda ax, t: (ax.bar(t, 100 + 3 * np.sin(t), color='0.75'),
                   ft.shade(ax, 2007.5, 2012.5, 'crisis years')),
    lambda ax, t: (ax.plot(t, 0 * t, 'o', color='0.4'), ax.plot(t, 0 * t + 1, 'o', ms=9, color='0.4'),
                   ft.shade(ax, 2007.5, 2012.5, 'crisis years')),
], ids=['a log axis', 'a histogram', 'bars', 'markers'])
def test_a_label_gets_its_room_over_whatever_is_drawn(draw, tmp_path):
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    draw(ax, np.arange(1960, 2021))
    assert len(ft.save(fig, tmp_path / 'f')) == 2
    ax.set_ylim(auto=True)
    before = ax.get_ylim()[1]
    ax.autoscale_view()
    assert before >= ax.get_ylim()[1]
    plt.close(fig)


def test_label_lines_leaves_the_limits_of_an_equal_aspect(tmp_path):
    ft.setup()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 2], label='series')
    ax.axis('equal')
    ft.label_lines(ax)
    first = _limits(fig, ax)
    assert first[0] < 0 and first[1] > 1 and _limits(fig, ax) == first
    ft.save(fig, tmp_path / 'f')
    plt.close(fig)


def test_labels_are_placed_in_subfigures_at_every_draw():
    ft.setup()
    fig = plt.figure(figsize=(9, 4))
    left, right = fig.subfigures(1, 2)
    ax = left.subplots()
    x = np.linspace(2000, 2020, 200)
    ax.plot(x, np.tile([0, 1], 100))
    ax.set_xticks([2000, 2010, 2020])
    ft.refline(ax, 2008, 'reform', axis='x')   # raises the top, by the whole figure's size
    other = right.subplots()
    other.plot([2000, 2020], [0, 10], label='series')
    ft.label_lines(other)
    other.plot([2000, 2030], [0, 5], color='0.6')
    assert ft.collisions(fig) == []
    assert _limits(fig, other)[1] == pytest.approx(2030.36)
    plt.close(fig)


@pytest.mark.parametrize('name', [
    lambda ax: ft.shade(ax, 2007, 2010, 'recession'),
    lambda ax: ft.refline(ax, 2007, 'reform', axis='x'),
], ids=['shade', 'vertical rule'])
def test_room_for_a_label_over_dense_data_is_what_the_label_takes(name, tmp_path):
    """Measured on limits matplotlib had not yet autoscaled, the room asked
    for made the axis up to 25 times as tall as the data. And it is asked for
    again when a series drawn later takes it away, as often as that happens."""
    ft.setup()
    t = np.arange(1990, 2020, 1 / 12)
    for seed in range(4):
        y = np.random.default_rng(seed).normal(0, 5, len(t))
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        ax.plot(t, y)
        name(ax)
        for level in (0, 5, -5):
            assert ft.collisions(fig) == []
            assert _limits(fig, ax)[3] < y.max() + 0.35 * np.ptp(y)
            ax.plot(t[:24], 0 * t[:24] + level, color='0.6')
        ft.save(fig, tmp_path / str(seed))
        plt.close(fig)


@pytest.mark.parametrize('aspect', [0.3, 0.34, 0.375, 0.42])
def test_a_vertical_rules_name_has_room_over_dense_data_in_a_short_slide(aspect, tmp_path):
    """A name that is a tenth of the panel tall fits no place near the top of
    the rule: the room was made above the first place it was tried in, not
    above the first it fits in, and the slide was refused."""
    ft.setup()
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 8 * aspect))
    ax.scatter(rng.uniform(0, 10, 800), rng.uniform(1, 11, 800), s=12)
    ft.refline(ax, 5, 'reform', axis='x')
    fig.canvas.draw()
    ft.save(fig, tmp_path / 'f')
    plt.close(fig)


def _reform(ax):
    return ft.refline(ax, 2012, 'Reform', axis='x')[1], ft.shade(ax, 2012, 2016, 'Post-reform')[1]


def _crises(ax, many=2):
    return tuple(ft.shade(ax, a, b, name)[1] for a, b, name in (
        (2006, 2009, 'Great Recession'), (2009.2, 2012, 'Euro crisis'), (2012.2, 2015, 'Troika years'))[:many])


@pytest.mark.parametrize('draw', [
    lambda ax, x, y: ax.plot(x, y),
    lambda ax, x, y: (ax.plot(x, np.exp(y)), ax.set_yscale('log')),
    lambda ax, x, y: ax.bar(x, y + 1),
    lambda ax, x, y: ax.plot(x, y, 'o', ms=7),
    lambda ax, x, y: ax.scatter(np.tile(x, 40) + np.linspace(-1, 1, 1000), np.linspace(0, 7919, 1000) % 1, s=6),
    lambda ax, x, y: (ax.plot(x, y), ax.invert_xaxis())],
    ids=['line', 'log', 'bars', 'markers', 'dense scatter', 'inverted'])
@pytest.mark.parametrize('names, height', [
    (_reform, 3.5), (_reform, 1.9), (functools.partial(_crises, many=3), 3.5), (_crises, 1.9)],
    ids=['rule and period', 'rule and period, short', 'three periods', 'two periods, short'])
def test_names_side_by_side_at_the_top_go_one_below_another(names, height, draw):
    """The room was made above the first place a name was tried in, where the
    name of the rule or period beside it stood and stayed, so it was printed
    over that one and the figure refused."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, height))
    x = np.arange(2000, 2025)
    draw(ax, x, np.minimum(x - 2000, 12) + np.sin(x))
    made = names(ax)
    for scale in (1, 4.1 / 5.9, 1):
        fig.set_size_inches(5.9 * scale, height * scale)
        assert ft.collisions(fig) == []
        assert all(ax.bbox.y0 < b.y0 and b.y1 < ax.bbox.y1 for b in (_text_box(t, fig) for t in made))
        before = _where(fig)
        fig.canvas.draw()
        np.testing.assert_allclose(_where(fig), before, atol=0.5)
    plt.close(fig)


def _over(ax, label, *band):
    """The sides of a label, and the middle of what shows of a band, in
    fractions of the panel width."""
    box = _measure._box(label, ax.figure.canvas.get_renderer(), ax.transAxes.inverted())
    shown = np.clip([_measure._x_frac(ax, x) for x in band], 0, 1)
    return box.x0, box.x1, shown.mean()


@pytest.mark.parametrize('invert', [False, True])
@pytest.mark.parametrize('where', ['auto', 0.5])
@pytest.mark.parametrize('first', [True, False], ids=['shaded first', 'shaded last'])
def test_a_shaded_periods_name_stands_over_what_shows_of_the_period(invert, where, first):
    """At the middle of the whole period, a forecast shaded to 2030 was named
    in the margin, among the names of the series."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    x = np.arange(2000, 2021)
    if invert:   # the panel then ends on the right at 2000, and the period shows whole
        ax.invert_xaxis()
    ax.plot(x, 1 + 0.02 * (x - 2000), label='share')
    if first:
        _, name = ft.shade(ax, 2015, 2030, 'forecast', where=where)
    (end,) = ft.label_lines(ax)
    if not first:
        _, name = ft.shade(ax, 2015, 2030, 'forecast', where=where)
    for width in (5.9, 4.1, 5.9):
        fig.set_size_inches(width, width * 0.6)
        assert ft.collisions(fig) == []
        left, right, middle = _over(ax, name, 2015, 2030)
        assert 0 <= left and right <= 1 and (left + right) / 2 == pytest.approx(middle, abs=2e-3)
        assert end.get_position()[1] == pytest.approx(1 if invert else 1.4, abs=0.01)   # nothing in its way
        fig.canvas.draw()
        assert _over(ax, name, 2015, 2030)[:2] == pytest.approx((left, right), abs=1e-4)
    plt.close(fig)


def test_a_shaded_periods_name_follows_limits_scales_and_units():
    days = [dt.date(y, 1, 1) for y in range(2000, 2021)]
    for x, band, change in (
            (np.arange(2000, 2021), (1990, 2005), lambda ax: ax.set_xlim(2000, 2020)),
            (np.arange(2000, 2021), (1900, 2100), lambda ax: ax.set_xlim(2000, 2020)),
            (days, (days[12], dt.date(2040, 1, 1)), lambda ax: ax.set_xlim(days[0], days[-1])),
            ([f'c{i}' for i in range(21)], ('c2', 'c15'), lambda ax: ax.set_xlim(10, 20)),
            (np.geomspace(1, 1000, 21), (6.5, 155), lambda ax: ax.set_xscale('log')),
            (np.geomspace(1, 1000, 21), (0, 20), lambda ax: (ax.set_xscale('log'), ax.set_xlim(1, 1000))),
            (np.geomspace(1, 1000, 21), (-1, 20), lambda ax: (ax.set_xscale('log', nonpositive='mask'),
                                                              ax.set_xlim(1, 1000)))):
        ft.setup()
        fig, ax = plt.subplots()
        ax.plot(x, np.linspace(1, 1.1, 21))
        _, name = ft.shade(ax, *band, 'crisis')
        change(ax)
        fig.canvas.draw()
        assert {'label/area', 'label/line'}.isdisjoint(_kinds(fig))
        at = [float(np.ravel(ax.convert_xunits(v))[0]) for v in band]
        if at[0] <= 0 and ax.get_xscale() == 'log':
            at[0] = 1
        left, right, middle = _over(ax, name, *at)
        assert (left + right) / 2 == pytest.approx(middle, abs=2e-3)
        plt.close(fig)


def test_a_shaded_periods_name_keeps_inside_the_panel_or_is_reported():
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    ax.plot([2000, 2020], [1, 2])
    ax.set_xlim(2000, 2020)
    _, name = ft.shade(ax, 2019, 2020, 'pandemic')
    assert ft.collisions(fig) == []
    left, right, _ = _over(ax, name, 2019, 2020)
    assert right == pytest.approx(1, abs=0.003) and left > 0.8
    plt.close(fig)
    for band, side in (((1985, 1995), 0), ((2025, 2030), 1)):
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        ax.plot([2000, 2020], [1, 1.1])
        ax.set_xlim(2000, 2020)
        _, name = ft.shade(ax, *band, 'gone')
        (_, kind, says), = ft.collisions(fig)
        assert kind == 'label/area' and "'gone'" in says and 'nothing of which shows' in says
        assert _over(ax, name, *band)[side] == pytest.approx(side, abs=0.003)
        ax.set_xlim(1980, 2035)   # in view, it is named like any other
        assert ft.collisions(fig) == []
        plt.close(fig)


def test_names_inside_get_their_room_back_from_a_later_series():
    ft.setup()
    x = np.arange(2000, 2021)
    fig, ax = plt.subplots(figsize=(5.9, 2.6))
    for k, name in enumerate(('one', 'two', 'three')):
        ax.plot(x, np.where(x % 2, 0, 1) + k, label=name)
    ft.label_lines_inside(ax)
    for level in (0.5, 1.5, 2.5):
        assert not [f for f in ft.collisions(fig) if f[1] == 'label/place']
        ax.plot([2000, 2001], [level, level], color='0.8', zorder=0)
    plt.close(fig)


def test_shared_panels_end_where_the_longest_does_whichever_is_labelled_first():
    ft.setup()
    fig, axes = ft.panels(2, sharex=True)
    for ax, start, stop in zip(axes, (2000, 1980), (2030, 2020), strict=True):
        x = np.arange(start, stop + 1)
        ax.plot(x, x * 0.1, label='series')
        ft.label_lines(ax)
    left, right, *_ = _limits(fig, axes[0])
    assert left <= 1980 and 2030 <= right < 2031
    label = axes[0].texts[0]   # as far from its line's end as on a panel of its own
    gap = _measure._x_frac(axes[0], label.get_position()[0]) - _measure._x_frac(axes[0], 2030)
    assert gap == pytest.approx(_label_lines._LABEL_GAP, abs=1e-6)
    plt.close(fig)


# --- the files show what was checked ------------------------------------------

def test_the_files_show_every_label_where_the_check_passed_it(tmp_path, monkeypatch):
    """Text measures a little wider or narrower in the PDF's renderer and at
    a PNG's resolution than on screen. Placed again while a file is written,
    a label near its wrapping width breaks otherwise there, and the labels
    around it move to places no check has seen."""
    ft.setup()
    names = ['Portugal', 'Less than high school', 'Some college', 'Own-account workers',
             'Northern Europe', 'High school graduates', 'Public administration']
    seen, plain = [], matplotlib.figure.Figure.savefig

    def places(fig):
        return [(t.get_text(), t.get_position(), t.xy) for ax in fig.axes for t in ax.texts]

    def spy(self, *args, **kw):
        before = places(self)
        plain(self, *args, **kw)
        seen.append(places(self) == before)

    monkeypatch.setattr(matplotlib.figure.Figure, 'savefig', spy)
    rng = np.random.default_rng(3)
    for i in range(6):
        fig, ax = plt.subplots(figsize=(5.9, 3.0))
        for name in rng.choice(names, 3, replace=False):
            ax.plot(range(2000, 2021), np.cumsum(rng.normal(size=21)), label=name)
        ft.refline(ax, 0, '2000 level')
        ft.label_lines(ax)
        with contextlib.suppress(RuntimeError):   # no clear stretch left for the rule's label
            ft.save(fig, tmp_path / str(i), png=150, targets=('paper',))
        plt.close(fig)
    assert len(seen) >= 6 and all(seen)


def _heatmap(rows):
    """A square matrix with a number in each cell and a colour bar."""
    cells = np.random.default_rng(0).uniform(0, 1, (len(rows), len(rows)))
    fig, ax = plt.subplots()
    image = ax.imshow(cells, cmap='Blues')
    ax.grid(False)
    ax.set_xticks(range(len(rows)), [f'Q{i + 1}' for i in range(len(rows))])
    ax.set_yticks(range(len(rows)), rows)
    for (i, j), share in np.ndenumerate(cells):
        ax.text(j, i, f'{share:.1f}', ha='center', va='center')
    fig.colorbar(image, label='Share')
    return fig


def _surface():
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    x, y = np.meshgrid(np.arange(5), np.arange(5))
    ax.plot_surface(x, y, x * y)
    ax.set_zlabel('Output')
    return fig


def _panel_boxes(fig):
    return np.array([ax.get_position().extents for ax in fig.axes])


@pytest.mark.parametrize('draw', [
    lambda: _heatmap(['Primary', 'Secondary', 'Post-secondary', 'Tertiary']),
    lambda: _heatmap(['Bottom', '2nd', '3rd', '4th', 'Top']), _surface], ids=['rows', 'longer first', '3D'])
def test_the_check_waits_for_a_layout_that_shows_every_name(draw, tmp_path):
    """Constrained layout takes several draws beside a panel with an equal
    aspect: after the first, the name of a row ran off the figure, and it was
    refused for that, though the file would have shown it whole."""
    ft.setup()
    for width in (5.9, 4.1):
        fig = draw()
        fig.set_size_inches(width, width * 0.75)
        assert ft.collisions(fig) == []
        plt.close(fig)
    fig = draw()
    ft.save(fig, tmp_path / 'f')
    assert (tmp_path / 'f_slides.pdf').exists()
    plt.close(fig)


@pytest.mark.parametrize('draw', [lambda: _heatmap(['Bottom', '2nd', '3rd', '4th', 'Top']),
                                  lambda: _crowded_figure()], ids=['heatmap', 'lines'])
def test_a_check_leaves_the_figure_drawn_as_it_checked_it(draw):
    """The draws that only measure leave the picture and the labels alone."""
    ft.setup()
    fig = draw()
    fig.set_size_inches(4.1, 3.0)
    ft.collisions(fig)
    shown, places = np.asarray(fig.canvas.buffer_rgba()).astype(float), _where(fig)
    fig.canvas.draw()
    assert np.abs(np.asarray(fig.canvas.buffer_rgba()) - shown).mean() < 1 < np.ptp(shown)
    np.testing.assert_allclose(_where(fig), places, atol=0.5)
    plt.close(fig)


def _never_still():
    """Two panels with an equal aspect whose layout moves at every draw."""
    r = np.random.default_rng(29)
    fig, axes = plt.subplots(1, 2)
    for ax in axes:
        ax.scatter(r.normal(size=20), r.normal(size=20))
        ax.set_aspect('equal')
    return fig


@pytest.mark.parametrize('draw', [_never_still, lambda: _heatmap(['Bottom', '2nd', '3rd', '4th', 'Top']),
                                  lambda: _crowded_figure()], ids=['never still', 'heatmap', 'lines'])
def test_the_files_have_the_panels_where_the_check_saw_them(draw, tmp_path, monkeypatch):
    """Writing a file ran the layout once more, in the file's own measures of
    the text, which moved every panel a little and some by several points."""
    ft.setup()
    fig = draw()
    checked, written, savefig = [], [], matplotlib.figure.Figure.savefig
    monkeypatch.setattr(importlib.import_module('figtools._save'), 'collisions',
                        lambda fig: [ft.collisions(fig), checked.append(_panel_boxes(fig))][0])
    monkeypatch.setattr(matplotlib.figure.Figure, 'savefig',
                        lambda fig, *args, **kw: [savefig(fig, *args, **kw), written.append(_panel_boxes(fig))][0])
    engine = fig.get_layout_engine()
    ft.save(fig, tmp_path / 'f', png=200)
    assert len(written) == 2 * len(checked) == 4
    for k, boxes in enumerate(written):
        np.testing.assert_allclose(boxes, checked[k // 2], atol=1e-9)
    assert fig.get_layout_engine() is engine
    plt.close(fig)


# --- text over text -----------------------------------------------------------

def _texts_reported(fig):
    return [what for _, kind, what in ft.collisions(fig) if kind == 'text/text']


def test_collisions_reports_tick_labels_and_titles_printed_over_each_other():
    ft.setup()
    fig, ax = plt.subplots(figsize=(2.0, 1.6))
    ax.plot(['2010q1', '2011q1', '2012q1', '2013q1'], [1, 2, 3, 4])
    assert _texts_reported(fig) == ["'2010q1' over '2011q1'", "'2011q1' over '2012q1'",
                                    "'2012q1' over '2013q1'"]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6))
    axes[0].set_title('Entry by unemployed founders')
    axes[1].set_title('Exit')
    assert _texts_reported(fig) == ["'Entry by unemployed founders' over 'Exit'"]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6))
    axes[0].set_xlabel('% rehired within 6 months')
    axes[1].set_xlabel('years since the start')
    assert _texts_reported(fig) == ["'% rehired within 6 months' over 'years since the start'"]
    fig, ax = plt.subplots()
    ax.set_title('A title', loc='center')
    ax.text(0.5, 1.02, 'a note', transform=ax.transAxes, ha='center')
    fig.text(0.5, 0.5, 'across')
    fig.text(0.5, 0.5, 'the middle')
    assert set(_texts_reported(fig)) == {"'a note' over 'A title'", "'across' over 'the middle'"}
    plt.close('all')


@pytest.mark.parametrize('turn', [30, 45, 90, -40])
def test_slanted_tick_labels_that_do_not_touch_are_not_reported(turn):
    """The upright boxes around neighbouring slanted labels overlap, though
    the labels run clear of each other."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.bar(['Manufacturing', 'Construction', 'Accommodation', 'Transport', 'Services'], [1, 2, 3, 2, 1])
    plt.setp(ax.get_xticklabels(), rotation=turn, ha='right' if turn > 0 else 'left',
             rotation_mode='anchor')
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.get_xticklabels()]
    assert turn == 90 or any(a.overlaps(b) for a, b in pairwise(boxes))
    assert _texts_reported(fig) == []
    plt.close(fig)


_NAMES = ['Trade', 'Manufacturing', 'Construction', 'Services', 'Energy', 'Agriculture',
          'Transport and storage', 'Health', 'Education', 'Industry']


@pytest.mark.parametrize('width', [5.9, 4.1])
@pytest.mark.parametrize('draw', [
    lambda ax: ax.bar(_NAMES[:5], range(5)),
    lambda ax: ax.bar([('\n' if i % 2 else '') + n for i, n in enumerate(_NAMES[:5])], range(5)),
    lambda ax: ax.set_xticks(range(10), range(2000, 2010)),
    lambda ax: ax.set_xticks(range(16), range(2000, 2016)),
    lambda ax: ax.set_xticks(range(28), range(2000, 2028), rotation=90),
    lambda ax: ax.set_xticks(range(9), _NAMES[:9], rotation=45, ha='right'),
    lambda ax: ax.set_xticks(range(12), [f'Q{i % 4 + 1}' + f'\n{2015 + i // 4}' * (i % 4 == 0)
                                         for i in range(12)]),
    lambda ax: ft.dotplot(ax, [f'{n} {i}' for i in range(2) for n in _NAMES], range(20)),
    lambda ax: ft.dotplot(ax, [f'{n} {i}' for i in range(3) for n in _NAMES], range(30)),
], ids=['names', 'staggered names', 'ten years', 'sixteen years', 'upright years', 'slanted names',
        'quarters over years', 'twenty rows', 'thirty rows'])
def test_text_over_text_is_reported_where_the_letters_share_ink(draw, width):
    """The check goes by boxes; what it is about is letters on letters. Each
    text is drawn on a canvas of its own and the canvases are compared.
    Years with no space left between them share no ink and cannot be read
    either, so what is reported has letters within three pixels of others,
    less than the narrowest space between two words."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(width, 0.62 * width))
    draw(ax)
    ax.set_title('A title')
    reported = _texts_reported(fig)
    ink = []
    for _, text in _check._drawn_texts(fig):
        if text.get_visible() and text.get_text().strip():
            canvas = matplotlib.backends.backend_agg.RendererAgg(
                int(fig.bbox.width), int(fig.bbox.height), fig.dpi)
            text.draw(canvas)
            ink.append(np.asarray(canvas.buffer_rgba())[..., 3] > 127)
    assert len(ink) > 5

    def shared(apart):
        """The most pixels two texts share when one is moved up to `apart`
        sideways, a single row of them, where letters touch, apart."""
        both = [a & np.roll(b, k, axis=1) for a, b in combinations(ink, 2)
                for k in range(-apart, apart + 1)]
        return max(int(m.sum()) for m in both if apart or m.any(axis=1).sum() != 1)

    if reported:
        assert shared(3) > 0, reported
    else:
        assert shared(0) <= 3
    plt.close(fig)


def test_text_that_is_not_drawn_is_over_nothing():
    """Hidden, without a colour, on an axis switched off, or annotating a
    point outside the panel, which matplotlib leaves out."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot(['2010q1', '2011q1', '2012q1', '2013q1'], [1, 2, 3, 4])
    note = ax.annotate('left out', xy=(1, 2.5))
    fig.canvas.draw()

    def over(text):
        """A figure text where `text` stands."""
        box = text.get_window_extent().transformed(fig.transFigure.inverted())
        return fig.text(box.x0, box.y0, 'shown')

    tick = ax.get_xticklabels()[0]
    first, second = over(note), over(tick)
    assert sorted(_texts_reported(fig)) == ["'shown' over '2010q1'", "'shown' over 'left out'"]
    ax.axis('off')
    assert _texts_reported(fig) == ["'shown' over 'left out'"]
    second.remove()
    ax.set_xlim(1.2, 3)   # the point annotated is no longer in the panel
    first.set_position((ax.transData - fig.transFigure).transform((1, 2.5)))
    assert _texts_reported(fig) == []
    note.set_annotation_clip(False)   # drawn all the same
    assert _texts_reported(fig) == ["'shown' over 'left out'"]
    note.remove()
    ax.axis('on')
    first.set_visible(False)
    fig.text(0.5, 0.5, 'shown')
    unseen = fig.text(0.5, 0.5, 'unseen')
    assert _texts_reported(fig) == ["'shown' over 'unseen'"]
    for hide in (lambda: unseen.set_alpha(0), lambda: (unseen.set_alpha(None), unseen.set_color('none'))):
        hide()
        assert _texts_reported(fig) == []
    plt.close(fig)


def _corner(ax, y, **scale):
    """Both axes start at a labelled tick, in the panel's corner."""
    ax.set(**scale)
    ax.set_xlim(2000 if not scale else 1, 2020 if not scale else 1e4)
    ax.set_ylim(*y)


@pytest.mark.parametrize('draw', [
    lambda ax: (_corner(ax, (1000, 5000)), ax.yaxis.set_major_formatter('{x:,.0f}')),
    lambda ax: (_corner(ax, (1000, 5000)), ax.yaxis.set_major_formatter(r'\${x:,.0f}')),
    lambda ax: _corner(ax, (1e-4, 1), xscale='log', yscale='log'),
    lambda ax: ax.set_xticks(range(5), ['Gypsum', 'Paper', 'Glass', 'Quarry', 'Jute']),
], ids=['thousands', 'dollars', 'powers of ten', 'letters with tails'])
@pytest.mark.parametrize('width', [5.9, 4.1])
def test_labels_that_meet_only_by_their_boxes_are_not_reported(draw, width):
    """The room for a comma's tail lies under every digit of 1,000, and that
    for an exponent over the whole of 10⁰."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(width, 0.61 * width))
    draw(ax)
    assert _texts_reported(fig) == []
    plt.close(fig)


@pytest.mark.parametrize(('width', 'years', 'reported'), [
    (4.1, 11, True), (5.9, 16, True), (4.1, 9, False), (5.9, 13, False)])
def test_years_with_no_space_between_them_are_reported(width, years, reported):
    ft.setup()
    fig, ax = plt.subplots(figsize=(width, 0.61 * width))
    ax.set_xticks(range(years), range(2000, 2000 + years))
    ax.set_yticks([])
    assert bool(_texts_reported(fig)) == reported
    plt.close(fig)


@pytest.mark.parametrize(('one', 'other'), [('0', '1'), ('1', '4'), ('−1', '0'), ('0', '5')])
def test_short_numbers_printed_over_each_other_are_reported(one, other):
    """The strokes of two digits half over one another cross in a pixel or
    two, so that by the strokes alone such a pair passed or not by chance."""
    ft.setup()
    fig = plt.figure(figsize=(4, 3))
    fig.text(0.5, 0.5, one, ha='right')
    upper = fig.text(0.5, 0.5, other, ha='right')
    size = 10.5 / 72 / 3   # the type size as a share of the figure's height
    for apart in np.arange(0, 0.51, 0.05):
        upper.set_y(0.5 + apart * size)
        assert _texts_reported(fig), apart
    for apart in np.arange(0.95, 1.2, 0.05):
        upper.set_y(0.5 + apart * size)
        assert _texts_reported(fig) == [], apart
    plt.close(fig)


def test_words_that_bring_their_own_spaces_are_not_run_together():
    """A title in several colours is written in pieces: texts that each end
    in a space, or a row of them packed in one box."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    ax.set_xticks([1, 2, 3], ['  one', '  two', '  three'])
    at = 0.3
    for words, color in (('Men ', 'C0'), ('and ', 'k'), ('women', 'C1')):
        piece = fig.text(at, 0.94, words, color=color)
        at += piece.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
    fig.add_artist(AnchoredOffsetbox(
        loc='center', frameon=False, bbox_to_anchor=(0.5, 0.5), bbox_transform=fig.transFigure,
        child=HPacker(children=[TextArea(w) for w in ('Men', 'and', 'women')], pad=0, sep=0)))
    assert _texts_reported(fig) == []
    fig.text(at, 0.94, 'too')   # no space before it
    assert _texts_reported(fig) == ["'women' over 'too'"]
    plt.close(fig)


def test_ticks_and_notes_that_are_not_drawn_are_not_measured():
    """A tick hidden whole keeps labels that say they are visible, and a
    note at a point outside the panel is left out by matplotlib."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    ax.bar(range(2000, 2021), range(21))
    ax.set_xticks(range(2000, 2021))
    for i, tick in enumerate(ax.xaxis.get_major_ticks()):
        tick.set_visible(i % 5 == 0)
    for x in range(2000, 2021):
        ax.annotate(f'year {x}', (x, 5), xytext=(3, 30), textcoords='offset points')
        ax.text(x, 5, f'{x}', clip_on=True)
    ax.set_xlim(2009.5, 2010.5)
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_axes_laid_over_others_print_the_shared_labels_once():
    ft.setup()
    fig = plt.figure(figsize=(5.9, 3.6))
    a = fig.add_subplot(111)
    b = fig.add_subplot(111, sharex=a, frameon=False)
    a.plot([2000, 2010], [0, 10])
    b.plot([2000, 2010], [0, 100])
    b.yaxis.tick_right()
    b.grid(False)
    assert _texts_reported(fig) == []
    fig.text(0.5, 0.5, 'one')
    fig.text(0.501, 0.5, 'one')   # not the same place
    assert _texts_reported(fig) == ["'one' over 'one'"]
    plt.close(fig)


def test_insets_secondary_axes_and_subfigures_are_read():
    ft.setup()

    def secondary(step):
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        ax.plot(range(10), label='series')
        ft.label_lines(ax)
        ft.refline(ax, 4, 'average')
        top = ax.secondary_xaxis('top', functions=(lambda x: x * 1e3, lambda x: x / 1e3))
        top.set_xticks(np.arange(0, 9001, step))
        return fig

    def inset(step):
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        ax.plot(range(10))
        small = ax.inset_axes([0.1, 0.6, 0.3, 0.3])
        small.plot([2000, 2020], [0, 1])
        small.set_xticks(range(2000, 2021, step))
        return fig

    def subfigures(words):
        fig = plt.figure(figsize=(5.9, 3))
        for sub in fig.subfigures(1, 2):
            sub.subplots().plot(range(10))
            sub.suptitle(words)
        return fig

    for make, clear, crowded in ((secondary, 3000, 500), (inset, 10, 2),
                                 (subfigures, 'Wages', 'Employment in all manufacturing firms')):
        fig = make(clear)
        assert ft.collisions(fig) == []
        plt.close(fig)
        fig = make(crowded)
        assert _texts_reported(fig)
        plt.close(fig)


def test_a_text_over_the_foot_of_an_equation_is_reported():
    ft.setup()
    fig = plt.figure(figsize=(5.9, 3.6))
    fig.text(0.2, 0.5, r'$\sum_{i=1}^{N} \frac{y_i}{N_i}$')
    below = fig.text(0.2, 0.5 - 5 / 72 / 3.6, 'mean of the N', va='top')
    assert len(_texts_reported(fig)) == 1
    below.set_y(0.5 - 14 / 72 / 3.6)
    assert _texts_reported(fig) == []
    plt.close(fig)


def test_the_labels_of_a_3d_axis_are_measured():
    ft.setup()
    fig = plt.figure(figsize=(4.1, 3))
    ax = fig.add_subplot(projection='3d')
    ax.scatter(*(np.random.default_rng(0).normal(size=(3, 50)) * 1e6))
    ax.ticklabel_format(style='plain')
    ax.set_zlabel('Consumption')
    assert any("'Consumption' over" in what for what in _texts_reported(fig))
    plt.close(fig)


def test_a_line_whose_label_was_cleared_is_reported_as_unlabelled():
    """`set_label('')` or `set_label(None)` is how one drops a line from a
    legend."""
    ft.setup()
    for label in ('', None):
        fig, ax = plt.subplots()
        line, = ax.plot([0, 1], [0, 1], label='series')
        ax.text(0.5, 0.5, 'note', ha='center', va='center')
        line.set_label(label)
        assert "'note' over the 'unlabelled' line" in [what for _, _, what in ft.collisions(fig)]
        plt.close(fig)


@pytest.mark.parametrize('name', ['BASE_SIZE', 'GREY', 'PALETTE', 'TARGET_WIDTHS'])
def test_a_constant_given_a_new_value_says_so(name, tmp_path, monkeypatch):
    """The functions read it where it is defined, so the new value would be
    ignored; an entry changed in place is what they read."""
    before = getattr(ft, name)
    with pytest.raises(AttributeError, match=f'figtools.{name} cannot be given a new value: '):
        setattr(ft, name, None)
    assert getattr(ft, name) is before
    if name == 'TARGET_WIDTHS':
        ft.setup()
        monkeypatch.setitem(ft.TARGET_WIDTHS, 'paper', 6.2)
        fig = _small_figure()
        ft.save(fig, tmp_path / 'f', targets=('paper',))
        assert 'file: f.pdf, 6.2 x ' in (tmp_path / 'f.digest.txt').read_text(encoding='utf-8')
        plt.close(fig)


def test_save_refuses_a_size_at_which_the_axis_runs_together(tmp_path):
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.0))
    ax.plot([f'{y}h{h}' for y in range(2006, 2010) for h in (1, 2)], range(8))
    ft.save(fig, tmp_path / 'f', targets=('paper',))
    with pytest.raises(RuntimeError, match=r"slides size.*\n.*text/text +'2006h1' over '2006h2'"):
        ft.save(fig, tmp_path / 'f')
    plt.close(fig)


# --- lines as they are drawn ----------------------------------------------------

def _hundred(**kw):
    """A panel from 0 to 100 along both axes, limits set by hand."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6), **kw)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    return fig, ax


def _note(ax, x, y, text='a note'):
    return ax.text(x, y, text, ha='center', va='center')


@pytest.mark.parametrize('missing', [
    lambda y, gone: np.where(gone, np.nan, y),
    lambda y, gone: np.ma.masked_where(gone, y),
    lambda y, gone: [None if g else v for v, g in zip(y, gone)],
], ids=['nan', 'masked', 'None'])
def test_a_label_may_stand_where_missing_values_break_a_line(missing):
    fig, ax = _hundred()
    x = np.arange(0, 101, 5)
    ax.plot(x, missing(np.full(21, 50.0), (x > 30) & (x < 70)), label='survey')
    _note(ax, 50, 50, 'no survey')
    assert ft.collisions(fig) == []
    _note(ax, 20, 50, 'on it')
    assert ft.collisions(fig) == [(0, 'label/line', "'on it' over the 'survey' line")]
    plt.close(fig)


@pytest.mark.parametrize('marker', ['', 'o'])
@pytest.mark.parametrize('where, on, off', [
    ('post', [(25, 10), (50, 50), (75, 90)], [(25, 50), (75, 50), (25, 90)]),
    ('pre', [(25, 90), (75, 50)], [(25, 50), (75, 70), (25, 10)]),
    ('mid', [(10, 10), (25, 50), (50, 90), (75, 70)], [(10, 50), (50, 50), (90, 75)])])
def test_a_line_drawn_in_steps_is_measured_step_by_step(where, on, off, marker):
    """Drawn and measured again each time: matplotlib forgets the steps of a
    line that carries markers once it has drawn it."""
    fig, ax = _hundred()
    ax.step([0, 50, 100], [10, 90, 50], where=where, marker=marker, label='tariff')
    note = _note(ax, 0, 0)
    for places, found in ((on, True), (off, False)):
        for place in places:
            note.set_position(place)
            fig.canvas.draw()
            assert ('label/line' in _kinds(fig)) == found, place
    plt.close(fig)


def test_what_is_switched_off_is_neither_reported_nor_dodged_nor_named():
    fig, ax = _hundred()
    ax.plot([0, 100], [20, 20], label='shown')
    gone = [ax.plot([0, 100], [50, 50], label='hidden')[0], ax.hlines([60], 0, 100), ax.axhline(70)]
    _note(ax, 50, 50)
    _note(ax, 50, 60)
    assert len(ft.collisions(fig)) == 2
    for a in gone:
        a.set_visible(False)
    assert ft.collisions(fig) == []
    assert [t.get_text() for t in ft.label_lines(ax)] == ['shown']
    with pytest.raises(ValueError, match='2 texts for 1 lines'):
        ft.label_lines_inside(ax, texts=['shown', 'hidden'])
    plt.close(fig)
    fig, ax = _hundred()
    ax.plot([0, 30], [90, 90], visible=False)
    ax.hlines([95], 0, 30).set_visible(False)
    ax.axhline(92, visible=False)
    entries = ft.key(ax, [('one', 'C0'), ('two', 'C1')])
    fig.canvas.draw()
    assert (entries[0].get_ha(), entries[0].get_va()) == ('left', 'top')
    plt.close(fig)


def test_a_line_ends_for_the_labels_where_the_panel_cuts_it_off():
    """A limit set by hand cuts a series that runs on: past it nothing is
    drawn for a label in the margin to keep clear of, unless the line is
    told to run past the panel's edge."""
    for clip_on, moved in ((True, False), (False, True)):
        fig, ax = _hundred()
        ax.plot([0, 100], [20, 50], label='named')
        ax.plot([0, 200], [20, 82], color='0.6', clip_on=clip_on)
        (name,) = ft.label_lines(ax)
        assert ft.collisions(fig) == []
        assert (abs(name.get_position()[1] - 50) > 1) == moved
        plt.close(fig)
    fig, ax = _hundred()
    ax.plot([0, 200], [0, 100])
    ft.label_last(ax, 100, 53, 'rising', 'C0')
    assert ft.collisions(fig) == []
    plt.close(fig)


def test_a_zero_on_a_log_axis_costs_no_more_than_another_value():
    """It stands hundreds of panels below the panel, and a path sampled all
    the way there and back made one check of a few such series take ten
    seconds."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    trade = np.exp(np.random.default_rng(0).normal(3, 1, 60))
    trade[1:50:2] = 0
    line, = ax.plot(trade, label='trade')
    bars = ax.bar(range(60), trade, color='0.9')
    ax.set_yscale('log')
    assert ft.collisions(fig) == []
    assert 1000 < len(_measure._curve(ax, line)) < 20000
    within = [(0, 0), (1, 1)]
    outline = ax.transAxes.inverted().transform(bars[0].get_transform().transform(bars[0].get_path().vertices))
    assert len(_measure._densify(outline, within=within)) < 1000
    plt.close(fig)


def test_cutting_a_path_to_a_box_moves_none_of_its_points():
    rng = np.random.default_rng(0)
    within = np.array([(0.0, 0.0), (1.0, 1.0)])
    for scale in (0.3, 1, 30):
        pts = 0.5 + rng.normal(0, scale, (200, 2))
        pts[rng.choice(200, 20)] = np.nan
        pts[50:60, 1] = pts[50, 1]      # level stretches, one of them along an edge
        pts[70:75, 0] = 1.0
        whole = _measure._densify(pts)
        cut = _measure._densify(pts, within=within)
        np.testing.assert_array_equal(cut, whole[((whole >= 0) & (whole <= 1)).all(axis=1)])
        runs = np.split(pts, np.flatnonzero(np.isnan(pts[:, 0])))
        parts = [_measure._densify(r[np.isfinite(r[:, 0])]) for r in runs]
        np.testing.assert_array_equal(whole, np.vstack(parts))


def test_a_rules_label_takes_the_gap_in_a_line():
    fig, ax = _hundred()
    x = np.arange(0, 101, 5)
    ax.plot(x, np.where((x > 10) & (x < 60), np.nan, 52))
    _, label = ft.refline(ax, 50, 'the target')
    assert ft.collisions(fig) == []
    box = _measure._box(label, fig.canvas.get_renderer(), ax.transAxes.inverted())
    assert 0.1 < box.x0 < box.x1 < 0.6
    plt.close(fig)


def test_strokes_are_measured_where_their_own_units_put_them():
    """`vlines` told to measure its ends by the panel draws a rule, which a
    label may cross and a key keeps off, as it does an `axvline`."""
    for tall, corner in ((1, 'right'), (0.3, 'left')):
        ft.setup()
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        ax.plot([0, 10], [0.1, 0.1], label='share')
        ax.set_ylim(0, 0.5)
        ax.vlines([0.5], 0, tall, transform=ax.get_xaxis_transform(), color='k')
        _note(ax, 0.5, 0.28)   # 0.3 of the panel, not of the data
        entries = ft.key(ax, [('wages of men', 'C0'), ('prices', 'C1')])
        assert ft.collisions(fig) == []
        assert entries[0].get_ha() == corner
        plt.close(fig)


def test_a_line_moved_some_points_off_its_data_is_a_line_all_the_same():
    from matplotlib.transforms import ScaledTranslation
    fig, ax = _hundred()
    up = ScaledTranslation(0, 20 / 72, fig.dpi_scale_trans)
    ax.plot([0, 100], [50, 50], transform=ax.transData + up, label='wages')
    ax.add_collection(matplotlib.collections.LineCollection([[(0, 20), (100, 20)]],
                                                            transform=ax.transData + up))
    for y, other in ((50, 'wages'), (20, 'unlabelled stroke')):
        note = _note(ax, 50, y)
        assert ft.collisions(fig) == []
        note.set_y(y + 100 * 20 / 72 / ax.get_window_extent().height * fig.dpi)
        assert ft.collisions(fig) == [(0, 'label/line', f"'a note' over the {other!r} line")]
        note.remove()
    plt.close(fig)


@pytest.mark.parametrize('draw', [
    lambda ax, x: ax.step(x, 30 + 20 * np.sin(x / 15), where='post', marker='s', label='stepped'),
    lambda ax, x: ax.plot(x, np.where((x > 40) & (x < 60), np.nan, 40), label='broken')], ids=['steps', 'gap'])
@pytest.mark.parametrize('place', [ft.label_lines, ft.label_lines_inside])
def test_steps_and_gaps_leave_the_names_where_they_are_from_draw_to_draw(draw, place):
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    x = np.arange(0, 101, 10.0)
    draw(ax, x)
    ax.plot(x, 80 - 0.1 * x, label='other')
    place(ax)
    for width in (5.9, 4.1, 5.9):
        fig.set_size_inches(width, width * 0.6)
        assert ft.collisions(fig) == []
        before = [t.get_position() for t in ax.texts]
        fig.canvas.draw()
        assert [t.get_position() for t in ax.texts] == before
    plt.close(fig)


# --- markers drawn with plot, and points left out ---------------------------------

@pytest.mark.parametrize('draw', [
    lambda ax, x, y: ax.plot(x, y, 'o', ms=20),
    lambda ax, x, y: ax.plot(x, y, '-o', ms=20),
    lambda ax, x, y: ax.plot(x, y, marker='o', ls='', ms=19, mew=1),
    lambda ax, x, y: ax.errorbar(x, y, yerr=5, fmt='o', ms=20),
    lambda ax, x, y: ft.pointrange(ax, x, y, y - 5, y + 5, markersize=20),
    lambda ax, x, y: ax.scatter(x, y, s=400)], ids=['plot', 'line', 'no stroke', 'error bars', 'pointrange', 'scatter'])
@pytest.mark.parametrize('n', [1, 3], ids=['one point', 'three'])
def test_a_dot_is_measured_at_its_size_whatever_drew_it(draw, n):
    fig, ax = _hundred()
    draw(ax, np.array([50.0, 20, 80])[:n], np.array([50.0, 20, 20])[:n])
    point = 100 * fig.dpi / 72 / ax.get_window_extent().width
    note = ax.text(0, 50, 'a note', va='center')
    for distance, found in ((8, {'label/marker'}), (13, set())):
        note.set_x(50 + distance * point)
        assert _kinds(fig) - {'label/line'} == found
    plt.close(fig)


def test_only_the_markers_drawn_are_measured():
    fig, ax = _hundred()
    x = np.arange(10, 100, 10)
    dots, = ax.plot(x, 0 * x + 50, 'o', ms=14, markevery=2)
    note = _note(ax, 20, 50, 'i')
    assert ft.collisions(fig) == []
    for every, found in ((None, True), ((1, 2), True), (slice(0, 1), False), ([1, 3], True), (0.5, False)):
        dots.set_markevery(every)
        assert bool(ft.collisions(fig)) == found, every
    dots.set_markevery(None)
    note.set_position((20, 54.5))   # over the edge of a dot, clear of its middle
    for marker, found in (('o', True), (',', False), ('', False)):
        dots.set_marker(marker)
        assert bool(ft.collisions(fig)) == found, marker
    plt.close(fig)


@pytest.mark.parametrize('size', [(5.9, 3.6), (4.1, 2.5), (2.2, 2.2)])
@pytest.mark.parametrize('marker, ms', [('o', 4), ('s', 6), ('D', 12)])
def test_a_margin_label_stays_level_with_the_marker_at_its_lines_end(size, marker, ms):
    """A label stands a few points from its line's end, nearer than a large
    marker reaches, and the markers at the ends of the lines around it do not
    reach into the margin."""
    ft.setup()
    fig, ax = plt.subplots(figsize=size)
    for y, last in ((1, 2020), (2, 2020), (3, 2012)):
        ax.plot([2000, 2010, last], [y, y + 0.1, y + 0.2], ls='-', marker=marker, ms=ms, label=f'line {y}')
    names = ft.label_lines(ax)
    assert ft.collisions(fig) == []
    at = [_measure._to_axes(ax, [t.get_position(), t.xy])[:, 1] for t in names]
    assert all(abs(label - end) < 1e-3 for label, end in at)
    plt.close(fig)


def test_a_dot_cut_off_at_the_panels_edge_moves_no_label_in_the_margin():
    fig, ax = _hundred()
    ax.plot([0, 100], [50, 50], label='named')
    ax.scatter([100, 130], [56, 50], s=300, color='0.6')
    (name,) = ft.label_lines(ax)
    assert ft.collisions(fig) == []
    assert name.get_position()[1] == pytest.approx(50)
    plt.close(fig)


def test_point_labels_stand_beside_a_plotted_dot_and_off_the_others():
    fig, ax = _hundred()
    ax.plot([20, 50, 56], [50, 50, 50], 'o', ms=7)
    label, other = ft.label_points(ax, [20, 50], [50, 50], ['one', 'two'])
    assert ft.collisions(fig) == []
    assert label.xyann == (5, 0) and not label.arrow_patch.get_visible()   # as without the dot
    assert other.get_ha() == 'right'
    plt.close(fig)
    fig, ax = _hundred()
    ax.plot([50], [50], 'o', ms=20)
    label, = ft.label_points(ax, [50], [50], ['on a large one'])
    fig.canvas.draw()
    assert np.hypot(*label.xyann) >= 10
    plt.close(fig)


def test_a_key_keeps_off_a_single_plotted_dot():
    fig, ax = _hundred()
    ax.plot([0, 100], [5, 5])
    ax.plot([6], [92], 'o', ms=9)
    entries = ft.key(ax, [('one', 'C0'), ('two', 'C1')])
    assert ft.collisions(fig) == []
    assert entries[0].get_ha() == 'right'
    plt.close(fig)


@pytest.mark.parametrize('marker', ['o', 's', '^'])
@pytest.mark.parametrize('ms', [4, 9, 18])
def test_names_inside_keep_their_distance_from_the_markers_and_pass(marker, ms):
    """They are kept off a line's markers as off its stroke, by their
    letters, so the check, which reads boxes around the markers, must not
    find a name near the empty corner of one."""
    fig, ax, _ = _lines(Exports=5 + YEAR * 1.2, Imports=30 - YEAR * 0.3)
    for line in ax.lines:
        line.set(marker=marker, markersize=ms)
    names = ft.label_lines_inside(ax)
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 0.6)
        assert ft.collisions(fig) == []
    names[0].set_position(_measure._to_axes(ax, [(2010, 5 + 1.2 * 10)])[0])
    ax.figure._figtools_jobs.clear()   # moved by hand onto its own line
    assert {'label/line', 'label/marker'} <= _kinds(fig)
    plt.close(fig)


@pytest.mark.parametrize('leave_out', [
    lambda ax, x, y, gone: ax.scatter(x, np.ma.masked_where(gone, y), s=60),
    lambda ax, x, y, gone: ax.scatter(np.ma.masked_where(gone, x), y, s=60),
    lambda ax, x, y, gone: ax.scatter(x, y, s=60, c=np.where(gone, np.nan, y)),
    lambda ax, x, y, gone: ax.plot(x, np.ma.masked_where(gone, y), 'o', ms=8),
    lambda ax, x, y, gone: ax.plot(x, np.where(gone, np.nan, y), 'o', ms=8)],
    ids=['masked y', 'masked x', 'no colour', 'plot, masked', 'plot, nan'])
def test_a_point_that_is_not_drawn_is_in_nobodys_way(leave_out):
    fig, ax = _hundred()
    x = np.array([20.0, 50, 80])
    leave_out(ax, x, x, x == 50)
    _note(ax, 50, 50)
    assert ft.collisions(fig) == []
    _note(ax, 80, 80)
    assert _kinds(fig) == {'label/marker'}
    plt.close(fig)


# --- legends and boxed notes --------------------------------------------------------

def _where(fig):
    """Where each label of a figure stands, in pixels."""
    r = fig.canvas.get_renderer()
    return [matplotlib.text.Text.get_window_extent(t, r).extents for ax in fig.axes for t in ax.texts]


@pytest.mark.parametrize('box', ['legend', 'note'])
@pytest.mark.parametrize('name, loc', [
    ('key', 'upper left'), ('rule', 'upper left'), ('vertical rule', 'upper left'), ('points', 'upper left'),
    ('ends', 'lower right'), ('inside', 'upper left'), ('area', 'upper left')])
def test_every_placer_keeps_off_a_legend_and_a_boxed_note(name, loc, box):
    from matplotlib.offsetbox import AnchoredText
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 4.4))
    ax.set_ylim(0.9, 2.2)
    x = np.arange(2000, 2021)
    short = name == 'ends'   # a line that stops short of the box, where its name would reach it
    ax.plot(x[:13] if short else x, np.linspace(1.1, 1.0, 13) if short else np.linspace(1.3, 1.4, 21),
            label='North region')
    ax.plot(x, np.linspace(1.2, 1.6, 21), label='South')
    ax.set_xlim(1999, 2021)
    if box == 'legend':
        ax.legend(loc=loc)
    else:
        ax.add_artist(AnchoredText('N = 1,234', loc=loc, frameon=False))
    draw = {'key': lambda: ft.key(ax, [('North region', ft.PALETTE[0]), ('South', ft.PALETTE[1])]),
            'rule': lambda: ft.refline(ax, 2.08, 'the average'),
            'vertical rule': lambda: ft.refline(ax, 2001, 'reform', axis='x'),
            'points': lambda: ft.label_points(ax, [2000.5], [2.07], ['Portugal']),
            'ends': lambda: ft.label_lines(ax), 'inside': lambda: ft.label_lines_inside(ax),
            'area': lambda: ft.label_area(ax, ax.fill_between([1990, 2030], 1.65, 2.19, color='0.9', lw=0), 'an area')}
    draw[name]()
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 4.4 / 5.9)
        assert ft.collisions(fig) == []
        before = _where(fig)
        fig.canvas.draw()
        np.testing.assert_allclose(_where(fig), before, atol=0.5)
    plt.close(fig)


def test_a_shaded_periods_name_under_a_legend_raises_no_limit():
    """It stays near the top of its band: where the legend covers that, room
    made above the data would be no use, and the check reports it."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    for i, name in enumerate(('North', 'Centre', 'South', 'Islands')):
        ax.plot([2000, 2020], [1, 2 + i], label=name)
    top = ax.get_ylim()[1]
    ax.legend(loc='upper left')
    ft.shade(ax, 2000, 2004, 'crisis')
    assert _kinds(fig) == {'label/label'}
    assert ax.get_ylim()[1] == top
    plt.close(fig)


def test_a_legend_matplotlib_places_and_a_label_settle():
    """A legend at the best place dodges the texts of the panel, and the
    labels dodge it: they must not chase each other."""
    ft.setup()
    for seed in range(8):
        r = np.random.default_rng(seed)
        fig, ax = plt.subplots(figsize=(5.9, 3.2))
        for i in range(3):
            ax.plot(np.arange(20), np.cumsum(r.normal(0, 0.5, 20)), label=f'series {i}')
        ax.legend()
        ft.key(ax, [('one', 'C0'), ('two', 'C1')])
        ft.refline(ax, 0, 'zero')
        fig.canvas.draw()
        before = _where(fig)
        for _ in range(4):
            fig.canvas.draw()
            np.testing.assert_allclose(_where(fig), before, atol=0.5)
        plt.close(fig)


# --- two axes in one place, and insets ------------------------------------------------

def _two_scales(lay=None):
    """A panel with a second one over it, each from 0 to 100 along x and its
    own scale along y, set by hand."""
    fig, ax = _hundred()
    over = ax.twinx() if lay is None else lay(fig, ax)
    over.set_xlim(0, 100)
    over.set_ylim(0, 10 if lay is None else 100)
    over.grid(False)
    if lay is not None:
        over.tick_params(labelleft=False, labelbottom=False)
    return fig, ax, over


@pytest.mark.parametrize('lay', [
    None,
    lambda fig, ax: ax.twiny(),
    lambda fig, ax: fig.add_subplot(111, frameon=False),
    lambda fig, ax: ax.inset_axes([0, 0, 1, 1], frameon=False)], ids=['twinx', 'twiny', 'laid by hand', 'whole inset'])
@pytest.mark.parametrize('swap', [False, True], ids=['label below', 'label above'])
def test_a_label_over_what_a_second_axis_draws_is_reported(lay, swap):
    fig, ax, over = _two_scales(lay)
    one, other = (over, ax) if swap else (ax, over)
    unit = other.get_ylim()[1] / 100
    other.plot([0, 100], [50 * unit, 50 * unit], label='prices')
    other.plot([20], [20 * unit], 'o', ms=12)
    other.bar([80], [30 * unit], width=20)
    other.hlines([90 * unit], 0, 100)
    for x, y, found in ((0.5, 0.5, {'label/line'}), (0.2, 0.2, {'label/marker'}), (0.7, 0.2, {'label/shape'}),
                        (0.5, 0.9, {'label/line'}), (0.5, 0.7, set()), (0.8, 0.15, set())):
        note = one.text(x, y, 'a note', transform=one.transAxes, ha='center', va='center')
        assert _kinds(fig) == found, (x, y)
        note.remove()
    plt.close(fig)


@pytest.mark.parametrize('name', ['key', 'rule', 'vertical rule', 'points', 'area', 'ends'])
def test_the_placers_keep_off_what_a_second_axis_draws(name):
    fig, ax, over = _two_scales()
    over.tick_params(labelright=False)
    x = np.arange(0, 101, 5)
    ax.plot(x[:13] if name == 'ends' else x, 10 + 0 * (x[:13] if name == 'ends' else x), label='wages')
    draw = {'key': (lambda: ft.key(ax, [('wages', 'C0'), ('prices', 'C1')]), [0, 30], [9, 9]),
            'rule': (lambda: ft.refline(ax, 60, 'the target'), [0, 30], [6.3, 6.3]),
            'vertical rule': (lambda: ft.refline(ax, 50, 'reform', axis='x'), [50, 70], [9.4, 9.4]),
            'points': (lambda: ft.label_points(ax, [50], [50], ['Portugal']), [51, 80], [5, 5]),
            'area': (lambda: ft.label_area(ax, ax.fill_between(x, 30, 70, color='0.9', lw=0), 'an area'),
                     [0, 100], [5, 5]),
            'ends': (lambda: ft.label_lines(ax), [62, 100], [1, 1])}
    place, xs, ys = draw[name]
    line, = over.plot(xs, ys, color='C1', label='prices')
    place()
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 0.6)
        assert ft.collisions(fig) == []
        before = _where(fig)
        ink = _measure._densify(line.get_transform().transform(line.get_xydata()), 1.0)
        assert not any(_measure._crosses(matplotlib.transforms.Bbox(np.reshape(b, (2, 2))), ink) for b in before)
        fig.canvas.draw()
        np.testing.assert_allclose(_where(fig), before, atol=0.5)
    plt.close(fig)


@pytest.mark.parametrize('place', [ft.label_lines, ft.label_lines_inside])
@pytest.mark.parametrize('first', [0, 1])
def test_two_sets_of_names_on_two_scales_settle_clear_of_each_other(place, first):
    """Were the names of each axes to dodge the other's, they would move at
    every draw; the second set dodges the first."""
    ft.setup()
    x = np.arange(2000, 2021)
    for seed in range(3):
        r = np.random.default_rng(seed)
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        over = ax.twinx()
        over.tick_params(labelright=False)
        over.grid(False)
        ax.plot(x, np.linspace(1, 5, 21) + r.normal(0, 0.1, 21), label='wages')
        ax.plot(x, np.linspace(4, 1, 21) + r.normal(0, 0.1, 21), label='hours')
        over.plot(x, np.linspace(r.uniform(10, 40), 50, 21), color='C2', label='prices')
        ax.set_ylim(0, 6)
        over.set_ylim(0, 60)   # both 'wages' and 'prices' end at five sixths of the panel
        for axes in (ax, over)[::1 if first == 0 else -1]:
            place(axes)
        for width in (5.9, 4.1, 5.9):
            fig.set_size_inches(width, width * 0.6)
            found = ft.collisions(fig)
            assert {kind for _, kind, _ in found} <= {'label/place'}   # said, and not silent
            before = _where(fig)
            for _ in range(2):
                fig.canvas.draw()
                np.testing.assert_allclose(_where(fig), before, atol=0.5)
        assert found == [] or place is ft.label_lines_inside
        plt.close(fig)


def test_room_for_a_label_is_not_looked_for_above_a_second_axis():
    """Raising one axis leaves the other's line where it is."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    ax.plot([2000, 2020], [0, 1])
    over = ax.twinx()
    over.plot([2000, 2020], [9, 9], color='C1')
    over.set_ylim(0, 9.5)
    top = ax.get_ylim()[1]
    ft.shade(ax, 2002, 2006, 'crisis')
    fig.canvas.draw()
    assert ax.get_ylim()[1] == top
    plt.close(fig)


def test_the_ends_are_refused_where_an_axis_on_the_right_writes():
    ft.setup()

    def draw(**kw):
        fig, ax = plt.subplots(figsize=(5.9, 3.6))
        ax.plot([2000, 2020], [1, 2], label='wages')
        over = ax.twinx()
        over.plot([2000, 2020], [40, 20], color='C1', label='prices', **kw)
        return fig, ax, over

    for k in (1, 2):   # whichever of the two is labelled
        made = draw()
        with pytest.raises(ValueError, match=r'writes in the right margin .*labelright=False'):
            ft.label_lines(made[k])
        assert made[k].texts[:] == []
        plt.close(made[0])
    fig, ax, over = draw()
    over.tick_params(labelright=False)
    ft.label_lines(ax)
    ft.label_lines(over)
    assert ft.collisions(fig) == []
    plt.close(fig)
    fig, ax, over = draw()
    ft.label_lines(ax, x=2022)   # past the numbers of the second axis
    assert ft.collisions(fig) == []
    plt.close(fig)
    fig, ax, over = draw()
    ax.set_xlim(2000, 2026)      # before it
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot([2000, 2020], [1, 2], label='wages')
    ax.yaxis.tick_right()
    with pytest.raises(ValueError, match='right margin'):
        ft.label_lines(ax)
    plt.close(fig)


def _in_other_units(ax, where='right'):
    return ax.secondary_yaxis(where, functions=(lambda v: 1.1 * v, lambda v: v / 1.1))


def _second_scale(ax):
    over = ax.twinx()
    over.plot([2000, 2020], [5, 2], color='C2')
    return over


def _wages(**kw):
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.6), **kw)
    ax.plot([2000, 2020], [20, 40], label='Wages')
    ax.plot([2000, 2020], [20, 31], label='Prices')
    return fig, ax


@pytest.mark.parametrize('scale', [_second_scale, _in_other_units, lambda ax: ax.yaxis.tick_right()],
                         ids=['twinx', 'secondary axis', 'its own'])
@pytest.mark.parametrize('limit, kw', [
    (None, {}), (2020, {}), (2021, {}), (None, {'texts': ['7', '5']}), (2020, {'texts': ['7', '5']}),
    (None, {'x': 2020.2}), (2020, {'x': 2020.2})],
    ids=['free', "at the data's end", 'hardly past it', 'values, free', "values, at the data's end", 'x, free',
         "x, at the data's end"])
def test_names_that_would_stand_among_the_numbers_on_the_right_are_refused(scale, limit, kw):
    """Whether the limits are free or end at the data by hand, as those of a
    time series pandas drew do: the names were printed between the numbers,
    and refused only where one happened to touch a number."""
    fig, ax = _wages()
    if limit:
        ax.set_xlim(2000, limit)
    scale(ax)
    limits = ax.get_xlim()
    with pytest.raises(ValueError, match=r'writes in the right margin \(.*labelright=False'):
        ft.label_lines(ax, **kw)
    assert not ax.texts and ax.get_xlim() == limits
    plt.close(fig)


def test_names_beside_a_second_axis_pandas_drew_are_refused():
    frame = pd.DataFrame({'Wages': np.linspace(20, 40, 24), 'Rate': np.linspace(5, 2, 24)},
                         index=pd.date_range('2020-01-01', periods=24, freq='MS'))
    ft.setup()
    ax = frame.plot(secondary_y='Rate', legend=False)
    with pytest.raises(ValueError, match=r'writes in the right margin'):
        ft.label_lines(ax)
    plt.close(ax.figure)


@pytest.mark.parametrize('scale', [_second_scale, _in_other_units], ids=['twinx', 'secondary axis'])
@pytest.mark.parametrize('limit, kw', [(2026, {}), (None, {'x': 2022.5}), (None, {'x': 2010})],
                         ids=['before it', 'past it', 'in the panel'])
def test_names_with_room_beside_a_scale_on_the_right_are_written(scale, limit, kw):
    fig, ax = _wages()
    if limit:
        ax.set_xlim(2000, limit)
    scale(ax)
    ft.label_lines(ax, **kw)
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 0.61)
        assert ft.collisions(fig) == []
    plt.close(fig)


@pytest.mark.parametrize('place', [
    lambda ax: _second_scale(ax).plot([2020, 2036], [2, 5]),      # the lines end in the middle of the panel
    lambda ax: _second_scale(ax).spines['right'].set_position(('outward', 60)),
    lambda ax: _in_other_units(ax, 1.25), lambda ax: _in_other_units(ax, -0.15)],
    ids=['lines that end early', 'an axis further out', 'a secondary one further out', 'one on the left'])
def test_a_scale_that_leaves_the_names_their_room_is_no_error(place):
    fig, ax = _wages()
    place(ax)
    ft.label_lines(ax)
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 0.61)
        assert ft.collisions(fig) == []
    plt.close(fig)


def test_names_an_axis_drawn_later_puts_among_its_numbers_are_reported():
    """Between two of its numbers too, where nothing is printed over them."""
    fig, ax = _wages()
    ft.label_lines(ax)
    scale = _in_other_units(ax)
    assert [(kind, what.split("'")[1]) for _, kind, what in ft.collisions(fig)] == [
        ('label/label', 'Wages'), ('label/label', 'Prices')]
    scale.tick_params(labelright=False)
    assert ft.collisions(fig) == []
    plt.close(fig)
    fig, ax = _wages()   # room enough on paper, and not on a slide
    ax.set_xlim(2000, 2023)
    _in_other_units(ax)
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    fig.set_size_inches(4.1, 2.5)
    assert 'label/label' in _kinds(fig)
    plt.close(fig)


@pytest.mark.parametrize('pad', [0.1, 0.6])
def test_axes_that_others_place_are_not_a_second_scale(pad):
    """Those of `axes_grid1` have their panel's box until the figure is
    drawn, and were taken for axes laid over it. A colour bar too near hides
    the name, which the check reports."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    fig, ax = _wages()
    inset = inset_axes(ax, '35%', '35%', loc='upper left')
    inset.bar([0, 1, 2], [3, 5, 4])
    inset.yaxis.tick_right()
    ft.label_lines(ax)
    assert ft.collisions(fig) == []
    plt.close(fig)
    fig, ax = _wages(layout='none')
    fig.subplots_adjust(right=0.8)
    dots = ax.scatter([2005, 2010, 2015], [22, 24, 26], c=[1, 2, 3])
    fig.colorbar(dots, cax=make_axes_locatable(ax).append_axes('right', '4%', pad=pad))
    ft.label_lines(ax)
    found = ft.collisions(fig)
    assert found == ([] if pad > 0.5 else [(0, 'label/shape', f'{name!r} under the axes beside it')
                                           for name in ('Wages', 'Prices')])
    plt.close(fig)


def test_panels_beside_each_other_are_not_in_one_place():
    """Two subfigures give their axes the same position, each in its own."""
    ft.setup()
    fig = plt.figure(figsize=(5.9, 3))
    axes = [sub.subplots() for sub in fig.subfigures(1, 2)]
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].plot([0, 1], [0.5, 0.5])
    _note(axes[1], 0.5, 0.5)
    assert ft.collisions(fig) == []
    assert _measure._same_place(axes[0]) == [axes[0]]
    plt.close(fig)
    fig, grid = plt.subplots(2, 2, gridspec_kw={'hspace': 0, 'wspace': 0}, layout='none')
    r = fig.canvas.get_renderer()
    assert all(_measure._Panel(ax, r).insets == [] and len(_measure._Panel(ax, r).axes) == 1 for ax in grid.flat)
    plt.close(fig)


@pytest.mark.parametrize('lay', [
    lambda fig, ax: ax.inset_axes([0.05, 0.55, 0.4, 0.4]),
    lambda fig, ax: fig.add_axes([0.16, 0.55, 0.3, 0.3])], ids=['inset_axes', 'laid by hand'])
def test_a_label_hidden_under_an_inset_is_reported_and_the_placers_keep_off_it(lay):
    ft.setup()
    fig = plt.figure(figsize=(5.9, 3.6), layout='none')
    ax = fig.add_axes([0.1, 0.12, 0.85, 0.83])
    ax.plot([0, 100], [5, 10], label='wages')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    small = lay(fig, ax)
    small.plot([0, 1], [0, 1], label='small')
    note = _note(ax, 25, 75, 'hidden')
    assert ft.collisions(fig) == [(0, 'label/shape', "'hidden' under an inset")]
    small.set_frame_on(False)   # with no background it hides nothing
    assert ft.collisions(fig) == []
    small.set_frame_on(True)
    note.remove()
    entries = ft.key(ax, [('wages', 'C0'), ('prices', 'C1')])
    ft.refline(ax, 70, 'the target')
    ft.label_points(ax, [47], [85], ['a point beside it'])
    ft.label_area(ax, ax.fill_between([0, 100], 20, 99, color='0.95', lw=0, zorder=0), 'an area')
    for width in (5.9, 4.1):
        fig.set_size_inches(width, width * 0.6)
        assert ft.collisions(fig) == []
    assert entries[0].get_ha() == 'right'
    plt.close(fig)


def test_the_labels_of_an_inset_are_checked_against_its_own_lines():
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 3.6))
    small = axes[1].inset_axes([0.3, 0.3, 0.6, 0.6])
    small.plot([0, 1], [0, 1], label='small')
    small.text(0.5, 0.5, 'on the line', ha='center', va='center')
    assert (1, 'label/line', "'on the line' over the 'small' line") in ft.collisions(fig)
    axes[1].set_visible(False)
    assert ft.collisions(fig) == []
    plt.close(fig)


# --- marks without their outline ---------------------------------------------

_SIX = np.arange(6.0)


def _arrow(**props):
    return lambda ax, **kw: ax.annotate('the peak', (4, 4), (1, 1), arrowprops={**props, **kw})


# What is an outline and nothing else, drawn with a width when given one, and
# what the check says of it under `setup`.
_OUTLINES = {
    'hollow dots': (lambda ax, **kw: ax.scatter(_SIX, _SIX, facecolors='none', edgecolors='k', **kw), '6 markers'),
    'white dots': (lambda ax, **kw: ax.scatter(_SIX, _SIX, c='w', edgecolors='C0', label='a', **kw), "6 markers 'a'"),
    'some hollow dots': (lambda ax, **kw: ax.scatter(
        _SIX, _SIX, facecolors=['C0', 'none'] * 3, edgecolors='C0', **kw), '3 markers'),
    'step histogram': (lambda ax, **kw: ax.hist([_SIX, _SIX + 1], histtype='step', **kw), '2 Polygons'),
    'stairs': (lambda ax, **kw: ax.stairs([1, 2, 1], **kw), '1 StepPatch'),
    'hollow bars': (lambda ax, **kw: ax.bar(_SIX, _SIX + 1, fill=False, label='plan', **kw), "6 bars 'plan'"),
    'white bars': (lambda ax, **kw: ax.barh(_SIX, _SIX + 1, color='white', edgecolor='k', **kw), '6 bars'),
    'bars on grey': (lambda ax, **kw: (ax.set_facecolor('.9'), ax.bar(_SIX, _SIX + 1, color='.9', edgecolor='k', **kw)),
                     '6 bars'),
    'area': (lambda ax, **kw: ax.fill_between(_SIX, _SIX + 1, facecolor='none', edgecolor='k', **kw), '1 '),
    'rectangle': (lambda ax, **kw: ax.add_patch(plt.Rectangle((0, 0), 1, 1, fc='none', ec='r', **kw)), '1 Rectangle'),
    'on a second axis': (lambda ax, **kw: ax.twinx().scatter(_SIX, _SIX, facecolors='none', edgecolors='k', **kw),
                         '6 markers'),
    'in an inset': (lambda ax, **kw: ax.inset_axes([.1, .5, .4, .4]).bar([1, 2], [1, 2], fill=False, **kw), '2 bars'),
    'arrow': (_arrow(arrowstyle='->'), "the arrow of 'the peak'"),
    'leader': (_arrow(arrowstyle='-', color='.4'), "the arrow of 'the peak'"),
    'arrow alone': (lambda ax, **kw: ax.annotate('', (4, 4), (1, 1), arrowprops={'arrowstyle': '<->', **kw}),
                    'an arrow')}


@pytest.mark.parametrize(('draw', 'what'), _OUTLINES.values(), ids=_OUTLINES)
def test_an_outline_of_no_width_is_reported(draw, what, tmp_path):
    """Under `setup` shapes have none unless told, so a hollow mark was not
    drawn at all, and `save` wrote the empty panel."""
    ft.setup()
    fig, ax = plt.subplots()
    ax.set(xlim=(-1, 8), ylim=(-1, 8))
    draw(ax)
    (_, kind, says), = ft.collisions(fig)
    assert kind == 'mark/outline' and what in says
    assert ("'lw': 1 in arrowprops" if 'arrow' in what else 'pass lw=1') in says
    with pytest.raises(RuntimeError, match='fails the check at the paper size, no file written:\n.*mark/outline'):
        ft.save(fig, tmp_path / 'fig')
    assert not list(tmp_path.iterdir())
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.set(xlim=(-1, 8), ylim=(-1, 8))
    draw(ax, lw=1)
    assert 'mark/outline' not in _kinds(fig)
    plt.close(fig)


def test_what_indicates_an_inset_is_reported_with_no_width():
    ft.setup()
    for kw in ({}, {'lw': 1}):
        fig, ax = plt.subplots()
        ax.plot(_SIX, _SIX)
        drawn = ax.indicate_inset_zoom(ax.inset_axes([.1, .5, .4, .4], xlim=(3, 4), ylim=(3, 4)), **kw)
        if kw and isinstance(drawn, tuple):   # before matplotlib 3.10 the width reaches the frame alone
            for line in drawn[1]:
                line.set_linewidth(1)
        assert ('mark/outline' in _kinds(fig)) == (not kw)
        plt.close(fig)


def _clipped(ax):
    circle = matplotlib.patches.Circle((.5, .5), .4, facecolor='none')
    ax.imshow([[1, 2]], extent=(0, 1, 0, 1)).set_clip_path(ax.add_patch(circle))


_NOT_MISSING = {
    'bars': lambda ax: ax.bar(_SIX, _SIX),
    'bars with white edges': lambda ax: ax.bar(_SIX, _SIX, edgecolor='w'),
    'white bars': lambda ax: ax.bar(_SIX, _SIX, color='w'),
    'bars of no colour under others': lambda ax: ax.bar(_SIX, _SIX, color='none'),
    'hatched bars': lambda ax: ax.bar(_SIX, _SIX, facecolor='none', edgecolor='k', hatch='//'),
    'clear bars': lambda ax: ax.bar(_SIX, _SIX, fill=False, edgecolor='k', alpha=0),
    'missing bars': lambda ax: ax.bar(_SIX, _SIX * np.nan, fill=False, edgecolor='k'),
    'switched off': lambda ax: ax.scatter(_SIX, _SIX, facecolors='none', edgecolors='k').set_visible(False),
    'no dots': lambda ax: ax.scatter([], [], facecolors='none', edgecolors='k', label='in the key'),
    'missing dots': lambda ax: ax.scatter([1, np.nan], [np.nan, 1], facecolors='none', edgecolors='k'),
    'dots past the limits': lambda ax: (ax.scatter([9], [9], facecolors='none', edgecolors='k'), ax.set_xlim(0, 5)),
    'dots by a variable': lambda ax: ax.scatter(_SIX, _SIX, c=_SIX, cmap='Greys', edgecolors='k'),
    'dots with no outline': lambda ax: ax.scatter(_SIX, _SIX, facecolors='none', edgecolors='none'),
    'crosses': lambda ax: ax.scatter(_SIX, _SIX, marker='x'),
    'an empty step histogram': lambda ax: ax.hist([], histtype='step'),
    'strokes of no width': lambda ax: ax.vlines(_SIX, 0, _SIX, lw=0),
    'a clip path': _clipped,
    'an arrow with a fill': _arrow(facecolor='k', shrink=.05),
    'an arrow of no colour': _arrow(arrowstyle='->', color='none'),
    'an arrow switched off': lambda ax: _arrow(arrowstyle='->')(ax).set_visible(False),
    'an arrow to a point out of view': lambda ax: (ax.set_xlim(0, 3), _arrow(arrowstyle='->')(ax)),
    'a legend and a boxed note': lambda ax: (ax.bar(_SIX, _SIX, label='a'), ax.legend(frameon=True), ax.text(
        2, 2, 'note', bbox={'boxstyle': 'round', 'fc': 'w'})),
    'contours': lambda ax: (ax.contour(np.outer(_SIX, _SIX)), ax.contourf(
        np.outer(_SIX, _SIX), colors='none', hatches=['/', None])),
    'colour bars': lambda ax: (ax.figure.colorbar(ax.imshow(np.eye(3)), extend='both', drawedges=True),
                               ax.figure.colorbar(ax.contourf(np.outer(_SIX, _SIX)))),
    'a grid with white cells': lambda ax: ax.pcolormesh(np.eye(3), cmap='Greys', edgecolors='k'),
    'kinds of plot': lambda ax: (ax.pie([1, 2], wedgeprops={'width': .3}), ax.boxplot([_SIX]), ax.violinplot([_SIX]),
                                 ax.boxplot([_SIX], patch_artist=True), ax.stackplot(_SIX, _SIX), ax.stem(_SIX, _SIX),
                                 ax.quiver(_SIX, _SIX, _SIX, _SIX), ax.barbs(_SIX, _SIX, 9 * _SIX, _SIX), ax.hexbin(_SIX, _SIX),
                                 ax.streamplot(_SIX, _SIX, np.ones((6, 6)), np.ones((6, 6)))),
    'pandas': lambda ax: [pd.DataFrame({'a': _SIX, 'b': _SIX + 1}).plot(kind=kind, ax=ax) for kind in (
        'line', 'bar', 'barh', 'hist', 'box', 'area')],
    'the helpers': lambda ax: (
        ft.shade(ax, 1, 2, 'crisis'), ft.pointrange(ax, _SIX, _SIX, _SIX - 1, _SIX + 1),
        ft.band(ax, _SIX, _SIX - 1, _SIX + 1), ft.refline(ax, 1, 'one'), ft.key(ax, [('a', 'C0')]),
        ft.label_points(ax, _SIX, _SIX, list('abcdef')), ft.binscatter(ax, _SIX, _SIX ** 2, bins=3),
        ft.label_scatter(ax, _SIX, _SIX, list('abcdef'), fit=True), ft.label_area(
            ax, ax.fill_between(_SIX, 0, .01), 'too thin for its name'))}


@pytest.mark.parametrize('style', ['setup', 'matplotlib'])
@pytest.mark.parametrize('draw', _NOT_MISSING.values(), ids=_NOT_MISSING)
def test_what_is_drawn_or_meant_to_be_unseen_is_not_reported_missing(draw, style):
    ft.setup()
    with matplotlib.rc_context({} if style == 'setup' else {'patch.linewidth': 1}):
        fig, ax = plt.subplots()
        draw(ax)
        assert 'mark/outline' not in _kinds(fig)
    plt.close(fig)


# --- fits ---------------------------------------------------------------------

@pytest.mark.parametrize('controls', ['year and its square', 'euros'])
def test_binscatter_partials_out_controls_of_any_scale(controls):
    """In raw units least squares drops as noise what is small beside the
    largest column, and more of it the more observations there are: the
    slope here came out at -1.1."""
    rng = np.random.default_rng(0)
    n = 60_000
    year = rng.integers(1986, 2020, n).astype(float)
    t = year - 2003
    if controls == 'euros':
        w, pull = np.column_stack([np.exp(rng.normal(14, 2.5, n)), year]), 0.5 * t
        x = 0.05 * t + rng.normal(size=n)
    else:
        w, pull = np.column_stack([year, year ** 2]), 0.2 * t - 0.05 * t ** 2
        x = 0.1 * t + 0.01 * t ** 2 + rng.normal(size=n)
    y = x + pull + rng.normal(size=n)
    centred = (w - w.mean(axis=0)) / w.std(axis=0)
    right = np.linalg.lstsq(np.column_stack([np.ones(n), x, centred]), y, rcond=None)[0][1]
    fig, ax = plt.subplots()
    assert ft.binscatter(ax, x, y, controls=w).slope == pytest.approx(right, abs=1e-8)
    assert right == pytest.approx(1, abs=0.02)
    plt.close(fig)


def test_binscatter_refuses_an_x_that_does_not_vary():
    rng = np.random.default_rng(0)
    year, born = rng.integers(2000, 2020, 500), rng.integers(1940, 1980, 500)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='the controls determine x'):
        ft.binscatter(ax, year - born, rng.normal(size=500), controls=np.column_stack([year, born]))
    for value in (3.0, 0.1):   # the mean of many 0.1s is a digit off 0.1
        with pytest.raises(ValueError, match='x takes a single value'):
            ft.binscatter(ax, np.full(1000, value), rng.normal(size=1000))
        with pytest.raises(ValueError, match='x takes a single value'):
            ft.binscatter(ax, np.full(1000, value), rng.normal(size=1000), controls=rng.normal(size=1000))
    x = rng.normal(size=500)   # a constant control says nothing the intercept does not
    assert ft.binscatter(ax, x, 2 * x, controls=np.full(500, 7.0)).slope == pytest.approx(2)
    plt.close(fig)


def test_a_fit_is_refused_on_an_axis_that_is_not_linear():
    """The line is straight in the values given, so on a log axis it is
    neither the fit in levels nor the one in logs."""
    x, y = [1, 10, 100], [1, 2, 3]
    for scale in ('set_xscale', 'set_yscale'):
        fig, ax = plt.subplots()
        getattr(ax, scale)('log')
        with pytest.raises(ValueError, match=r'label_scatter: .*log scale.*pass the logs'):
            ft.label_scatter(ax, x, y, 'abc', fit=True)
        with pytest.raises(ValueError, match='label_scatter'):
            ft.label_scatter(ax, x, y, 'abc', note=True)
        with pytest.raises(ValueError, match=r'binscatter: .*log scale'):
            ft.binscatter(ax, x, y, bins=3)
        assert not ax.texts and not ax.collections   # refused before drawing anything
        ft.label_scatter(ax, x, y, 'abc')
        assert ft.binscatter(ax, x, y, bins=3, fit=False).slope is None
        plt.close(fig)


def test_collisions_reports_a_fit_whose_axis_was_made_log_afterwards():
    ft.setup()
    fig, ax = plt.subplots()
    ft.label_scatter(ax, [1, 10, 100], [1, 2, 3], 'abc', fit=True)
    assert ft.collisions(fig) == []
    ax.set_xscale('log')
    assert [kind for _, kind, _ in ft.collisions(fig)] == ['fit/scale']
    plt.close(fig)


@pytest.mark.parametrize('shared', [False, True])
def test_dotplot_refuses_rows_in_another_order_than_the_axis_has(shared):
    """The names belong to the axis, which the second call writes anew, so
    the first call's dots would stand against the wrong ones."""
    fig, axes = ft.panels(2, sharey=True)
    first, second = axes if shared else (axes[0], axes[0])
    names = ['a', 'b', 'c']
    ft.dotplot(first, names, [3, 2, 1])
    with pytest.raises(ValueError, match='sort=False'):
        ft.dotplot(second, names, [1, 2, 3])
    ft.dotplot(second, ['c', 'b', 'a'], [1.5, 2.5, 0.5], sort=False)   # the first call's order
    assert [t.get_text() for t in first.get_yticklabels()] == ['c', 'b', 'a']
    fig, axes = ft.panels(2)
    ft.dotplot(axes[0], names, [3, 2, 1])
    ft.dotplot(axes[1], names, [1, 2, 3])   # an axis of its own
    axes[0].clear()
    drawn = ft.dotplot(axes[0], ['d', 'e'], [1, 2])   # nothing left of the first rows
    for artist in drawn:
        artist.remove()
    ft.dotplot(axes[0], ['e', 'd'], [1, 2])
    plt.close('all')


def test_dotplot_leaves_tied_rows_in_the_order_given():
    fig, ax = plt.subplots()
    names = [f'row {i}' for i in range(40)]
    ft.dotplot(ax, names, [1.0] * 40)
    assert [t.get_text() for t in ax.get_yticklabels()] == names
    plt.close(fig)


def test_label_points_takes_dates():
    ft.setup()
    fig, ax = plt.subplots()
    days = [dt.date(2000, 1, 1), dt.date(2005, 1, 1), dt.date(2010, 1, 1)]
    ax.plot(days, [1, 3, 2], 'o')
    ft.label_points(ax, days[:2], [1, 3], ['first', 'second'], avoid=[(days[2], 2)])
    assert ft.collisions(fig) == []
    plt.close(fig)


@pytest.mark.parametrize('missing', ['nan', 'None', 'pandas NA', 'no date'])
def test_label_points_names_the_label_whose_point_is_missing(missing):
    import pandas as pd
    ft.setup()
    fig, ax = plt.subplots()
    x, y = {'nan': ([1, 2, 3], [1, np.nan, 3]), 'None': ([1, None, 3], [1, 2, 3]),
            'pandas NA': ([1, 2, 3], pd.Series([1, None, 3], dtype='Float64')),
            'no date': (pd.to_datetime(['2001-01-01', None, '2003-01-01']), [1, 2, 3])}[missing]
    ax.scatter(pd.Series(x), pd.Series(y, dtype=float))
    with pytest.raises(ValueError, match="no place on the axes for the point of 'Spain'.*missing"):
        ft.label_points(ax, x, y, ['Portugal', 'Spain', 'France'])
    assert not ax.texts
    here = [0, 2]   # a missing point among the unnamed ones is in nobody's way
    ft.label_points(ax, pd.Series(x).iloc[here], pd.Series(y).iloc[here], ['Portugal', 'France'], avoid=zip(x, y))
    assert ft.collisions(fig) == []
    plt.close(fig)


@pytest.mark.filterwarnings('ignore')   # matplotlib's own, of a layout with a text a thousand decades off
def test_label_points_refuses_a_point_a_log_axis_does_not_show():
    for nonpositive in ('clip', 'mask'):
        ft.setup()
        fig, ax = plt.subplots()
        ax.scatter([1, 2, 3], [0, 2, 3])
        ax.set_yscale('log', nonpositive=nonpositive)
        with pytest.raises(ValueError, match="the point of 'Malta'.*0 on a log one"):
            ft.label_points(ax, [1, 2], [0, 2], ['Malta', 'Spain'])
        plt.close(fig)
    fig, ax = plt.subplots()   # the scale set last
    ax.scatter([1, 2, 3], [0, 2, 3])
    ft.label_points(ax, [1, 2], [0, 2], ['Malta', 'Spain'])
    ax.set_yscale('log')
    with pytest.raises(ValueError, match="the point of 'Malta'"):
        fig.canvas.draw()
    plt.close(fig)


_MONTHS = [dt.date(2020, m, 1) for m in range(1, 9)]
_DATES = {
    'list': _MONTHS,
    'numpy': np.array(_MONTHS, 'datetime64[D]'),
    'pandas': pd.Series(pd.to_datetime(_MONTHS), index=range(50, 58)),
    'pandas index': pd.DatetimeIndex(_MONTHS),
    'polars': pl.Series(_MONTHS),
}


@pytest.mark.parametrize('dates', _DATES)
@pytest.mark.parametrize('helper', ['pointrange', 'band', 'label_scatter'])
def test_positions_may_be_dates_in_any_column(helper, dates):
    """`np.asarray(..., float)` turns a column of dates into nanoseconds or
    days since 1970 without an error."""
    ft.setup()
    x, y = _DATES[dates], np.arange(8.0)
    fig, axs = ft.panels(2, sharex=True)
    for ax in axs:
        if helper == 'pointrange':
            ft.pointrange(ax, x, y, y - 1, y + 1)
        elif helper == 'band':
            ft.band(ax, x, y - 1, y + 1, color='C0')
        else:
            ft.label_scatter(ax, x, y, list('abcdefgh'), fit=True)
        ft.refline(ax, dt.date(2020, 4, 1), 'reform', axis='x')
    fig.canvas.draw()
    for p in digest.describe(fig)['panels']:
        assert p['xkind'] == 'date'
        at = [q['x'] for q in p.get('points', [])] if helper == 'label_scatter' else p['series'][0]['x']
        assert at == [str(d) for d in _MONTHS]
        assert p['rules'] == [{'axis': 'x', 'value': '2020-04-01', 'label': 'reform'}]
    lo, hi = (matplotlib.dates.num2date(v).date() for v in ax.get_xlim())
    assert dt.date(2019, 12, 1) <= lo <= _MONTHS[0] < _MONTHS[-1] <= hi <= dt.date(2020, 9, 1)
    plt.close(fig)


_BY_DATE = {
    'pointrange': lambda ax, x, y: ft.pointrange(ax, x, y, y - 1, y + 1, color='C1'),
    'refcurve': lambda ax, x, y: ft.refcurve(ax, x, y),
    'band': lambda ax, x, y: ft.band(ax, x, y - 1, y + 1, color='C1'),
    'label_scatter': lambda ax, x, y: ft.label_scatter(ax, x, y, list('abcdefgh'))}


@pytest.mark.parametrize('dates', [*_DATES, 'pandas periods'])
@pytest.mark.parametrize('helper', _BY_DATE)
@pytest.mark.parametrize(('freq', 'names'), [
    ('MS', [f'2020-0{m}' for m in range(1, 9)]), ('QS', [f'2020Q{(m + 2) // 3}' for m in range(1, 9)]),
    ('D', [f'2020-0{m}-01' for m in range(1, 9)])])
def test_dates_stand_by_the_periods_of_an_axis_pandas_drew(freq, names, helper, dates):
    """They turned its months or quarters into days: the marks stood far
    outside the panel, `save` wrote the figure without them, and its
    companion read the months as days in 1971."""
    ft.setup()
    fig, ax = plt.subplots()
    pd.Series(1.0, pd.date_range('2019-01-01', '2020-12-31', freq=freq), name='North').plot(ax=ax)
    limits = ax.get_xlim()
    ft.refline(ax, pd.Timestamp('2019-07-01'), 'reform', axis='x')
    x = pd.DatetimeIndex(_MONTHS).to_period('M') if dates == 'pandas periods' else _DATES[dates]
    if dates == 'pandas periods' and freq == 'D':
        names = [str(p.end_time.date()) for p in x]
    _BY_DATE[helper](ax, x, np.arange(8.0))
    fig.canvas.draw()
    assert ax.get_xlim() == limits
    p, = digest.describe(fig)['panels']
    at = ([q['x'] for q in p['points']] if helper == 'label_scatter'
          else next(s for s in p['series'] if s['kind'] != 'line' or s.get('role'))['x'])
    assert list(dict.fromkeys(at)) == list(dict.fromkeys(names))   # several months may be one quarter
    assert p['series'][0]['x'][0].startswith('2019')
    assert p['rules'][0]['value'].startswith('2019') and p['rules'][0]['label'] == 'reform'
    plt.close(fig)


@pytest.mark.parametrize('helper', _BY_DATE)
@pytest.mark.parametrize('draw', [
    lambda ax, x: pd.Series(1.0, pd.DatetimeIndex(x)).plot(ax=ax),
    lambda ax, x: pd.Series(1.0, pd.DatetimeIndex(x)).plot(ax=ax, x_compat=True),
    lambda ax, x: ax.plot(x, [1] * 8)], ids=['periods', 'dates by pandas', 'dates'])
def test_a_missing_date_leaves_its_mark_out(draw, helper):
    ft.setup()
    fig, ax = plt.subplots()
    draw(ax, _MONTHS)
    limits = ax.get_xlim()
    _BY_DATE[helper](ax, pd.Series(pd.to_datetime([*_MONTHS[:3], None, *_MONTHS[4:]])), np.arange(8.0))
    fig.canvas.draw()
    p, = digest.describe(fig)['panels']
    at = ([q['x'] for q in p['points']] if helper == 'label_scatter'
          else [x for s in p['series'] if s['kind'] != 'line' or s.get('role') for x in s.get('x', ())])
    whole = [x[:7] for x in at if x]
    assert whole == [str(d)[:7] for d in (*_MONTHS[:3], *_MONTHS[4:])]
    assert (None in at) == (helper != 'band')
    assert ax.get_xlim() == limits
    plt.close(fig)


@pytest.mark.parametrize('names', [list('cab'), np.array(list('cab')), pd.Series(list('cab')), pl.Series(list('cab'))])
def test_positions_may_be_names(names):
    ft.setup()
    fig, (left, right) = ft.panels(2)
    ft.pointrange(left, names, [1, 2, 3], [0, 1, 2], [2, 3, 4])
    ft.label_scatter(right, names, [1, 2, 3], ['x', 'y', 'z'])
    fig.canvas.draw()
    for ax in (left, right):
        assert [t.get_text() for t in ax.get_xticklabels()] == ['c', 'a', 'b']
    with pytest.raises(ValueError, match='label_scatter: fit and note describe a line'):
        ft.label_scatter(right, names, [1, 2, 3], ['x', 'y', 'z'], fit=True)
    plt.close(fig)


def test_label_scatter_takes_what_a_dict_holds():
    ft.setup()
    fig, ax = plt.subplots()
    income, growth = {'PT': 24.0, 'ES': 30.0}, {'PT': 2.1, 'ES': None}
    names = ft.label_scatter(ax, income.values(), growth.values(), income)
    assert [t.get_text() for t in names] == ['PT', 'ES']
    np.testing.assert_array_equal([t.xy for t in names], [(24, 2.1), (30, np.nan)])
    assert ft.label_scatter(ax, [], [], []) == []
    plt.close(fig)


@pytest.mark.parametrize('dates', _DATES)
def test_dates_given_for_values_are_refused(dates):
    """They would be drawn as nanoseconds or days since 1970."""
    ft.setup()
    _, ax = plt.subplots()
    d, y = _DATES[dates], np.arange(8.0)
    for name, call in {
            'dotplot: values': lambda: ft.dotplot(ax, list('abcdefgh'), d),
            'dotplot: the bounds in ci': lambda: ft.dotplot(ax, list('abcdefgh'), y, ci=(d, d)),
            'binscatter: x': lambda: ft.binscatter(ax, d, y),
            'binscatter: controls': lambda: ft.binscatter(ax, y, y, controls=d),
            'pointrange: y': lambda: ft.pointrange(ax, y, d, y, y),
            'band: bounds': lambda: ft.band(ax, y, d, d, color='C0')}.items():
        with pytest.raises(TypeError, match=f'{name} must be numbers'):
            call()
    assert not ax.has_data()
    plt.close('all')


def test_what_a_mask_hides_is_a_missing_value():
    """A masked array holds the numbers its mask hides, and
    `np.asarray(..., float)` returns them: a suppressed cell would show."""
    ft.setup()
    y = np.ma.masked_less([10.0, 2, 7], 3)
    fig, axs = ft.panels(4)
    ft.pointrange(axs[0], [1, 2, 3], y, y - 1, y + 1)
    dots = ft.dotplot(axs[1], list('abc'), y)[-1]
    axs[2].plot([1, 2, 3], [9, 8, 7])
    gap, = ft.band(axs[2], [1, 2, 3], y - 1, y + 1)
    names = ft.label_scatter(axs[3], [1, 2, 3], y, list('abc'))
    fig.canvas.draw()
    assert np.isnan(np.asarray(dots.get_offsets(), float)[:, 0]).sum() == 1
    assert [t.get_text() for t in axs[1].get_yticklabels()] == ['c', 'a', 'b']   # the row stays
    assert not any(2 in p.vertices[:, 0] for p in gap.get_paths())
    assert [t.xy[1] for t in names if np.isfinite(t.xy[1])] == [10, 7]
    text = digest.companion('f', None, [], digest.describe(fig))
    assert '2\tNA' in text
    assert '2\t2' not in text and '2\t1\t3' not in text
    with pytest.raises(ValueError, match='binscatter: non-finite values'):
        ft.binscatter(axs[3], [1, 2, 3], y, fit=False)
    with pytest.raises(ValueError, match='label_scatter: non-finite values'):
        ft.label_scatter(axs[3], [1, 2, 3], y, list('abc'), fit=True)
    plt.close(fig)


def test_scatter_names_sit_two_points_below_the_running_size_and_the_note_at_it():
    ft.setup()
    fig, ax = plt.subplots()
    *names, _, note = ft.label_scatter(ax, [1.0, 2.0, 3.0], [1.0, 3.0, 2.0],
                                       ['a', 'b', 'c'], fit=True, note=True)
    size = plt.rcParams['xtick.labelsize']
    assert {t.get_fontsize() for t in names} == {size - 2}
    assert note.get_fontsize() == size
    plt.close(fig)


def test_the_readme_is_read_where_every_python_keeps_it(monkeypatch, capsysbinary):
    """Python 3.15 leaves the metadata's payload empty, and the text in its
    Description field alone."""
    command = importlib.import_module('figtools.__main__')
    meta = email.message.Message()
    meta['Description'] = '# figtools\n\nQueiró'
    monkeypatch.setattr(command, 'metadata', {'figtools': meta}.get)
    command.main(['readme'])
    assert capsysbinary.readouterr().out.decode('utf-8') == '# figtools\n\nQueiró'
    monkeypatch.setattr(command, 'metadata', {'figtools': email.message.Message()}.get)
    with pytest.raises(SystemExit, match='carries no README'):
        command.main(['readme'])


def test_the_version_is_the_installed_package_version():
    assert ft.__version__ == importlib.metadata.version('figtools')
    assert '__version__' in ft.__all__


def _panel_of_rows(seed=0):
    """A heatmap whose layout takes the longest row name off the figure as it
    settles, in steps of half a point."""
    names = ['Mining', 'Agriculture', 'Finance', 'Education', 'Accommodation and food', 'Electricity, gas', 'Manufacturing']
    fig, ax = plt.subplots()
    im = ax.imshow(np.random.default_rng(seed).uniform(0, 1, (6, 7)), cmap='Blues')
    ax.grid(False)
    ax.set_xticks(range(7), names, rotation=45, ha='right')
    ax.set_yticks(range(6), names[:6])
    fig.colorbar(im, ax=ax, shrink=.7)
    return fig


def test_the_first_layout_that_passes_is_the_one_written(tmp_path):
    """Waiting for the last layout refused a figure whose first was whole."""
    ft.setup()
    fig = _panel_of_rows()
    ft.save(fig, tmp_path / 'f', targets=('paper',))
    assert (tmp_path / 'f.pdf').exists()
    plt.close(fig)


def test_names_that_settle_at_the_second_draw_pass_at_the_first_check():
    """The panel stands still and the rule's name does not: the check found
    it over the period's, and passed the same figure when asked again."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(4.1, 1.71))
    ax.scatter(np.arange(1995, 2020), np.random.default_rng(2).uniform(0, 1, 25), s=180)
    ft.shade(ax, 2008, 2012, 'Crisis')
    ft.refline(ax, 2006, 'Reform', axis='x')
    assert ft.collisions(fig) == []
    plt.close(fig)


@pytest.mark.parametrize('end', [2009, 2010, 2011, 2013])
def test_a_line_with_room_beside_it_in_a_wide_bar_keeps_its_name(end):
    """One that stops before the last bar, or well above it, was named at the
    bar's far edge, up to 98 points away."""
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 4.4))
    ax.bar([1985, 1995, 2005, 2015], [3, 3, 2, 1], width=9, color='.85')
    years = np.arange(1981, end + 1)
    ax.plot(years, np.linspace(4, 2.2, len(years)), label='Growth')
    name, = ft.label_lines(ax)
    assert ft.collisions(fig) == []
    gap = _text_box(name, fig).x0 - ax.transData.transform((end, 2.2))[0]
    assert 4 < gap * 72 / fig.dpi < 12
    plt.close(fig)


def test_names_that_have_room_once_they_wrap_are_no_error(tmp_path):
    """In the figure as it is made the longer name stands on one line, and
    reached the numbers of the second axis; in the paper it wraps."""
    ft.setup()
    x = np.arange(2000, 2021)
    fig, ax = plt.subplots()
    ax.plot(x, np.linspace(0, 3, 21), label='Real wages')
    ax.plot(x, np.linspace(0, 6, 21), label='Unit labour costs')
    ax.twinx().plot(x, np.linspace(9, 4, 21), color='.7')
    ax.set_xlim(2000, 2025)
    ft.label_lines(ax)
    ft.save(fig, tmp_path / 'f', targets=('paper',))
    plt.close(fig)


@pytest.mark.parametrize('drawn_by', ['axvspan', 'fill_between'])
def test_keys_and_rule_names_keep_off_the_edges_of_a_period_where_they_can(drawn_by):
    ft.setup()
    x = np.arange(2000, 2021)
    fig, axes = plt.subplots(2, 1, figsize=(5.9, 6))
    for ax in axes:
        for a, b in ((2001, 2002), (2008, 2010)):
            if drawn_by == 'axvspan':
                ax.axvspan(a, b, color='.9', lw=0)
            else:
                ax.fill_between([a, b], 0, 1, transform=ax.get_xaxis_transform(), color='.9', lw=0)
        ax.scatter(x, 5 + np.sin(x), s=20)
        ax.set_ylim(3, 8)
    ft.key(axes[0], [('Recessions', '.5')])
    ft.refline(axes[1], 7, 'NAIRU')
    assert ft.collisions(fig) == []
    for ax in axes:
        box = _text_box(ax.texts[0], fig)
        for year in (2001, 2002, 2008, 2010):
            assert not box.x0 < ax.transData.transform((year, 5))[0] < box.x1
    plt.close(fig)


def test_two_names_in_one_colour_are_told_apart_where_one_wraps():
    """'Leaders' right above 'Ireland, / corrected' read as one label of three
    lines. Names in two colours keep the spacing they had."""
    ft.setup()
    gaps = []
    for colors in (['C0', 'C0'], ['C0', 'C1']):
        fig, ax = plt.subplots(figsize=(5.9, 4))
        for y, name, color, style in zip((5.0, 5.1), ('Ireland, as corrected', 'Leaders'), colors, ('--', '-')):
            ax.plot([0, 1], [0, y], color=color, ls=style, label=name)
        low, high = ft.label_lines(ax, wrap=.12)
        assert ft.collisions(fig) == []
        low, high = _text_box(low, fig), _text_box(high, fig)
        gaps.append((high.y0 - low.y1) / high.height)
        plt.close(fig)
    assert gaps[1] < 0.35 and gaps[0] - gaps[1] > 0.35


_ON, _X3 = np.linspace(0, 1, 9), np.arange(3)
_HOLLOW = {'facecolor': 'white', 'edgecolor': 'C0', 'label': 'Model'}


@pytest.mark.parametrize('draw', [
    lambda ax, **kw: (ax.bar(_X3 - .27, [3, 4, 5], .27), ax.bar(_X3, [2, 4, 6], .27, **_HOLLOW, **kw),
                      ax.bar(_X3 + .27, [3, 3, 6], .27)),
    lambda ax, **kw: (ax.bar(_X3, [3, 4, 5]), ax.bar(_X3, [2, 4, 6], bottom=[3, 4, 5], **_HOLLOW, **kw)),
    lambda ax, **kw: (ax.bar(_X3, [5, 6, 7], .8, **_HOLLOW, **kw), ax.bar(_X3, [3, 4, 5], .5)),
    lambda ax, **kw: (ax.bar(_X3, [5, 6, 7], .8), ax.bar(_X3, [3, 4, 5], .5, **_HOLLOW, **kw)),
    lambda ax, **kw: (ax.contourf(_ON, _ON, np.outer(_ON, _ON)),
                      ax.scatter([.2, .5, .8], [.3, .7, .4], c='w', edgecolors='k', label='Model', **kw))],
    ids=['in a group', 'on top', 'behind', 'in front', 'dots on a map'])
def test_a_white_mark_lacks_its_outline_whatever_is_around_it(draw):
    """A rule that asked whether it shows against what is behind it passed
    figures with a whole series invisible."""
    ft.setup()
    for kw in ({}, {'lw': 1}):
        fig, ax = plt.subplots()
        draw(ax, **kw)
        says = [text for _, kind, text in ft.collisions(fig) if kind == 'mark/outline']
        assert len(says) == (not kw)
        assert all(re.match("3 (bars|markers) 'Model' drawn without the outline asked for", text) for text in says)
        plt.close(fig)


@pytest.mark.parametrize('width', [4.1, 5.9, 6.4])
def test_names_without_room_at_any_width_are_an_error_at_each(width):
    """The room was measured as it is now and the name as it wraps on the
    slide, so at the two larger widths this one was printed over the '80'."""
    ft.setup()
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(width, 0.6 * width))
    ax.bar(x, [1, .7, 1], color='.85')
    ax.twinx().plot(x, [54, 80, 69], color='.5')
    ax.plot(x, [1.36, 1.28, 1.3], label='Produto interno bruto')
    with pytest.raises(ValueError, match='writes in the right margin'):
        ft.label_lines(ax)
    plt.close(fig)


@pytest.mark.parametrize('beside', [
    lambda ax: ax.text(2, 3.3, '3.0', ha='center'),
    lambda ax: ax.axhline(3.6, ls=':'),
    lambda ax: ax.plot([0, 1, 2], [3, 3.4, 3.5], label='net')], ids=['value', 'rule', 'another line'])
def test_a_name_over_a_wide_bar_goes_past_it_where_anything_is_in_the_way(beside):
    ft.setup()
    fig, ax = plt.subplots(figsize=(5.9, 3.5))
    ax.bar([0, 1, 2], [3, 3, 3], color='.85')
    ax.plot([0, 1, 2], [3.2, 3.3, 3.6], label='GDP')
    beside(ax)
    ax.set_ylim(0, 5)
    edge = ax.containers[0][2]
    for name in ft.label_lines(ax):
        fig.canvas.draw()
        assert _text_box(name, fig).x0 > edge.get_window_extent().x1
    plt.close(fig)


def test_names_in_one_colour_stay_by_their_lines_in_a_crowded_margin():
    """The half line that tells two of them apart took a third away from its
    line, far enough to need a leader."""
    ft.setup()
    names = ['Euro area', 'United States', 'Portugal, excluding tourism', 'Spain', 'Rest of the world', 'Italy']
    styles = ['-', '--', ':', '-.', (0, (1, 3)), (0, (6, 1, 1, 1))]
    far = []
    for colors in (['k'] * 6, [f'C{i}' for i in range(6)]):
        fig, ax = plt.subplots(figsize=(5.9, 3.4))
        ends = np.array([3.0, 3.1, 3.2, 3.3, 3.45, 3.5])
        for name, end, style, color in zip(names, ends, styles, colors):
            ax.plot([0, 1], [0, end], color=color, ls=style, label=name)
        texts = ft.label_lines(ax, wrap=.13)
        assert [f for f in ft.collisions(fig) if f[1] == 'label/label'] == []
        boxes = [_text_box(t, fig) for t in texts]
        at = ax.transData.transform(np.column_stack([np.ones(6), ends]))[:, 1]
        far.append(max(abs((b.y0 + b.y1) / 2 - y) / b.height for b, y in zip(boxes, at)))
        plt.close(fig)
    assert far[0] <= max(far[1] + 0.5, 1.5) + 0.05
