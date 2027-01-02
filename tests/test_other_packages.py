"""Figures that seaborn, pandas, plotnine and statsmodels draw: `save` writes
them, the label helpers name their series, and the digest holds their values
under the right names. figtools imports none of the four.
"""

import os
import subprocess
import sys

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import figtools as ft
from figtools.digest import describe

pd = pytest.importorskip('pandas')
# The library runs without them, and so does the rest of its suite.
sns = pytest.importorskip('seaborn')
p9 = pytest.importorskip('plotnine')
sm = pytest.importorskip('statsmodels.api')
so = pytest.importorskip('seaborn.objects')

YEARS = np.arange(2000, 2011)
PLACES = {'North': 1.0, 'Centre': 2.5, 'South': 4.0}
LONG = pd.DataFrame([{'year': int(t), 'pay': level + (t - 2000) * .2, 'place': place, 'men': men}
                     for place, base in PLACES.items() for men, more in (('men', .5), ('women', 0))
                     for t in YEARS for level in [base + more]])
MEN = LONG[LONG.men == 'men']
LAST = {place: base + 2.5 for place, base in PLACES.items()}   # of the men, in the last year


@pytest.fixture(autouse=True)
def _matplotlibs_own_style():
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        yield
    plt.close('all')


def _axes():
    return plt.subplots()[1]


def _seaborn(**kw):
    return sns.lineplot(MEN, x='year', y='pay', ax=_axes(), **kw)


def _objects():
    ax = _axes()
    so.Plot(MEN, x='year', y='pay', color='place').add(so.Line()).on(ax).plot()
    return ax


def _plotnine(**aes):
    return (p9.ggplot(MEN, p9.aes('year', 'pay', **aes)) + p9.geom_line()).draw().axes[0]


LINES = {
    'seaborn': lambda: _seaborn(hue='place'),
    'seaborn, by dashes': lambda: _seaborn(style='place'),
    'seaborn, by both and with markers': lambda: _seaborn(hue='place', style='place', markers=True),
    'seaborn grid': lambda: sns.relplot(MEN, x='year', y='pay', hue='place', kind='line').ax,
    'seaborn.objects': _objects,
    'pandas': lambda: MEN.pivot(index='year', columns='place', values='pay').plot(ax=_axes()),
    'plotnine': lambda: _plotnine(color='place'),
    'plotnine, by dashes': lambda: _plotnine(linetype='place')}


@pytest.mark.parametrize('draw', LINES.values(), ids=LINES)
def test_each_line_has_its_own_name(draw):
    ax = draw()
    (panel,) = describe(ax.figure)['panels']
    assert {s['label']: s['y'][-1] for s in panel['series']} == pytest.approx(LAST)
    assert {t.get_text(): float(t.xy[1]) for t in ft.label_lines(ax)} == pytest.approx(LAST)


def test_a_line_named_by_two_parts_of_the_legend():
    ax = sns.lineplot(LONG, x='year', y='pay', hue='place', style='men', ax=_axes())
    (panel,) = describe(ax.figure)['panels']
    assert {s['label']: s['y'][0] for s in panel['series']} == pytest.approx(
        {f'{place}, {men}': base + more for place, base in PLACES.items() for men, more in (('men', .5), ('women', 0))})


def test_lines_of_several_units_in_one_colour_are_an_error():
    ax = sns.lineplot(LONG, x='year', y='pay', hue='place', units='men', estimator=None, ax=_axes())
    with pytest.raises(ValueError, match="'North' fits 2 lines .*; pass texts=, a name for each of the 6 lines"):
        ft.label_lines(ax)


def test_of_plotnine_without_a_legend_the_lines_are_named_by_hand(tmp_path):
    def draw(**theme):
        plot = p9.ggplot(MEN, p9.aes('year', 'pay', color='place')) + p9.geom_line()
        return (plot + p9.theme(legend_position='none', **theme)).draw().axes[0]
    with pytest.raises(ValueError, match='pass texts=, a name for each of the 3 lines in the order they were drawn'):
        ft.label_lines(draw())
    ax = draw(plot_margin_right=.15)   # plotnine lays the figure out itself, and knows of no name in the margin
    ft.label_lines(ax, texts=['Centre', 'North', 'South'])
    (panel,) = describe(ax.figure)['panels']
    assert {s['label']: s['y'][-1] for s in panel['series']} == pytest.approx(LAST)
    ft.save(ax.figure, tmp_path / 'fig')


def test_names_under_the_legend_plotnine_keeps_are_reported():
    ax = _plotnine(color='place')
    ft.label_lines(ax)
    assert {kind for _, kind, _ in ft.collisions(ax.figure)} >= {'label/label'}


def test_names_take_the_place_of_a_legend(tmp_path):
    for draw, take_off in ((LINES['seaborn'], lambda ax: ax.get_legend().remove()),
                           (LINES['seaborn grid'], lambda ax: ax.figure.legends[0].remove()),
                           (LINES['seaborn.objects'], lambda ax: ax.figure.legends.clear())):
        ax = draw()
        ax.set_xticks([2000, 2005, 2010])
        ft.label_lines(ax)
        take_off(ax)
        ft.save(ax.figure, tmp_path / 'fig')
        (panel,) = describe(ax.figure)['panels']
        assert {s['label']: s['y'][-1] for s in panel['series']} == pytest.approx(LAST)


def test_the_key_is_read_off_the_legend():
    ax = sns.barplot(LONG, x='place', y='pay', hue='men', errorbar=None, ax=_axes())
    ax.get_legend().remove()
    assert [t.get_text() for t in ft.key(ax)] == ['men', 'women']
    ax = (p9.ggplot(LONG, p9.aes('year', 'pay', color='men')) + p9.geom_point()).draw().axes[0]
    assert [t.get_text() for t in ft.key(ax)] == ['men', 'women']


# --- what `save` writes -------------------------------------------------------------

def _grid(draw, **kw):
    return lambda: draw(LONG, x='year', y='pay', **kw).set(xticks=[2002, 2008]).figure


def _heat_map():
    wide = MEN.pivot(index='place', columns='year', values='pay')
    return sns.heatmap(wide.iloc[:, :5], cbar_kws={'label': 'pay'}, ax=_axes()).figure


def _objects_on_their_own():
    """Seaborn leaves the legend off the figure, for a notebook to widen."""
    plot = so.Plot(LONG, x='year', y='pay', color='place').add(so.Line(), so.Agg()).add(so.Band(), so.Est())
    fig = plt.figure()
    plot.scale(x=so.Continuous().tick(at=[2000, 2005, 2010])).on(fig).plot()
    (legend,) = fig.legends
    legend.set_loc('outside right center')
    legend.set_bbox_to_anchor(None)
    return fig


def _regression():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({'const': 1., 'age': rng.normal(0, 1, 50), 'tenure': rng.normal(0, 1, 50)})
    return sm.graphics.plot_partregress_grid(sm.OLS(x.sum(axis=1) + rng.normal(0, 1, 50), x).fit())


SAVED = {
    'panels of lines, seaborn': _grid(sns.relplot, kind='line', hue='place', col='men'),
    'fits with bands, seaborn': _grid(sns.lmplot, hue='place', col='men'),
    'violins, seaborn': lambda: sns.catplot(LONG, x='place', y='pay', kind='violin').figure,
    'estimates, seaborn': lambda: sns.catplot(LONG, x='place', y='pay', hue='men', kind='point').figure,
    'heat map, seaborn': _heat_map,
    'pairs, seaborn': lambda: sns.pairplot(LONG[['pay', 'year']]).figure,
    'lines and bands, seaborn.objects': _objects_on_their_own,
    'dates, pandas': lambda: pd.Series(np.arange(40.), pd.date_range('2000', periods=40, freq='MS')).plot().figure,
    'panels, plotnine': lambda: (p9.ggplot(LONG, p9.aes('year', 'pay', color='place')) + p9.geom_line()
                                 + p9.facet_wrap('men') + p9.scale_x_continuous(breaks=[2002, 2008])).draw(),
    'a theme, plotnine': lambda: (p9.ggplot(LONG, p9.aes('place', 'pay', fill='men')) + p9.geom_boxplot()
                                  + p9.theme_bw() + p9.theme(legend_position='bottom')).draw(),
    'partial regressions, statsmodels': _regression}


@pytest.mark.parametrize('draw', SAVED.values(), ids=SAVED)
def test_it_is_saved_at_both_sizes_and_given_back(draw, tmp_path):
    fig = draw()
    fig.draw_without_rendering()   # which is when plotnine places its panels
    size, places = fig.get_size_inches().tolist(), [ax.get_position(original=True).bounds for ax in fig.axes]
    engine = fig.get_layout_engine()
    ft.save(fig, tmp_path / 'fig')
    assert fig.get_size_inches().tolist() == size
    if engine is not None:   # without one, `save` chooses one, which the figure keeps
        np.testing.assert_allclose([ax.get_position(original=True).bounds for ax in fig.axes], places)


# --- what the digest holds ------------------------------------------------------------

def test_the_panels_of_a_grid_have_the_names_of_its_legend():
    d = describe(_grid(sns.relplot, kind='line', hue='place', col='men')())
    assert [p['title'] for p in d['panels']] == ['men = men', 'men = women']
    for more, panel in zip((.5, 0), d['panels']):
        assert {s['label']: s['y'][0] for s in panel['series'] if s['kind'] == 'line'} == pytest.approx(
            {place: base + more for place, base in PLACES.items()})
    assert [n['text'] for n in d['notes']] == ['place']


def test_bars_have_their_names_and_no_false_series_beside_them():
    ax = sns.barplot(LONG, x='place', y='pay', hue='men', errorbar=None, ax=_axes())
    (panel,) = describe(ax.figure)['panels']
    assert [(s['label'], s['value'][0]) for s in panel['series']] == [('men', pytest.approx(2.5)),
                                                                     ('women', pytest.approx(2))]
    assert [n.get('color') for n in panel['notes']] == [None, *(s['color'] for s in panel['series'])]


def test_a_heat_map_has_its_values_and_the_names_of_its_rows():
    (panel,) = describe(_heat_map())['panels']
    (grid,) = panel['images']
    assert panel['yticks'] == [[.5, 'Centre'], [1.5, 'North'], [2.5, 'South']] and grid['first_row'] == 0
    np.testing.assert_allclose(grid['values'], np.add.outer([3, 1.5, 4.5], .2 * np.arange(5)))
    assert panel['color_bars'] == ['pay']


def test_the_bands_of_seaborns_objects_are_read_as_bands():
    (panel,) = describe(_objects_on_their_own())['panels']
    assert [(s['kind'], s['label']) for s in panel['series']] == [
        *(('line', place) for place in PLACES), *(('band', f'band: {place}') for place in PLACES)]


def test_a_ribbon_of_plotnine_brings_no_line():
    frame = MEN.assign(lo=MEN.pay - 1, hi=MEN.pay + 1)
    plot = (p9.ggplot(frame, p9.aes('year', 'pay', color='place', fill='place'))
            + p9.geom_ribbon(p9.aes(ymin='lo', ymax='hi'), color='none', alpha=.3) + p9.geom_line())
    (panel,) = describe(plot.draw())['panels']
    assert sorted((s['kind'], s['label']) for s in panel['series']) == sorted(
        [*(('line', place) for place in PLACES), *(('band', f'band: {place}') for place in PLACES)])


def test_importing_figtools_imports_none_of_them():
    code = ("import sys, figtools, figtools.digest; "
            "print({'seaborn', 'pandas', 'plotnine', 'statsmodels', 'scipy'} & set(sys.modules))")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                         env=os.environ | {'MPLBACKEND': 'agg'})
    assert out.stdout.strip() == 'set()'
