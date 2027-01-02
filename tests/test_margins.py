"""`save` on a figure whose margins `fig.tight_layout()` fitted, as seaborn's
grids and several figures of statsmodels have them: each size gets margins as
wide, in inches, as the figure had.
"""

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import figtools as ft
from figtools import _margins
from figtools._check import _drawn_texts
from figtools._engine import _hold_layout


@pytest.fixture(autouse=True)
def _matplotlibs_own_style():
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        yield
    plt.close('all')


def _grid(n=2, size=(10, 4)):
    """A row of panels with long numbers and labels at their edges."""
    fig, axes = plt.subplots(1, n, figsize=size)
    for k, ax in enumerate(axes):
        ax.plot([0, 1, 2], [0, 10_000, 20_000 + k], label='series')
        ax.set(xlabel='Years since the reform', ylabel='Earnings (euros)', title=f'Panel {k}', xticks=[0, 1, 2])
    return fig


def _inches(fig):
    """The four margins of a figure."""
    at, (w, h) = fig.subplotpars, fig.get_size_inches()
    return np.array([at.left * w, (1 - at.right) * w, at.bottom * h, (1 - at.top) * h])


def _as_it_is(fig):
    pars = fig.subplotpars
    return ([vars(pars)[name] for name in ('left', 'right', 'bottom', 'top', 'wspace', 'hspace')],
            [(ax.get_position(original=True).bounds, ax.get_in_layout()) for ax in fig.axes],
            fig.get_layout_engine(), fig.get_size_inches().tolist())


def _resized(fig, width):
    """`fig` as `save` has it while it writes the size `width`."""
    fit, give_back = _margins._margin_fitter(fig)
    fig.set_size_inches(width, width * fig.get_figheight() / fig.get_figwidth())
    fit()
    return give_back


def test_the_margins_of_tight_layout_are_fitted_at_each_size(tmp_path):
    fig = _grid()
    fig.tight_layout()
    fig.canvas.draw()
    before = _as_it_is(fig)
    for _ in range(2):   # the first leaves what matplotlib notes as it draws at another size
        written = ft.save(fig, tmp_path / 'fig')
        assert _as_it_is(fig) == before
    times = [path.stat().st_mtime_ns for path in written]
    ft.save(fig, tmp_path / 'fig')
    assert [path.stat().st_mtime_ns for path in written] == times   # the same figure, so none is drawn again


def test_without_it_the_labels_would_run_off(tmp_path):
    """What the one above shows: at the margins it was given, this figure is
    refused."""
    fig = _grid()
    fig.tight_layout()
    fig.set_size_inches(4.1, 1.64)
    assert {kind for _, kind, _ in ft.collisions(fig)} >= {'text/edge'}


def test_a_margin_is_as_wide_in_inches_at_any_size():
    """Among them those widened by hand after the call, for a title, and the
    one seaborn leaves for its legend."""
    fig = _grid()
    fig.tight_layout()
    fig.subplots_adjust(top=.8, right=.85)
    fig.suptitle('A title')
    fig.canvas.draw()
    was = _inches(fig)
    gap = np.diff([ax.get_position().x0 * 10 for ax in fig.axes])[0] - fig.axes[0].get_position().width * 10
    _resized(fig, 7)
    np.testing.assert_allclose(_inches(fig), was)
    a, b = (ax.get_position() for ax in fig.axes)
    assert (b.x0 - a.x1) * 7 == pytest.approx(gap)


def test_a_name_written_after_the_call_has_its_room(tmp_path):
    fig = _grid()
    fig.tight_layout()
    ft.label_lines(fig.axes[1], texts=['a long name'])
    before = _as_it_is(fig)
    ft.save(fig, tmp_path / 'fig', targets=('paper',))
    assert _as_it_is(fig) == before
    _resized(fig, 5.9)
    name = next(t for _, t in _drawn_texts(fig) if t.get_text() == 'a long name')
    assert name.get_window_extent().x1 <= fig.bbox.x1


def test_a_panel_placed_by_hand_stays_where_it_is():
    fig = _grid(3)
    fig.tight_layout()
    fig.axes[2].set_position([.7, .3, .1, .2])
    give_back = _resized(fig, 5)
    assert fig.axes[2].get_position(original=True).bounds == pytest.approx((.7, .3, .1, .2))
    give_back()
    assert fig.axes[2].get_position(original=True).bounds == pytest.approx((.7, .3, .1, .2))


def test_a_figure_with_no_room_for_its_panels_is_left_to_the_check():
    fig = _grid(6, size=(18, 3))
    fig.tight_layout()
    _resized(fig, 4.1)
    assert ft.collisions(fig)


def _by_hand(fig):
    fig.subplots_adjust(left=.2, bottom=.2)


def _never(fig):
    pass


def _held(fig):
    """One that `save` has already given an engine that keeps the boxes."""
    _by_hand(fig)
    _hold_layout(fig)


@pytest.mark.parametrize('place', [_by_hand, _never, _held])
def test_margins_that_tight_layout_did_not_fit_are_left_alone(place):
    fig = _grid()
    place(fig)
    was = _as_it_is(fig)[:2]
    _resized(fig, 5)
    assert _as_it_is(fig)[:2] == was


def test_under_the_packages_style_nothing_is_fitted():
    with ft.style():
        fig = _grid()
        with pytest.warns(UserWarning):   # constrained layout is on, and matplotlib says so
            fig.tight_layout()
        was = _as_it_is(fig)[:2]
        _resized(fig, 5)
        assert _as_it_is(fig)[:2] == was
