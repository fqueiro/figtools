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
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import figtools as ft
from figtools import _style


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


def _companion(path):
    return path.with_name(path.name + '.digest.txt').read_text(encoding='utf-8')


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


def test_an_error_in_the_note_stops_no_figure(monkeypatch, tmp_path):
    """Which may have nothing to do with the package."""
    def broken(fig, frame):
        raise OSError('no such place')
    monkeypatch.setattr(_style, '_note_creation', broken)
    assert 'created: ' not in _saved(plt.figure(), tmp_path / 'fig')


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


def test_the_last_choice_of_the_digest_holds(tmp_path):
    ft.set_digest(False)
    with ft.style():
        assert not _holds_values(_line(), tmp_path / 'fig')
    with ft.style(digest=True):
        assert _holds_values(_line(), tmp_path / 'fig')
    assert not _holds_values(_line(), tmp_path / 'fig')
    ft.setup()
    assert _holds_values(_line(), tmp_path / 'fig')
    ft.setup(digest=False)
    ft.set_digest(True)
    assert _holds_values(_line(), tmp_path / 'fig')


@pytest.mark.parametrize('wrong', [None, 0, 'off'])
def test_the_digest_is_turned_on_or_off_by_true_or_false(wrong):
    with pytest.raises(TypeError, match='set_digest: on must be True or False'):
        ft.set_digest(wrong)
