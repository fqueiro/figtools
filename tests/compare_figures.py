"""Which figures does a change to the library alter?

    uv run python tests/compare_figures.py [REF] [--sheet FOLDER] [--script FILE ...]

Draws the same figures with the working copy and with the code of the git
reference REF (HEAD unless given), and lists those that differ and in what:
the labels' places, the axis limits, what the check reports, the values the
companion holds, where the labels stand in the files `save` writes, or the
pixels alone. Exits 0 when none differs and 1 when some do, which is an
answer rather than a failure: a refactoring must alter none, and a fix only
the figures it is about.

The tests state what must hold of a figure, that its labels are clear and in
order, and a label can move while all of it still holds. This is the check
on that. The figures are the gallery's, every way of placing a label beside
every kind of thing it must keep clear of, and crowded random ones; about a
minute in all. `--sheet` writes each figure that differs as a picture, before
beside after, for looking at. `--script` adds the figures a script saves with
`ft.save`, and those it writes with `savefig` alone, of which no file is
compared: it is run whole, as `python FILE` would run it, with `save`
replaced, so whatever else it writes it writes. A project's scripts need its
own environment: run this file with that project's Python.
"""

import argparse
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PARTS = 4   # processes per version


# --- the figures --------------------------------------------------------------

def _base(plt, np, ft):
    """A panel of three labelled lines, for the placers to work on."""
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    x = np.arange(2000, 2021)
    for i, name in enumerate(('North', 'Centre region', 'South and islands')):
        ax.plot(x, 1 + 0.4 * i + 0.03 * (x - 2000) * (i + 1) + 0.1 * np.sin(x / 2 + i), label=name)
    return fig, ax


def _packed_key(ax):
    from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
    ax.add_artist(AnchoredOffsetbox(loc='upper left', frameon=False, child=VPacker(
        children=[TextArea('observed'), TextArea('projected')], align='left', pad=0, sep=3)))


def _placers(ft, np):
    def area(ax):
        x = np.arange(2000, 2021)
        ft.label_area(ax, ax.fill_between(x, 0.2, 0.9, color='#dddddd', lw=0), 'an area')

    def starts(ax):
        ax.tick_params(labelleft=False)
        ft.label_lines(ax, side='left')

    return {
        'ends': ft.label_lines, 'starts': starts, 'inside': ft.label_lines_inside, 'area': area,
        'key': lambda ax: ft.key(ax, [('North', '#0077BB'), ('Centre region', '#CC3311')]),
        'points': lambda ax: ft.label_points(ax, [2004, 2005, 2015], [1.2, 1.25, 1.9], ['a', 'b', 'c']),
        'rule': lambda ax: ft.refline(ax, 1.3, 'the average'),
        'vertical rule': lambda ax: ft.refline(ax, 2010, 'reform', axis='x'),
        'shade': lambda ax: ft.shade(ax, 2007, 2010, 'crisis')}


def _obstacles(ft, np):
    x = np.arange(2000, 2021)
    gap = np.where((x > 2006) & (x < 2012), np.nan, 1.5)
    return {
        'nothing': lambda ax: None,
        'a gap': lambda ax: ax.plot(x, gap, color='0.4'),
        'steps': lambda ax: ax.plot(x[::5], [1.1, 1.8, 1.3, 2.0, 1.6], drawstyle='steps-post', color='0.4'),
        'a hidden line': lambda ax: ax.plot(x, 1.6 + 0 * x, visible=False),
        'plotted markers': lambda ax: ax.plot(x[::3], 1.4 + 0 * x[::3], 'o', ms=9, color='0.4'),
        'a scatter': lambda ax: ax.scatter(x[::3], 1.4 + 0 * x[::3], s=80, color='0.4'),
        'bars': lambda ax: ax.bar(x[::4], 1.2, width=2, color='0.8', zorder=0),
        'a band': lambda ax: ft.band(ax, x, 1.2 + 0 * x, 1.7 + 0 * x),
        'intervals': lambda ax: ax.vlines(x[::4], 1.0, 1.9, color='0.4'),
        'error bars': lambda ax: ax.errorbar(x[::4], 1.5 + 0 * x[::4], yerr=0.2, fmt='o', color='0.4'),
        'a text': lambda ax: ax.text(2003, 1.35, 'a note'),
        'a legend': lambda ax: ax.legend(['one', 'two', 'three']),
        'a packed key': _packed_key,
        'a second axis': lambda ax: ax.twinx().plot(x, 5 + 0.1 * (x - 2000), color='0.4'),
        'a log axis': lambda ax: ax.set_yscale('log'),
        'an inverted axis': lambda ax: ax.invert_xaxis()}


def _crowded(plt, np, ft, seed):
    """A random crowded figure, of a kind that depends on the seed."""
    r = np.random.default_rng(seed)
    names = ['North', 'Centre region', 'South', 'Islands and the coast', 'East', 'West', 'Abroad']
    fig, ax = plt.subplots(figsize=(5.9, 3.66))
    if seed % 4 == 3:
        p = r.normal(size=(16, 2))
        ax.scatter(p[:, 0], p[:, 1], s=20)
        ft.refline(ax, 0, 'zero', axis='x')
        ft.label_points(ax, p[:, 0], p[:, 1], [names[i % 7] for i in range(16)])
        return fig
    n, x = int(r.integers(2, 7)), np.arange(2000, 2021)
    ys = [np.cumsum(r.normal(0, 0.5, 21)) + r.uniform(0, 3) for _ in range(n)]
    for i, y in enumerate(ys):
        ax.plot(x[:21 - (i % 3) * 4], y[:21 - (i % 3) * 4], label=names[i])
    if seed % 2:
        ft.band(ax, x, ys[0] - 0.4, ys[0] + 0.4, color=ft.PALETTE[0])
    ft.refline(ax, float(ys[0].mean()), 'average')
    ft.shade(ax, 2007, 2010, 'crisis')
    if seed % 4 == 0:
        ft.label_lines(ax)
    elif seed % 4 == 1:
        ft.key(ax, [(names[i], ft.PALETTE[i]) for i in range(n)])
    else:
        ft.label_lines(ax, texts=[f'{y[-1]:.1f}' for y in ys])
        ft.label_lines_inside(ax)
    return fig


def _bunched(plt, np, ft, seed):
    """Lines ending close together, some of whose labels are pushed about as
    far from them as calls for a leader."""
    r = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(5.9, 3.2 + 0.2 * (seed % 3)))
    for i, end in enumerate(np.sort(r.uniform(0.4, 0.4 + 0.03 * (seed % 7 + 3), 5))):
        ax.plot([2000, 2020], [i / 4, end], label=f'series {i}')
    ft.label_lines(ax)
    return fig


# --- drawing them with one version --------------------------------------------

def draw(out, part, sheet, scripts):
    """Draw one part of the figures with the figtools on the path, and write
    what each shows to the JSON file `out`."""
    import matplotlib
    matplotlib.use('agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.figure import Figure

    import figtools as ft
    from figtools import digest

    warnings.simplefilter('ignore')
    savefig, save = Figure.savefig, ft.save
    shown, folder = {}, Path(tempfile.mkdtemp())

    def places(fig):
        """Each text's extent in fractions of the figure, and its leader."""
        r = fig.canvas.get_renderer()
        size = np.array([*fig.bbox.size, *fig.bbox.size])
        return [[t.get_text(),
                 *np.round(matplotlib.text.Text.get_window_extent(t, r).extents / size, 4).tolist(),
                 bool(getattr(t, 'arrow_patch', None) and t.arrow_patch.get_visible())]
                for ax in fig.axes for t in ax.texts]

    def record(name, fig, sizes, saves):
        """What the figure shows at each of `sizes`, the width by target, and
        in the files, if it `saves` any with `ft.save`."""
        seen = {'values': digest.companion('f', None, [], digest.describe(fig))}
        w0, h0 = fig.get_size_inches()
        for target, w in sizes.items():
            fig.set_size_inches(w, w * h0 / w0)
            seen[f'check {target}'] = sorted(map(list, ft.collisions(fig)))
            seen[f'labels {target}'] = places(fig)
            seen[f'limits {target}'] = [np.round([*ax.get_xlim(), *ax.get_ylim()], 6).tolist()
                                        for ax in fig.axes]
            seen[f'pixels {target}'] = hashlib.sha256(
                np.asarray(fig.canvas.buffer_rgba()).tobytes()).hexdigest()
            if sheet:
                image = Path(sheet) / f'{part}-{len(shown)}-{target}.png'
                plt.imsave(image, np.asarray(fig.canvas.buffer_rgba()))
                seen[f'image {target}'] = str(image)
            fig.set_size_inches(w0, h0)
            if not saves:
                continue
            # The files: writing one may place the labels again, at its own size.
            files = seen[f'files {target}'] = []

            def written(self, *args, files=files, **kw):
                savefig(self, *args, **kw)
                files.append([[round(float(v), 3) for v in t.get_position()]
                              for ax in self.axes for t in ax.texts])

            Figure.savefig = written
            try:
                save(fig, folder / 'f', targets=(target,), widths={target: w}, png=150)
            except RuntimeError:   # what the check reports is recorded above
                files.append('refused')
            finally:
                Figure.savefig = savefig
        shown[name] = seen

    def attempt(name, make, sizes=ft.TARGET_WIDTHS, saves=True):
        try:
            record(name, make(), sizes, saves)
        except Exception as e:   # an error is a result too: the other version may not raise it
            shown[name] = {'error': f'{type(e).__name__}: {e}'}
        plt.close('all')

    def run(script):
        """The figures a script saves, at the sizes it asks for, and those it
        writes with `savefig` alone."""
        got = []

        def saved(fig, path, targets=None, widths=None, **kw):
            sizes = ft.TARGET_WIDTHS | dict(widths or {})
            got.append((Path(path).name, fig, {t: sizes[t] for t in targets or sizes}))
            return []

        ft.save = saved
        Figure.savefig = lambda fig, *a, **k: got.append(('', fig, ft.TARGET_WIDTHS))
        # As in a notebook, or once a window is closed: the next plot starts a figure.
        show, plt.show = plt.show, lambda *a, **k: plt.close('all')
        there, sys.path[0:0] = os.getcwd(), [str(script.parent)]
        os.chdir(script.parent)
        try:
            runpy.run_path(str(script), run_name='__main__')
        except (Exception, SystemExit) as e:
            shown[f'{script.stem} stops'] = {'error': f'{type(e).__name__}: {e}'}
        finally:
            ft.save, Figure.savefig, plt.show = save, savefig, show
            os.chdir(there)
            del sys.path[0]
        named = {id(fig) for name, fig, _ in got if name}
        for i, (name, fig, sizes) in enumerate(got):
            if name or id(fig) not in named:
                attempt(f'{script.stem} {name or i or ""}'.strip(), lambda fig=fig: fig, sizes, bool(name))

    jobs = [lambda s=s: run(s) for s in scripts]
    if not scripts:
        jobs += [lambda s=s: run(s) for s in [*sorted((REPO / 'docs' / 'gallery').glob('*.py')),
                                              REPO / 'docs' / 'readme_figure.py']]

        def pair(place, obstacle):
            ft.setup()
            fig, ax = _base(plt, np, ft)
            _obstacles(ft, np)[obstacle](ax)
            _placers(ft, np)[place](ax)
            return fig

        jobs += [lambda p=p, o=o: attempt(f'{p} by {o}', lambda: pair(p, o))
                 for p in _placers(ft, np) for o in _obstacles(ft, np)]
        jobs += [lambda s=s, k=k, f=f: attempt(f'{k} {s}', lambda: (ft.setup(), f(plt, np, ft, s))[1])
                 for k, f, n in (('crowded', _crowded, 40), ('bunched', _bunched, 21)) for s in range(n)]
    for job in jobs[part::PARTS]:
        job()
    Path(out).write_text(json.dumps({'from': ft.__file__, 'figures': shown}), encoding='utf-8')


# --- comparing two versions ---------------------------------------------------

def _source(ref, folder):
    """The library as the git reference has it, unpacked under `folder`."""
    data = subprocess.run(['git', '-C', str(REPO), 'archive', '--format=zip', ref, 'src'],
                          capture_output=True, check=True).stdout
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(folder)
    return folder / 'src'


def _figures(source, tag, folder, sheet, scripts):
    """Start the processes that draw every figure with the library in `source`."""
    env = {**os.environ, 'PYTHONPATH': str(source), 'MPLBACKEND': 'agg', 'PYTHONUTF8': '1'}
    images = folder / f'{tag} images'
    images.mkdir()
    started = []
    for part in range(PARTS):
        out = folder / f'{tag}{part}.json'
        args = [sys.executable, __file__, '--draw', str(out), '--part', str(part)]
        args += ['--sheet', str(images)] if sheet else []
        args += [a for s in scripts for a in ('--script', str(s))]
        started.append((out, subprocess.Popen(args, env=env)))
    return started


def _collect(started, source):
    found = {}
    for out, process in started:
        if process.wait() != 0:
            sys.exit(f'compare_figures: drawing with {source} failed')
        drawn = json.loads(out.read_text(encoding='utf-8'))
        if not Path(drawn['from']).resolve().is_relative_to(Path(source).resolve()):
            sys.exit(f"compare_figures: drew with {drawn['from']}, not with {source}")
        found |= drawn['figures']
    return found


def _changes(a, b):
    """What differs between a figure's two records, in words."""
    if a is None or b is None:
        return ['drawn by one version only']
    if 'error' in a or 'error' in b:
        return [] if a == b else [f"before: {a.get('error', 'drawn')}; after: {b.get('error', 'drawn')}"]
    kinds = list(dict.fromkeys(k.split()[0] for k in {**a, **b} if not k.startswith('image')
                               and a.get(k) != b.get(k)))
    return ['pixels alone'] if kinds == ['pixels'] else [k for k in kinds if k != 'pixels']


def _reports(a, b):
    """What the check reports at each size in one version and not the other,
    and whether `save` writes the file in one version only."""
    for target in [k.split()[1] for k in a if k.startswith('check') and k in b]:
        for word, one, other in (('no longer', a, b), ('now', b, a)):
            here, there = one[f'check {target}'], other[f'check {target}']
            new = [f'{kind} {what}' for _, kind, what in here if [_, kind, what] not in there]
            if new:
                more = f' and {len(new) - 2} more' if len(new) > 2 else ''
                yield f'{target}, {word} reported: {"; ".join(new[:2])}{more}'
        was, is_ = ('refused' in r.get(f'files {target}', ()) for r in (a, b))
        if was != is_:
            yield f'{target}, {"NOW REFUSED" if is_ else "no longer refused"} by save'


def _picture(name, a, b, path):
    """The two versions of a figure side by side, at the first size at which
    the check says something else, or else at the first of all."""
    from PIL import Image, ImageDraw
    targets = [k.split()[1] for k in a if k.startswith('image')]
    target = next((t for t in targets if a[f'check {t}'] != b[f'check {t}']), targets[0])
    name = f'{name}, {target}'
    pair = [Image.open(r[f'image {target}']).convert('RGB') for r in (a, b)]
    w, h = sum(p.width for p in pair) + 30, max(p.height for p in pair) + 24
    both = Image.new('RGB', (w, h), '#cccccc')
    both.paste(pair[0], (0, 24))
    both.paste(pair[1], (pair[0].width + 30, 24))
    pen = ImageDraw.Draw(both)
    pen.text((6, 6), f'{name}: before', fill='black')
    pen.text((pair[0].width + 36, 6), 'after', fill='black')
    both.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('ref', nargs='?', default='HEAD')
    ap.add_argument('--sheet', help='folder for a picture of each figure that differs')
    ap.add_argument('--script', action='append', default=[], type=Path,
                    help='a script whose saved figures are compared, in place of the usual ones')
    ap.add_argument('--draw', help=argparse.SUPPRESS)
    ap.add_argument('--part', type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    scripts = [s.resolve() for s in a.script]
    if a.draw:
        draw(a.draw, a.part, a.sheet, scripts)
        return 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        old, new = _source(a.ref, tmp / 'before'), REPO / 'src'
        started = [_figures(s, t, tmp, a.sheet, scripts) for s, t in ((old, 'old'), (new, 'new'))]
        before, after = (_collect(p, s) for p, s in zip(started, (old, new), strict=True))
        differ = {name: c for name in {**before, **after}
                  if (c := _changes(before.get(name), after.get(name)))}
        print(f'{len(differ)} of {len({**before, **after})} figures differ from {a.ref}')
        for name in sorted(n for n in before if n.endswith(' stops')):
            print(f"  {name}, its later figures not drawn: {before[name]['error'][:200]}")
        for name, what in sorted(differ.items()):
            print(f'  {name}: {", ".join(what)}')
            for line in _reports(before.get(name) or {}, after.get(name) or {}):
                print(f'      {line}')
        if a.sheet:
            sheet = Path(a.sheet)
            sheet.mkdir(parents=True, exist_ok=True)
            for name in differ:
                pair = before.get(name) or {}, after.get(name) or {}
                if all('values' in r for r in pair):
                    _picture(name, *pair, sheet / f'{name.replace(" ", "_")}.png')
    return 1 if differ else 0


if __name__ == '__main__':
    sys.exit(main())
