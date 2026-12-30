"""Lines named in the plot, each name beside its line, with their first and
last values in the margins, from synthetic data.

    uv run python docs/gallery/names_inside.py

Writes names_inside.png beside this script and fails if any label overlaps
something, a name has no clear place of its own, or text runs off the
figure.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figtools as ft


def main():
    ft.setup()
    rng = np.random.default_rng(11)

    # Output per person in three regions relative to the national average:
    # one falls steeply towards it, two change places.
    years = np.arange(1995, 2025)
    t = years - 1995
    regions = {
        'Capital': 62 - 46 / (1 + np.exp(-(t - 13) / 4)),
        'Coast': -14 + 0.5 * t,
        'Interior': -5 - 0.45 * t,
    }

    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    first, last = [], []
    for name, path in regions.items():
        y = path + rng.normal(0, 0.8, len(years))
        ax.plot(years, y, label=name)
        first.append(f'{y[0]:+.0f}%'.replace('-', '−'))
        last.append(f'{y[-1]:+.0f}%'.replace('-', '−'))
    ft.refline(ax, 0, 'national average')
    ax.set_yticks([])   # the values at the lines' ends stand in for the axis
    ft.label_lines_inside(ax)
    ft.label_lines(ax, texts=first, side='left')
    ft.label_lines(ax, texts=last)

    found = ft.collisions(fig)
    if found:
        raise SystemExit(f'names_inside: labels collide: {found}')
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)


if __name__ == '__main__':
    main()
