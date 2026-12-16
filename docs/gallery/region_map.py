"""A region map with each region named in place: occupational choice by
wealth and ability, as in Evans and Jovanovic (1989), from a small model.

    uv run python docs/gallery/region_map.py

Writes region_map.png beside this script and fails if any label overlaps
something or runs off the figure.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figtools as ft


def main():
    ft.setup()

    # A firm run with ability theta and capital k earns theta * sqrt(k) - r * k,
    # and a bank lends at most lam times the founder's wealth, so k <= lam * a.
    # The founder runs the firm when its profit beats the wage, at the
    # optimal scale (2 theta)^2 when the limit allows it, constrained below.
    r, lam, wage = 0.25, 1.5, 1.0
    wealth = np.linspace(0, 12, 241)
    ability = np.linspace(0.6, 2.4, 181)
    a, theta = np.meshgrid(wealth, ability)
    optimal = (theta / (2 * r)) ** 2
    k = np.minimum(optimal, lam * a)
    profit = theta * np.sqrt(k) - r * k
    route = np.where(profit < wage, 0.0, np.where(k < optimal, 1.0, 2.0))

    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    regions = ax.contourf(wealth, ability, route, levels=[-0.5, 0.5, 1.5, 2.5],
                          colors=[ft.PALETTE[0], ft.PALETTE[1], ft.PALETTE[2]], alpha=0.2)
    ax.contour(wealth, ability, route, levels=[0.5, 1.5], colors=ft.GREY['rule'],
               linewidths=0.8)
    for value, name in ((0, 'wage work'), (1, 'entrepreneur, credit-constrained'),
                        (2, 'entrepreneur at full scale')):
        ft.label_area(ax, regions, name, value=value)
    ax.set_xlabel('Wealth')
    ax.set_ylabel('Entrepreneurial ability')

    found = ft.collisions(fig)
    if found:
        raise SystemExit(f'region_map: labels collide: {found}')
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)


if __name__ == '__main__':
    main()
