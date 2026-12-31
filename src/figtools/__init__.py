"""A figure style and plotting helpers for research documents.

One call to `setup()` at the top of a document, and every figure in it
matches every other figure drawn with the package. Beyond the style, the
package does four things: it keeps beside each saved figure the values it
plots and the place in the code that made it, so the figure leads back to
both; it names series with direct labels that place themselves clear of one
another and of the data; it measures a drawn figure for any label that
collides with something (`collisions`), and `save` refuses to write one that
does; and it exports each figure at the physical size of its destination,
the paper column and the slide. Helpers cover the plot types common in
empirical work (time series with bands, dot plots, pointranges, binned and
labelled scatters). `style()` applies the same inside a `with` block and
undoes it on leaving, for code that shares a process with other plotting.

`python -m figtools` prints a guide to its use, and `python -m figtools
readme` the reasons behind the style, inspired by Kieran Healy's *Data
Visualization*.

The drawing helpers return what they drew (the lines, labels, bands and
markers, for restyling), in a list that a notebook displays as nothing, so
a helper call ending a cell prints no output between the figure and its
caption. `binscatter` returns its bin means and slope the same way.

Every figure `save` writes has a digest of its plotted data (`digest`), so
a reader that cannot see the image, a program or a language model working
from the paper, can still read the figure: its series, values, rules and
annotations. `save` writes it, with the lines of code that created the
figure and that called `save`, into a plain-text companion beside the PDFs.
No figure file carries it, so neither does a paper or a page that includes
one. The digest holds the plotted values themselves, the observations of a
scatter included: `setup(digest=False)` turns it off, and
`save(..., digest=False)` leaves it out of one figure's companion.
"""

from ._check import collisions
from ._label_area import label_area
from ._label_inside import label_lines_inside
from ._label_lines import label_lines
from ._label_points import key, label_last, label_points
from ._plots import band, binscatter, dotplot, label_scatter, panels, pointrange
from ._rules import refcurve, refline, shade
from ._save import TARGET_WIDTHS, save
from ._style import BASE_SIZE, GREY, PALETTE, __version__, grid_axis, setup, style

__all__ = [
    'BASE_SIZE',
    'GREY',
    'PALETTE',
    'TARGET_WIDTHS',
    '__version__',
    'band',
    'binscatter',
    'collisions',
    'dotplot',
    'grid_axis',
    'key',
    'label_area',
    'label_last',
    'label_lines',
    'label_lines_inside',
    'label_points',
    'label_scatter',
    'panels',
    'pointrange',
    'refcurve',
    'refline',
    'save',
    'setup',
    'shade',
    'style',
]
