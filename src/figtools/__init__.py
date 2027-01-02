"""Tools for matplotlib figures.

`save` writes each figure with a text file beside it: the line of code that
created the figure and the line that saved it, and the values it plots, so
that a figure can be traced to its code and a change to it shows in version
control. The label helpers name series beside their lines instead of in a
legend, clear of one another and of the data, and `collisions` measures the
drawn figure for text that overlaps, which `save` refuses to write. There
are functions for plot types that matplotlib does not have or makes long,
and an optional style: everything here follows whatever matplotlib settings
are in force, and one call to `setup()` at the top of a document applies the
package's own, inspired by Kieran Healy's *Data Visualization*, to every
figure in it (`style()` does so inside a `with` block and undoes it on
leaving, for code that shares a process with other plotting). With either,
each figure is saved at the physical size of the paper column and of the
slide, unless other widths are given.

Importing the package does one thing to matplotlib: it adds a hook to the
list pyplot calls with every figure it creates (`figure.hooks` in the
rcParams, and in the defaults they are reset to), which notes the line of
code that created the figure. No figure looks any different for it, and the
note is written nowhere but in the companion of a figure given to `save`.
Should the hook fail, the figure is drawn all the same, and a warning names
the package, what it could not note and the error. Code that puts a list of
its own in `figure.hooks` takes the hook away, and `setup()` puts it back;
without it a companion has no `created:` line.

`python -m figtools` prints a guide to its use, and `python -m figtools
readme` the reasons behind it.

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
scatter included: `set_digest(False)` turns it off under any style, as
`setup(digest=False)` does with the package's, until one of them turns it on
again, and `save(..., digest=False)` leaves it out of one figure's companion.
The PDF still draws each point at its exact place; `setup` says what to do
with confidential data.
"""

from sys import modules as _modules
from types import ModuleType as _ModuleType

from ._check import collisions
from ._label_area import label_area
from ._label_inside import label_lines_inside
from ._label_lines import label_lines
from ._label_points import key, label_last, label_points
from ._plots import band, binscatter, dotplot, label_scatter, panels, pointrange
from ._rules import refcurve, refline, shade
from ._save import TARGET_WIDTHS, save
from ._style import (
    BASE_SIZE,
    GREY,
    PALETTE,
    __version__,
    _arm_creation_hook,
    grid_axis,
    set_digest,
    setup,
    style,
)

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
    'set_digest',
    'setup',
    'shade',
    'style',
]


_INSTEAD = {
    'BASE_SIZE': 'pass base= to setup',
    'GREY': "change its entries before setup, or before any figure, as in ft.GREY['rule'] = '0.3'",
    'PALETTE': 'change its colours before setup, whose style it is of, as in ft.PALETTE[:] = [...]',
    'TARGET_WIDTHS': "pass widths= to save, or change an entry, as in ft.TARGET_WIDTHS['paper'] = 6.2",
}


class _Package(_ModuleType):
    """The package, which refuses a new value for one of its constants. The
    functions read each where it is defined, so the assignment would leave a
    figure at the old width or in the old colours without a word."""

    def __setattr__(self, name, value):
        if name in _INSTEAD:
            raise AttributeError(f'figtools.{name} cannot be given a new value: {_INSTEAD[name]}')
        super().__setattr__(name, value)


_modules[__name__].__class__ = _Package


# The one thing importing the package does to matplotlib (see the top).
_arm_creation_hook()
