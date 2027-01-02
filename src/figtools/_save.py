"""Writing a figure at the size of each destination, with its companion: `save`."""

import io
from pathlib import Path

import matplotlib as mpl
import numpy as np

from . import _style
from ._check import collisions
from ._engine import _draw_quietly, _hold_layout, _make_room, _writing
from ._fingerprint import (
    _FINGERPRINT_KEY,
    _figure_fingerprint,
    _pdf_key,
    _png_key,
    _stored_key,
    _stored_png_key,
    _with_fingerprint,
    _write_context,
)
from ._margins import _margin_fitter
from ._origin import _caller, _created, _recorded_path, _resolve
from ._style import _Drawn

# Physical widths, in inches, that `save` renders at, one per destination;
# defaults, which `save(..., widths=...)` adjusts or extends. 5.9in sits
# inside a 6 to 6.5 inch text column, the usual one of a 12pt article, with
# a little room to spare. 4.1in is the slot a figure usually gets on a 16:9
# beamer frame 6.3in wide, about two thirds of it, leaving room for a title
# and a line of text. Saved at final size and included at natural size
# (\includegraphics with no width option), type lands on the page at the
# exact point size the style chose; scaling at inclusion time is what
# un-sizes fonts.
TARGET_WIDTHS = {'paper': 5.9, 'slides': 4.1}


def _image_suffixes():
    """Extensions of the formats other than PDF that matplotlib saves to,
    which `save` refuses in a path: it writes PDFs, and would otherwise
    write `fig.png.pdf`.

    Read from matplotlib at each call rather than listed here, so a format
    a matplotlib release or a backend adds is refused too.
    """
    types = mpl.backend_bases.FigureCanvasBase.get_supported_filetypes()
    return {f'.{t.lower()}' for t in types} - {'.pdf'}


def _without_extension(path):
    """The path to write `<path>.pdf` at, or an error for one that names
    another format or no folder."""
    if path.suffix.lower() == '.pdf':
        path = path.with_suffix('')
    elif path.suffix.lower() in _image_suffixes():
        raise ValueError(f'save: writes PDFs, and PNGs beside them with png=, '
                         f'so give the path without an extension: '
                         f'{path.with_suffix("")} rather than {path}')
    if not path.parent.is_dir():
        raise FileNotFoundError(f'save: no such directory {path.parent}')
    return path


def _sizes(targets, widths):
    """The width in inches of each target to write, in the order to write
    them; `save` says what `targets` and `widths` may be."""
    widths = dict(widths or {})
    sizes = TARGET_WIDTHS | widths
    if targets is None:
        targets = ['paper', 'slides',
                   *(t for t in widths if t not in ('paper', 'slides'))]
    elif isinstance(targets, str):
        raise ValueError(f'save: targets is a sequence of names, such as '
                         f'({targets!r},), not the string {targets!r}')
    else:
        targets = list(targets)   # a generator would be spent after one check
    if not targets:
        raise ValueError('save: targets is empty, so nothing would be written')
    unknown = [t for t in targets if t not in sizes]
    if unknown:
        raise ValueError(f'save: unknown targets {unknown}; '
                         f'known: {sorted(sizes)}')
    left_out = [t for t in widths if t not in targets]
    if left_out:
        raise ValueError(f'save: widths names {left_out}, which targets '
                         f'{list(targets)} leaves out, so nothing would use '
                         f'those widths; add them to targets, or leave '
                         f'targets out to write paper, slides and every '
                         f'target widths names')
    return [(t, sizes[t]) for t in targets]


def save(fig, path, targets=None, widths=None, digest=None, png=None):
    """Write `path`.pdf for the paper and `path`_<target>.pdf for the rest.

    Each PDF is exactly its target's physical width, its height keeping the
    figure's aspect ratio. The figure is re-rendered at that size, letting
    the deferred label placement re-solve for it, and written whole rather
    than cropped to its content, so figures built alike come out the same
    size. `save` refuses a figure in which `collisions` finds anything at any
    of the sizes, labels that collide, text that runs off it or marks that do
    not show: a bad figure on disk outlives the session that could have
    noticed it. It then writes none of the files, so those
    of an earlier call stay as they were, in step with one another and with
    their companion. The figure is restored to its on-screen size
    afterwards.

    What stands around the panels takes more of a narrow figure than of a
    wide one, and matplotlib's constrained layout makes the room for it at
    each size. Under a style that leaves it off, as matplotlib's own does,
    `save` turns it on for the figure, which keeps it, if no layout was
    chosen for that figure; `label_lines` says what counts as one chosen.
    With a chosen one the margins are as it leaves them, and a text that
    does not fit there is refused as above. Margins that
    `fig.tight_layout()` fitted, as in the grids of seaborn and several
    figures of statsmodels, are as wide in inches at each size as the figure
    had them, and wider where a text would run off. They are given back
    afterwards. Those set by `subplots_adjust` alone keep their shares of
    the figure. Under the package's own style, where constrained layout is
    on, a figure whose layout `tight_layout()` switched off is drawn as it
    is.

    `path` names the files without an extension. A final '.pdf' is dropped;
    the extension of any other format matplotlib saves to ('.png', '.pgf',
    '.svgz') is an error, since PDFs are written, and PNGs beside them only
    through `png`; any other suffix ('fig.v2') is part of the name.

    `png`, a resolution in dots per inch such as 150, also writes a PNG
    beside each PDF, `path`.png and `path`_<target>.png, drawn with it at
    the same size, for a page that shows images rather than PDFs: a
    Markdown note, a web page, a slide program. None, the default, writes
    none. A PNG carries in a text chunk a fingerprint like its PDF's, the
    resolution included, and is left as it is when current, as a PDF is.

    `targets` names the destinations to write. None, the default, writes
    paper and slides, then every other target `widths` names, in the order
    given. `widths` maps targets to widths in inches: a new name adds a
    target, as {'poster': 9.0} adds `path`_poster.pdf, and 'paper' or
    'slides' overrides its width in `TARGET_WIDTHS`. With `targets` given,
    each target `widths` names must be among them, so a width passed for
    a file that is not written is an error rather than ignored. A figure
    that passes at the paper's width and not at the slide's is saved with
    `targets=('paper',)`.

    Beside the PDFs, `save` writes a plain-text companion, `path`.digest.txt
    (see `figtools.digest.companion`): the figure's name; a line
    `source: <file>:<line>` giving where `save` was called, and one
    `created: <file>:<line>` giving where the figure was created; a line per PDF
    with its size; and the figure's digest, its plotted data, with every
    value, one per line. The PDFs and PNGs carry none of it, only their
    fingerprint (below), so a paper or a page that includes a figure
    carries none of its data, and the
    companion can be tracked in version control, where a change to the
    figure shows as a diff, while the PDFs are ignored. `digest` decides
    whether the companion holds the digest: None follows the choice made for
    all figures, on unless `set_digest(False)` or `setup(digest=False)`
    turned it off and neither turned it on since, and leaves the values out
    as well when the figure was drawn while it was off; True or False decides
    for this figure alone. Without it the companion holds the source line and
    says the digest is off. The PDF still draws every point at its exact
    place: `setup` says what to do with confidential observations.

    The companion covers the files of the last call alone. A slide version
    drawn apart, with a larger base, therefore takes a path of its own
    (`save(fig, 'share_talk', targets=('slides',))`): under the paper's path
    it would leave the paper's PDF with no companion that lists it. A file
    an earlier call wrote and this one does not, such as the PNG when `png`
    is dropped, stays on disk as it was, listed nowhere: delete it.

    The source line's file is relative to the companion's folder, with
    forward slashes (absolute where no relative path exists, as on another
    drive), and the line is the 1-based line of the call; the caller is the
    first stack frame outside figtools. Code run in a notebook kernel, as an
    editor runs a script cell by cell, is placed in the `.py` or `.qmd` file
    of the working directory whose lines hold the calling cell's lines as
    one contiguous block. When the caller cannot be placed with certainty (a
    cell found in no file or more than once, code run from a string), the
    line is left out.

    After it, a line `created: <file>:<line>` gives where the figure was
    created, written the same way: the innermost line of the calling code,
    past figtools, matplotlib and other libraries, that was running when
    pyplot created the figure (`plt.figure`, `plt.subplots`, `panels`), so
    a figure drawn in a function of its own and saved in a loop is placed
    in that function. It is noted through matplotlib's figure hooks, to which
    importing the package adds its own, so a figure created before that, or
    other than through pyplot, has no such line, nor has one whose place is
    not known for certain.

    The companion is written on every call that succeeds, through a
    temporary file, and only when its text differs from what the file holds
    other than in the line numbers of the call and of the creation, so
    rerunning unchanged code leaves it as it is, and so does code moved
    within its file: its lines are where the code was when the figure last
    changed.

    Each PDF carries, in its document catalog, which the LaTeX engines do
    not copy into a document that includes it, a fingerprint of what it was
    drawn from: the figure itself (its pickle, every artist, value, colour,
    font setting and size in it), the rcParams, the fonts matplotlib can
    find, the matplotlib and figtools versions, the target, its width, the
    digest choice and the calling file. A PDF whose fingerprint equals the
    one this call would write is current, and is left as it is, neither
    checked again nor rewritten, so rerunning a document writes only the
    figures that changed. The line of the call is not in the fingerprint,
    so code moved within its file leaves the PDF as it was, while a script
    moved or renamed rewrites it. A figure that carries code of your own, as
    one with a tick formatter you wrote does, has no fingerprint and is
    written every time, since the code may have changed; matplotlib's own
    formatters (`PercentFormatter`, a format string) leave it one. A font file
    replaced on disk under the same name is the one change to how a figure
    is drawn that the fingerprint misses. The fingerprint depends on the
    fonts of the machine that drew the figure, which is why it stays in the
    PDF and out of the companion.

    Returns the paths of the PDFs, each followed by its PNG when `png` is
    given, written now or found current; the companion's path is
    `path`.digest.txt.
    """
    # Imported here, not at the top: loaded with the package, the module could
    # not say that it is no command (`python -m figtools.digest`) without a
    # warning of Python's before it.
    from . import digest as _digest
    if digest is not None and not isinstance(digest, bool):
        raise TypeError(f'save: digest must be None, True or False, '
                        f'not {digest!r}')
    keep_digest = (_style._digest_on and not getattr(fig, '_figtools_digest_off', False)
                   if digest is None else digest)
    # A bool is an int to Python, and png=True would otherwise mean 1 dpi.
    if png is not None and (isinstance(png, bool) or not isinstance(png, (int, float))):
        raise TypeError(f'save: png is the resolution of the PNGs in dots per '
                        f'inch, such as png=150, or None for no PNG, not {png!r}')
    if png is not None and not (np.isfinite(png) and png > 0):
        raise ValueError(f'save: png must be a positive resolution in dots per '
                         f'inch, such as png=150, not {png!r}')
    path = _without_extension(Path(path))
    sizes = _sizes(targets, widths)
    w0, h0 = fig.get_size_inches()
    # Before the fingerprint, which the layout engine is part of: one for a
    # figure nobody chose a layout for, and for the rest the boxes they have.
    _make_room(fig)
    _hold_layout(fig)
    fit_margins, give_margins_back = _margin_fitter(fig)
    # Taken before any resizing, from the figure as the document left it. The
    # digest is read once, from the figure as handed over, so the companion
    # is the same whether or not the PDFs were current; nothing it holds
    # depends on the size the figure is drawn at.
    fingerprint = _figure_fingerprint(fig)
    context = _write_context() if fingerprint else None
    caller = _caller()
    source = _recorded_path(caller[0], path.parent) if caller else None
    creator = _resolve(_created.get(fig))
    described = _digest.describe(fig) if keep_digest else None
    written, files = [], []
    drawn = []   # each file to write and its bytes, written once every size has passed
    resized = False
    try:
        for t, w in sizes:
            stem = path.name + ('' if t == 'paper' else f'_{t}')
            out = path.with_name(stem + '.pdf')
            image = path.with_name(stem + '.png') if png else None
            outs = [out] + ([image] if image else [])
            files.append((out.name, w, w * h0 / w0))
            if image:
                files.append((image.name, w, w * h0 / w0, png))
            key = (_pdf_key(fingerprint, context, t, w, keep_digest, source)
                   if fingerprint else None)
            image_key = _png_key(key, png) if key and image else None
            pdf_current = key is not None and _stored_key(out) == key
            image_current = image is None or (
                image_key is not None and _stored_png_key(image) == image_key)
            if pdf_current and image_current:
                # Drawn from this same figure at this size, and checked
                # then: drawing and checking it again would give the same.
                written += outs
                continue
            resized = True
            fig.set_size_inches(w, w * h0 / w0)
            fit_margins()
            hits = collisions(fig)  # draws first, so placement re-solves
            if hits:
                what = '\n'.join(f'  panel {p} {kind:14} {msg}'
                                 for p, kind, msg in hits)
                raise RuntimeError(f'save: the figure fails the check at the {t} '
                                   f'size, no file written:\n{what}')
            # The whole figure, not the tight box that `setup`, and other
            # styles, set for other saves: that box crops to the drawn
            # content and pads it, so each file would miss its target width
            # by its own amount. There is nothing here for cropping to keep,
            # since the check above refuses text past the figure's edge.
            # Passing bbox_inches=None would not do: savefig reads None as
            # the rcParam. A file already current is left as it is.
            # The labels are held where the check above placed them (see
            # `_on_draw`), and the panels where it saw them, so the files
            # show what passed: the layout would otherwise run once more.
            _writing.add(fig)
            layout = fig.get_layout_engine()
            fig.set_layout_engine('none')
            try:
                with mpl.rc_context({'savefig.bbox': 'standard'}):
                    if not image_current:
                        data = io.BytesIO()
                        fig.savefig(data, format='png', dpi=png, metadata=(
                            {_FINGERPRINT_KEY: image_key} if image_key else None))
                        drawn.append((image, data.getvalue()))
                    if not pdf_current:
                        data = io.BytesIO()
                        fig.savefig(data, format='pdf')
                        drawn.append((out, _with_fingerprint(data.getvalue(), key) if key
                                      else data.getvalue()))
            finally:
                fig.set_layout_engine(layout)
                _writing.discard(fig)
            written += outs
    finally:
        # A figure every target found current was never resized or drawn
        # here, and is left as the document handed it over.
        if resized:
            fig.set_size_inches(w0, h0)
            give_margins_back()
            _draw_quietly(fig)
    for file, _ in drawn:   # one a viewer holds open raises here, before any is written
        if file.exists():
            file.open('r+b').close()
    for file, data in drawn:
        file.write_bytes(data)
    record = f'{source}:{caller[1]}' if source else None
    created = (f'{_recorded_path(creator[0], path.parent)}:{creator[1]}'
               if creator else None)
    _digest.write_companion(_digest.companion_path(path),
                            _digest.companion(path.name, record, files, described,
                                              created=created))
    return _Drawn(written)
