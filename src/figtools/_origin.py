"""Where in the user's code a figure was created and saved."""

import linecache
import os
import re
import sys
import sysconfig
import weakref
from functools import cache
from pathlib import Path

from ._engine import _hold_layout

# The files of the working directory a notebook cell's code is looked for in:
# scripts an editor runs cell by cell, and documents holding Python chunks.
_DOCUMENT_SUFFIXES = ('.py', '.qmd')


def _in_package(frame):
    """Whether a stack frame runs figtools' own code."""
    name = frame.f_globals.get('__name__', '')
    return name == __package__ or name.startswith(__package__ + '.')


def _origin(frame):
    """Where `frame` runs, for `_resolve` to place: ('file', path, line) for
    a script or module, ('cell', the cell's lines, line) for a notebook
    cell, or None for code with no file, such as a string run by `exec`.

    A notebook cell is compiled from text under a temporary file's name, its
    lines counted from the top of the cell, so its place in the document it
    came from is looked up later, by `_resolve`.
    """
    if frame is None or frame.f_lineno is None:
        return None
    name, line = frame.f_code.co_filename, frame.f_lineno
    entry = linecache.cache.get(name)
    if entry is not None and len(entry) == 4 and entry[1] is None:
        # Source registered as text with no modification time, as IPython
        # registers each cell it runs, whether or not a file of that name
        # exists: the debugger writes cells out under the same name.
        return 'cell', entry[2], line
    if os.path.isabs(name) and os.path.isfile(name):
        return 'file', Path(name), line
    return None


def _resolve(origin):
    """An `_origin` as an absolute path and a 1-based line, or None when they
    cannot be known for certain, since a wrong record is worse than none: a
    cell is placed in its document by `_cell_source`."""
    if origin is None:
        return None
    kind, where, line = origin
    return _cell_source(where, line) if kind == 'cell' else (where, line)


def _caller():
    """The file and line that called `save`, from the first stack frame
    outside figtools (see `_resolve`)."""
    frame = sys._getframe(1)
    while frame is not None and _in_package(frame):
        frame = frame.f_back
    return _resolve(_origin(frame))


# The figure hook `setup` adds to matplotlib's, which pyplot calls with every
# figure it creates (`plt.figure`, `plt.subplots`, `panels`).
_CREATION_HOOK = f'{__name__}:_note_creation'


# Where each figure was created, as `_origin` gives it, for the `created:`
# line of its companion. Kept beside the figures rather than on them: the
# fingerprint pickles the figure, so a line number stored on it would rewrite
# the figure's PDFs whenever code above the figure moved.
_created = weakref.WeakKeyDictionary()


@cache
def _library_roots():
    """The folders of Python's standard library, resolved, as `_in_library`
    compares them."""
    paths = sysconfig.get_paths()
    return {os.path.normcase(os.path.realpath(paths[k])) for k in ('stdlib', 'platstdlib')
            if paths.get(k)}


def _in_library(frame):
    """Whether a stack frame runs library code rather than the user's:
    figtools, matplotlib, any installed package, Python's standard library
    or a frozen module."""
    if _in_package(frame):
        return True
    if frame.f_globals.get('__name__', '').split('.')[0] in ('matplotlib', 'mpl_toolkits'):
        return True
    name = frame.f_code.co_filename
    return name.startswith('<frozen ') or _is_library_file(name)


def _is_library_file(name):
    """Whether a file belongs to an installed package, told by a
    `site-packages` or `dist-packages` folder in its path, which holds
    however the environment is reached, as through a link to a shared cache;
    or to the standard library, told by its folder, both resolved."""
    if {'site-packages', 'dist-packages'} & {p.lower() for p in Path(name).parts}:
        return True
    real = os.path.normcase(os.path.realpath(name))
    return any(real.startswith(root + os.sep) for root in _library_roots())


def _note_creation(fig):
    """Note where `fig` is being created: the innermost frame of the user's
    code, past figtools, matplotlib and every other library, so that a
    figure `panels` or a library such as pandas creates for the user is
    placed at the user's call. Run by pyplot through matplotlib's figure
    hooks (`setup` adds it). Only the frame's place is kept; `save` looks a
    notebook cell up in its document when it writes the companion.

    The figure's layout is held here too (`_hold_layout`), since a notebook
    may display the figure, or the code write it with `savefig`, before
    `save` is called."""
    _hold_layout(fig)
    frame = sys._getframe(1)
    while frame is not None and _in_library(frame):
        frame = frame.f_back
    origin = _origin(frame)
    if origin is not None:
        _created[fig] = origin


def _source_lines(text):
    """A file's lines as Python numbers them, which `str.splitlines` does
    not: it also breaks at form feeds and other characters a string may
    hold. Trailing whitespace is dropped, so that it decides no match."""
    return [line.rstrip() for line in re.split(r'\r\n|\r|\n', text)]


def _cell_source(cell, line):
    """The document and line of line `line` of a notebook cell whose source
    is `cell`, a list of lines: where the cell's lines appear as one
    contiguous block in a script or document of the working directory
    (`_DOCUMENT_SUFFIXES`). None unless they appear exactly once, in a
    single file, since a block found twice, or in a file that could not be
    read, could be either copy."""
    block = _source_lines(''.join(cell))
    while block and not block[-1]:
        block.pop()
    if not block or not 1 <= line <= len(block):
        return None
    found = []
    for doc in Path.cwd().iterdir():
        if doc.suffix not in _DOCUMENT_SUFFIXES or not doc.is_file():
            continue
        try:
            lines = _source_lines(doc.read_text(encoding='utf-8', errors='replace'))
        except OSError:
            return None
        found += [(doc, i + line) for i in range(len(lines) - len(block) + 1)
                  if lines[i] == block[0] and lines[i:i + len(block)] == block]
        if len(found) > 1:
            return None
    return found[0] if found else None


def _recorded_path(source, folder):
    """`source` as a companion in `folder` records it: relative to that folder,
    with forward slashes, or absolute where no relative path exists, as on
    another drive. Both are resolved first, so that a folder reached
    through a junction or link and a file reached by its real path still
    give the path between them that holds from either spelling."""
    source, folder = os.path.realpath(source), os.path.realpath(folder)
    try:
        path = os.path.relpath(source, folder)
    except ValueError:
        path = source
    return Path(path).as_posix()
