"""The fingerprint of what drew a file, by which `save` leaves a current one
alone: how it is computed, and how a PDF and a PNG carry it.
"""

import hashlib
import io
import itertools
import json
import pickle
import re
import sys
import types
from functools import cache, partial

import matplotlib as mpl
from matplotlib.transforms import TransformNode

from ._origin import _is_library_file
from ._style import __version__

# The key under which each PDF `save` writes carries the fingerprint of what
# it was drawn from; a later `save` that would draw the same thing finds the
# file current and leaves it as it is. It is the one entry figtools writes
# into a PDF, and it goes in the document catalog: pdfLaTeX, LuaLaTeX and
# XeLaTeX never copy an included PDF's catalog into the document that
# includes it, while pdfLaTeX and LuaLaTeX copy its document information.
_FINGERPRINT_KEY = 'figtools-fingerprint'
_FINGERPRINT_ENTRY = re.compile(rb'/' + _FINGERPRINT_KEY.encode() + rb'\s*\(([0-9a-f]{64})\)')
_STARTXREF = re.compile(rb'startxref\s+(\d+)\s+%%EOF')
_XREF_SUBSECTION = re.compile(rb'[ \t\r\n]*(\d+)[ \t]+(\d+)[ \t]*(?:\r\n|\r|\n)')
_XREF_ENTRY = re.compile(rb'(\d{10}) (\d{5}) ([nf])')


# A fixed protocol, so the pickle's bytes do not move with the default of the
# Python running the document.
_PICKLE_PROTOCOL = 5


# What goes into a pickle by name alone: classes, functions and functions
# behind functools' caches.
_BY_NAME = (type, types.FunctionType, type(cache(len)))


@cache
def _is_installed(obj):
    """Whether a function or class comes with Python or an installed package,
    figtools included, rather than from code the user may be editing."""
    name = obj.__module__ or ''
    if name.split('.')[0] in (__package__, 'matplotlib', 'mpl_toolkits'):
        return True
    file = getattr(sys.modules.get(name), '__file__', None)
    return name in sys.builtin_module_names if file is None else _is_library_file(file)


class _CanonicalPickler(pickle.Pickler):
    """Pickles a figure to the same bytes in every process that draws it,
    and every time.

    A transform keeps `_parents`, the transforms to invalidate when it
    changes, keyed by their memory addresses: bookkeeping for redrawing that
    says nothing about the picture, and the part of a figure's pickle that
    differs between two runs of the same code. It goes out empty. A
    callback registry pickles the next callback id it would hand out, and
    takes it from its counter as it does, so each pickle of the same figure
    would differ from the last and the fingerprint would depend on how often
    the figure had been pickled; the id goes out as 0. So does the counter
    behind an axis of categories, which from Python 3.14 does not pickle.

    A function or a class goes into a pickle by name alone, so a tick
    formatter whose code changed would leave the fingerprint, and the figure
    on disk, as they were. Library code changes when the library is
    upgraded; the user's own changes at any time, and with it whatever it
    reads, so a figure that carries some is refused.
    """

    def reducer_override(self, obj):
        if isinstance(obj, _BY_NAME) and not _is_installed(obj):
            raise pickle.PicklingError(f'{obj.__qualname__} is not library code')
        if isinstance(obj, itertools.count):
            return itertools.count, (0,)
        if isinstance(obj, TransformNode):
            reduced = obj.__reduce_ex__(_PICKLE_PROTOCOL)
            if len(reduced) > 2 and isinstance(reduced[2], dict) and '_parents' in reduced[2]:
                return (*reduced[:2], {**reduced[2], '_parents': {}}, *reduced[3:])
        if isinstance(obj, mpl.cbook.CallbackRegistry):
            # It pickles without what it calls, which may set what the figure
            # shows, as a second scale that follows the limits of the first.
            for call in [ref() for calls in obj.callbacks.values() for ref in calls.values()]:
                while isinstance(call, partial):   # matplotlib's own among them
                    call = call.func
                call = getattr(call, '__func__', call)
                call = call if isinstance(call, _BY_NAME) else type(call)
                if not _is_installed(call):
                    raise pickle.PicklingError(f'{call.__qualname__} is not library code')
            reduced = obj.__reduce_ex__(_PICKLE_PROTOCOL)
            if len(reduced) > 2 and isinstance(reduced[2], dict) and '_cid_gen' in reduced[2]:
                return (*reduced[:2], {**reduced[2], '_cid_gen': 0}, *reduced[3:])
        return NotImplemented


def _figure_fingerprint(fig):
    """The sha256 of the figure's canonical pickle: every artist, data
    array, colour, font setting and size it holds. None for a figure that
    does not pickle, as one with a tick formatter written by the user, which
    `save` then writes every time.
    """
    buffer = io.BytesIO()
    try:
        _CanonicalPickler(buffer, protocol=_PICKLE_PROTOCOL).dump(fig)
    except (pickle.PicklingError, TypeError, AttributeError):
        return None
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _write_context():
    """What a PDF depends on besides the figure, as text: the rcParams, which
    savefig and the PDF backend read as they write (the interactive
    backend's name left out, since it only says where figures show, and it
    differs between a notebook and a script); the fonts matplotlib can find;
    and the versions of the code that draws and writes.
    """
    from matplotlib import font_manager
    fonts = font_manager.fontManager
    return json.dumps({
        'rc': sorted((k, repr(v)) for k, v in mpl.rcParams.items()
                     if k not in ('backend', 'backend_fallback')),
        'fonts': sorted((f.fname, f.name, f.style, str(f.weight), str(f.stretch), f.variant)
                        for f in fonts.ttflist + fonts.afmlist),
        'matplotlib': mpl.__version__,
        'figtools': __version__,
    })


def _pdf_key(fingerprint, context, target, width, keep_digest, source):
    """The fingerprint one PDF carries: the figure's, with everything else
    that decides the file's bytes but the line of the call to `save`.
    `source` is the calling file as the PDF records it, or None."""
    fields = [fingerprint, context, target, width, keep_digest, source]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def _pdf_dict_end(data, i):
    """The index just past the PDF dictionary that opens at `data[i]`.

    Strings and comments inside it are skipped, so a `>>` or `)` they hold
    ends nothing.
    """
    depth, n = 0, len(data)
    while i < n:
        pair = data[i:i + 2]
        if pair == b'<<':
            depth += 1
            i += 2
            continue
        if pair == b'>>':
            depth -= 1
            i += 2
            if depth == 0:
                return i
            continue
        c = data[i]
        if c == 0x28:   # '(': a literal string, balanced, with backslash escapes
            level = 0
            while i < n:
                c = data[i]
                if c == 0x5C:
                    i += 2
                    continue
                level += (c == 0x28) - (c == 0x29)
                i += 1
                if level == 0:
                    break
            continue
        if c == 0x3C:   # '<' alone: a hexadecimal string
            i = data.index(b'>', i) + 1
            continue
        if c == 0x25:   # '%': a comment, to the end of its line
            while i < n and data[i] not in b'\r\n':
                i += 1
            continue
        i += 1
    raise ValueError('a PDF dictionary does not end')


def _pdf_trailer(data, xref):
    """The trailer dictionary that closes the cross-reference table at `xref`."""
    at = data.find(b'trailer', xref)
    if at < 0:
        raise ValueError('a cross-reference table has no trailer')
    at = data.index(b'<<', at)
    return data[at:_pdf_dict_end(data, at)]


def _pdf_object_offset(data, xref, number):
    """Where object `number` starts, from the classic cross-reference table
    at `xref` and those its trailers point back to; None when it is free or
    in none of them."""
    seen = set()
    while xref is not None and xref not in seen:
        seen.add(xref)
        if data[xref:xref + 4] != b'xref':
            raise ValueError('no classic cross-reference table where one should be')
        i = xref + 4
        while (m := _XREF_SUBSECTION.match(data, i)) is not None:
            first, count = int(m[1]), int(m[2])
            i = m.end()
            if first <= number < first + count:
                entry = _XREF_ENTRY.match(data, i + 20 * (number - first))
                if entry is None:
                    raise ValueError('a cross-reference entry is malformed')
                return int(entry[1]) if entry[3] == b'n' else None
            i += 20 * count
        prev = re.search(rb'/Prev\s+(\d+)', _pdf_trailer(data, xref))
        xref = int(prev[1]) if prev else None
    return None


def _pdf_catalog(data):
    """(the last trailer, the catalog's object number and generation, the
    start and end of the catalog's dictionary, the offset of the last
    cross-reference table) of a PDF with classic cross-reference tables, as
    matplotlib writes. ValueError for any other file, such as one whose
    cross-references are compressed streams."""
    if not data.startswith(b'%PDF-'):
        raise ValueError('not a PDF')
    ends = list(_STARTXREF.finditer(data))
    if not ends:
        raise ValueError('a PDF without startxref')
    xref = int(ends[-1][1])
    trailer = _pdf_trailer(data, xref)
    if b'/Encrypt' in trailer:
        raise ValueError('an encrypted PDF')
    root = re.search(rb'/Root\s+(\d+)\s+(\d+)\s+R', trailer)
    if root is None:
        raise ValueError('a PDF trailer without /Root')
    number, generation = int(root[1]), int(root[2])
    at = _pdf_object_offset(data, xref, number)
    head = re.compile(rb'%d\s+%d\s+obj\s*' % (number, generation)).match(data, at or 0)
    if at is None or head is None or data[head.end():head.end() + 2] != b'<<':
        raise ValueError('the catalog is not where the cross-reference table says')
    return trailer, number, generation, head.end(), _pdf_dict_end(data, head.end()), xref


def _with_fingerprint(data, key):
    """The bytes `data` of a PDF matplotlib wrote, with the fingerprint `key`
    in its catalog.

    matplotlib offers no way to add a key to the catalog, so this appends
    an incremental update, as the PDF standard provides for changing a file
    without rewriting it: a new version of the catalog object, a
    cross-reference table holding that one object, and a trailer pointing
    back to the table before it. Readers take the newest version.
    """
    trailer, number, generation, start, end, xref = _pdf_catalog(data)
    catalog = data[start:end]
    if _FINGERPRINT_ENTRY.search(catalog):
        raise ValueError('save: the PDF already carries a fingerprint')
    catalog = (catalog[:-2].rstrip()
               + b' /%s (%s) >>' % (_FINGERPRINT_KEY.encode(), key.encode('ascii')))
    trailer = re.sub(rb'\s*/Prev\s+\d+', b'', trailer)
    trailer = trailer[:-2].rstrip() + b' /Prev %d >>' % xref
    gap = b'' if data.endswith((b'\n', b'\r')) else b'\n'
    offset = len(data) + len(gap)
    obj = b'%d %d obj\n%s\nendobj\n' % (number, generation, catalog)
    # Each entry of the table is 20 bytes: offset, generation, `n`, and a
    # space before the newline that makes up the two-byte line end.
    table = b'xref\n%d 1\n%010d %05d n \n' % (number, offset, generation)
    return (data + gap + obj + table + b'trailer\n' + trailer
            + b'\nstartxref\n%d\n%%%%EOF\n' % (offset + len(obj)))


def _stored_key(pdf):
    """The fingerprint a PDF written by `save` carries in its catalog, or
    None: for a file that is missing, was written another way (an earlier
    figtools kept the key in the document information), or carries the key
    more than once, none of which can be taken as current."""
    try:
        data = pdf.read_bytes()
    except FileNotFoundError:
        return None
    if len(_FINGERPRINT_ENTRY.findall(data)) != 1:
        return None
    try:
        _, _, _, start, end, _ = _pdf_catalog(data)
    except ValueError:
        return None
    found = _FINGERPRINT_ENTRY.search(data, start, end)
    return found[1].decode('ascii') if found else None


def _png_key(key, dpi):
    """The fingerprint of the PNG drawn with its PDF, whose fingerprint is
    `key`, at `dpi` dots per inch."""
    return hashlib.sha256(json.dumps([key, 'png', float(dpi)]).encode()).hexdigest()


_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
_PNG_END = b'\0\0\0\0IEND\xaeB`\x82'   # its last chunk, whole


def _stored_png_key(png):
    """The fingerprint a PNG written by `save` carries in a text chunk under
    the PDF's key, or None for a file that is missing, is no PNG, was cut
    short as it was written, carries none or carries it more than once. The
    text chunks matplotlib writes come before the image data, where the
    reading stops, so they say nothing of whether the image is whole."""
    try:
        data = png.read_bytes()
    except FileNotFoundError:
        return None
    if not (data.startswith(_PNG_SIGNATURE) and data.endswith(_PNG_END)):
        return None
    found, i = [], len(_PNG_SIGNATURE)
    while i + 8 <= len(data):
        size, kind = int.from_bytes(data[i:i + 4], 'big'), data[i + 4:i + 8]
        if kind in (b'IDAT', b'IEND'):
            break
        if kind == b'tEXt':
            keyword, _, text = data[i + 8:i + 8 + size].partition(b'\0')
            if keyword == _FINGERPRINT_KEY.encode():
                found.append(text)
        i += 12 + size   # length, type, data and checksum
    if len(found) != 1 or not re.fullmatch(rb'[0-9a-f]{64}', found[0]):
        return None
    return found[0].decode('ascii')
