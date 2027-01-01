"""Print the usage guide, or the README: `python -m figtools [readme]`.

The guide is the page to read before writing code with figtools; the README,
carried in the installed package's metadata, gives the reasons behind it.
Both come from the installed version, so they match the code a project runs.
"""

import sys
from importlib.metadata import metadata
from importlib.resources import files


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        text = files('figtools').joinpath('guide.md').read_text(encoding='utf-8')
    elif args == ['readme']:
        # Not the payload, where it also stands until Python 3.15 leaves it empty.
        text = metadata('figtools').get('Description')
        if not text:
            sys.exit('figtools: this install carries no README; upgrade it with '
                     '`uv lock --upgrade-package figtools`')
    else:
        sys.exit('usage: python -m figtools [readme]')
    # Bytes, so a Windows console or pipe in a legacy code page cannot choke.
    sys.stdout.buffer.write(text.encode('utf-8'))
    sys.stdout.flush()


if __name__ == '__main__':
    main()
