"""Write a version's CHANGELOG.md entry as the notes of its GitHub release.

Usage: python .github/release_notes.py VERSION OUTPUT

The entry is the text under the heading `## VERSION (YYYY-MM-DD)`, up to
the next `## ` heading. GitHub shows each line break in release notes as a
break on the page, so the lines CHANGELOG.md wraps by hand are joined back
into their paragraphs and list items; code blocks are copied as they are.
The script stops with an error when the entry is missing, undated or
empty, so the publish workflow, which runs it before uploading to PyPI,
fails before anything is published.
"""

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / 'CHANGELOG.md'

# A line that starts a block of its own rather than continuing the line
# above it: a heading, a list item (bulleted or numbered, at any depth), a
# table row or a quote.
BLOCK_START = re.compile(r'\s*(#|[-*] |\d+\. |\||>)')


def entry(text, version):
    lines = text.splitlines()
    heading = re.compile(rf'## {re.escape(version)} \(\d{{4}}-\d{{2}}-\d{{2}}\)')
    starts = [i for i, line in enumerate(lines) if heading.fullmatch(line)]
    if len(starts) != 1:
        sys.exit(f'release_notes: CHANGELOG.md needs one heading '
                 f'"## {version} (YYYY-MM-DD)", and has {len(starts)}.')
    body = []
    for line in lines[starts[0] + 1:]:
        if line.startswith('## '):
            break
        body.append(line)
    return body


def unwrap(lines):
    out = []
    joinable = False  # whether the next plain line continues the last one
    fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('```'):
            fence = not fence
            out.append(line)
            joinable = False
        elif fence:
            out.append(line)
        elif not stripped:
            out.append('')
            joinable = False
        elif joinable and not BLOCK_START.match(line):
            out[-1] += ' ' + stripped
        else:
            out.append(line.rstrip())
            # Headings, table rows and quotes are one line each; a list
            # item or a paragraph continues on the lines that follow.
            joinable = not re.match(r'\s*(#|\||>)', line)
    return '\n'.join(out).strip() + '\n'


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    version, output = sys.argv[1], Path(sys.argv[2])
    notes = unwrap(entry(CHANGELOG.read_text(encoding='utf-8'), version))
    if not notes.strip():
        sys.exit(f'release_notes: the CHANGELOG.md entry for {version} is empty.')
    output.write_text(notes, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
