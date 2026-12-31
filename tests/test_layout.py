"""Which module may import which: what measures a panel and what draws it
again know nothing of the helpers built on them."""

import ast
from pathlib import Path

import figtools

PACKAGE = Path(figtools.__file__).parent


def _imports(module):
    """The package's own modules that one of them imports, at its top or
    inside a function."""
    tree = ast.parse((PACKAGE / f'{module}.py').read_text(encoding='utf-8'))
    found = set()
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else []
        if isinstance(node, ast.ImportFrom):
            whole = 'figtools' * bool(node.level) + '.' * bool(node.level and node.module) + (node.module or '')
            names = [f'{whole}.{name}' for name in names]
        found |= {name.split('.')[1] for name in names if name.startswith('figtools.')}
    return found


def test_the_modules_stand_on_one_another_in_one_direction():
    modules = {p.stem for p in PACKAGE.glob('*.py')} - {'__init__', '__main__'}
    uses = {m: _imports(m) & modules for m in modules}
    assert uses['_measure'] == uses['_engine'] == set()
    placed = set()
    while placed != modules:
        ready = {m for m in modules - placed if uses[m] <= placed}
        assert ready, f'a circle of imports among {sorted(modules - placed)}'
        placed |= ready


def test_no_name_is_defined_in_two_modules():
    """A name that says what a function does says it once: with two, a reader
    who searches for it, or an import, may get the other."""
    defined = {}
    for path in PACKAGE.glob('*.py'):
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined.setdefault(node.name, []).append(path.stem)
    assert {n: m for n, m in defined.items() if len(m) > 1} == {}
