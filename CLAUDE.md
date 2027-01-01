# CLAUDE.md

figtools, a public matplotlib library on PyPI that the research projects depend on, each pinning a version in its `uv.lock`. README.md gives the reasons behind each rule, CONTRIBUTING.md the setup, tests and release steps; this file holds the working rules.

- `src/figtools/__init__.py` holds the public names and the modules under it the code; CONTRIBUTING.md says which holds what. The placers stay apart by design, as each solves a different problem, and share what they measure a panel by.
- `save` alone records a figure's values: a figure is tracked because someone chose to save it. Nothing hooks into Quarto, Jupyter or a render, or writes outside the folder `save` is given. The one hook, in matplotlib's `figure.hooks`, notes in memory where a figure is created.
- `src/figtools/guide.md`, printed by `python -m figtools`, is the page sessions in other projects read before writing code with the library. It says what to do and README.md why, one home per rule; a change to a public name, signature, default or rule rewrites both in the same commit.
- A change that alters figures (sizes, palette, placement, defaults, what `collisions` reports) or breaks code gets its `CHANGELOG.md` entry in the same commit, and its reason in the docstring or comment where the value lives.
- The tests let a label move as long as it stays clear, so run `uv run python tests/compare_figures.py HEAD --sheet <folder>` on any change to the library and look at what it lists: a refactoring alters no figure.
- The gallery (`docs/gallery`, `docs/readme_figure.py`) runs in the tests and must stay clean; a change that alters figures regenerates the PNGs by running the scripts, and each is looked at before committing.
- The companion's text is a contract with the programs that read it (`digest.py`'s docstring has the format): a new artist type or helper mark that `describe` learns to read gets a test that checks the values and labels that come back, and `companion` learns to write it.
- Run `uv run pytest` before committing. A release is a pushed tag `vX.Y.Z` after `uv version X.Y.Z` (CONTRIBUTING.md); never tag or publish unasked, since PyPI never takes a version back.
- Label placement is measured: a change to the placement keeps `collisions` honest, and a new label-producing helper takes part in placement or is exempted from the check (as `label_scatter` names are) with the reason stated.
- The style is optional: every helper, `collisions` and `save` work under any matplotlib style, and importing the package changes how no figure looks. Never hard-code a font size, a grey or a default colour in a helper; CONTRIBUTING.md (*Code*) says what each is resolved through.
- Typography under `setup()` is two sizes derived from its `base`, plus the scatter names of `label_points` and `label_scatter` two points below.
- The grey background curve is `refcurve` (the digest calls its series role "guide"), private state on matplotlib objects uses the `_figtools_` prefix, and drawing helpers return a `_Drawn` list, which notebooks display as nothing.
