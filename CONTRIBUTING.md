# Contributing to figtools

Bug reports and pull requests are welcome at https://github.com/fqueiro/figtools. A bug report helps most with a short script that draws the figure, and the output of `python -c "import figtools, matplotlib; print(figtools.__version__, matplotlib.__version__)"`.

## Setting up

The project uses [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/fqueiro/figtools
cd figtools
uv sync
```

`uv sync` installs figtools in editable mode with the development tools: pytest, IPython and the inline backend for the tests that run the library as a notebook does, Polars and pandas for the tests that pass their columns, and seaborn, plotnine and statsmodels for the tests of the figures they draw. figtools itself imports none of these.

## Tests

```sh
uv run pytest
```

Every change in behaviour comes with a test. A bad argument raises `ValueError`, or `TypeError` when it has the wrong type, with a message that names the function and says what to pass instead.

CI runs the suite three ways: with the lock file on Python 3.14 on Linux, Windows and macOS; on Python 3.11 with the oldest version of every dependency that `pyproject.toml` allows (`uv run --resolution lowest-direct --python 3.11 pytest`), so the lower bounds stay true; and on Python 3.14 with the newest release of every dependency, ignoring the lock (`uv run --upgrade --python 3.14 pytest`), so a matplotlib release that breaks the library shows up before a project's lock reaches it. The suite runs on every push and pull request, and every Monday, so a dependency released since the last push is tested without one. Run the second and third checks in a separate copy of the repository: they replace the project's environment and rewrite `uv.lock`.

## Code

- `src/figtools/__init__.py` holds the public names alone. Under it, each module says in its first lines what it holds:
  - `_style.py`: the package's own style (the palette, the type sizes, the ticks, `setup` and `style`), what a helper takes from any other (`_text_size`, `_grey`, `_series_color`), the choice of the digest, and the hook that notes each figure's creation.
  - `_measure.py`: what a drawn panel holds. Its `_Panel` reads the lines, strokes, shapes, markers, boxed texts and insets a label keeps clear of, those of its axes and of any laid over them, once for all the placers and the check. A new kind of thing to keep clear of is read there, and has no effect until each placer and the check ask for it. `_engine.py`: the placing of labels again at every draw, the axis limits it may move, and the layout that makes room for them (`_make_room`). Neither imports another module of the package.
  - `_names.py`: the names of lines that carry none, read from a legend by their look, for the label helpers, `key` and the digest.
  - `_label_lines.py`, `_label_inside.py`, `_label_points.py` (`key` and `label_last` too), `_label_area.py`, `_rules.py` (`refline`, `shade`, `refcurve`): a way of placing labels each. They do not call one another: each solves a different problem, and one solver for all would move labels in figures already published.
  - `_plots.py`: the kinds of plot. `_check.py`: `collisions`.
  - `_save.py`: `save`, on `_fingerprint.py` (whether a file is current), `_margins.py` (the margins `tight_layout()` fitted, at each size) and `_origin.py` (where in the code a figure was made).
  - `digest.py`: the digest, and the companion `save` writes it to.
- Imports go one way, which `tests/test_layout.py` checks. `_style._digest_on` and `_engine._reached` change while the package runs, so read them through their modules: a name imported from either keeps the value it had.
- Strings in single quotes. Comments give the reason for the code. Docstrings describe what the code does now, with no history.
- Label placement is measured. A change to the placement must keep `collisions` honest, and a new helper that draws text either takes part in the placement or is exempted from the check with its reason stated.
- A helper works under any matplotlib style, and takes from the one in force what it would otherwise fix: sizes through `_text_size()`, greys through `_grey()`, a series' colour through `_series_color()`, and room in the margins through `_make_room()`. Under the package's own style (`_styled()`) each gives what `setup` set, whatever the background, so its figures stay as they are. `tests/test_any_style.py` draws a figure with each helper under five styles; a new helper gets one there.
- A drawing helper returns what it drew in a `_Drawn` list, which a notebook displays as nothing.

## The gallery

`docs/gallery` holds one script per kind of figure, each with the PNG the README shows, and `docs/readme_figure.py` draws the README's first figure. Each script raises if `collisions` finds anything. `tests/test_gallery.py` runs every script, each from a copy in a temporary folder so the tracked images stay as they are, and checks that every script has its image and every image its script.

The gallery must stay clean, and its images what the scripts draw: a test compares them, under the matplotlib version that drew the images. After a change that alters how figures are drawn, regenerate the images by running the scripts (`uv run python docs/gallery/<name>.py`), look at each one, and commit them with the change.

## Which figures a change alters

The tests say what must hold of a figure, that its labels are clear and in order, and a label can move while all of it still holds. So before committing a change to the library, compare figures drawn before and after:

```sh
uv run python tests/compare_figures.py HEAD --sheet changed
```

draws some 200 figures with the last commit and with the working copy, lists those that differ and in what, and writes each of them, before beside after, to the folder `changed`. A refactoring alters none; a fix alters the figures it is about, which the changelog then describes. `--script` compares the figures a script of yours saves.

## The digest

The companion `save` writes beside each figure is read by programs, its digest by scripts and its `source:` line by editors, so its format is a contract, described in the docstring of `src/figtools/digest.py`. A new kind of artist or helper mark that `describe` learns to read gets a test that draws it and checks the values and labels that come back, and `companion` learns to write it. The companion's text must stay deterministic: two runs of the same code give the same bytes.

## The changelog

Projects pin a version and upgrade when they choose, and the changelog is how they decide. Every change that alters a figure (its size, colours, label placement, a default, or what `collisions` reports) gets an entry in `CHANGELOG.md` under *Changes that alter figures*, and every change that breaks existing code gets a step under *Migrating*. Add the entries under the next version in the same pull request as the change.

## Releasing

1. Set the version: `uv version X.Y.Z`. It updates `pyproject.toml` and `uv.lock`, which records the project's version; CI runs with `--locked` and fails if the two disagree.
2. Give the changelog entry its version and date, as the heading `## X.Y.Z (YYYY-MM-DD)`. The entry becomes the notes of the GitHub release, and the `publish` workflow stops before uploading anything when the version has no such heading.
3. Commit, push, and wait for the tests on `main` to pass. Publishing runs the tests with the lock file on Linux only, not on the other platforms or with the oldest and newest dependencies.
4. Before the first release only: on the [Publishing page](https://pypi.org/manage/account/publishing/) of the pypi.org account, add a pending publisher for the project `figtools` with owner `fqueiro`, repository `figtools`, workflow `publish.yml` and environment `pypi`; renaming any of them later breaks the upload. Optionally, create the environment `pypi` under the repository's Settings, Environments on GitHub and give it a required reviewer, so that each upload waits for approval; the workflow otherwise creates the environment on its first run, with no reviewer.
5. Tag the commit and push the tag:

   ```sh
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

The `publish` workflow (`.github/workflows/publish.yml`) does the rest. It checks that the tag names the version in `pyproject.toml`, runs the tests with the lock file on Python 3.14, builds the sdist and the wheel, and uploads them to PyPI by trusted publishing, so no token is stored anywhere. Last, it creates the GitHub release, whose notes are the version's changelog entry (`.github/release_notes.py`); if that job fails, rerun it alone from the run's page on GitHub. PyPI never accepts the same version twice, so a release with a mistake is fixed by a new version.
