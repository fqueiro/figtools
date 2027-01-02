# figtools

Tools for matplotlib figures. Saves each with a text file of the line of code that drew it and the values it plots, to trace a figure to its code and track changes in git. Automatically places labels beside their lines instead of in a legend. Includes extra plot types and an optional style, both following best practices in data visualization.

- **A link from each figure to its code.** Beside each figure, `save` writes a plain-text companion that gives the file and line of the code that created the figure and of the call that saved it. Whoever opens the figure's folder months later knows where to go to change it.
- **Figures you can diff.** The companion also holds the values the figure plots, point by point. In version control, a change to a figure shows as a diff of its numbers, and a run that changes nothing leaves no trace. A co-author, a script or a language model reads from it the exact value behind any point. Those values include a scatter's raw observations; for confidential data, see [below](https://github.com/fqueiro/figtools#confidential-data).
- **Labels that find their place.** Each series is named at the end of its line or inside the plot, in its own colour, instead of in a legend. Where each name fits is worked out from the figure as drawn, clear of the other names and of the data, and again at every size it is saved at; points and areas are labelled the same way. `save` refuses a figure in which text overlaps or is cut off, the tick labels and what was placed by hand included, and `collisions(fig)` says what is wrong with it.
- **Extra plot types and an optional style.** They follow what books on data visualization advise: dots rather than bars to compare values, estimates shown with their uncertainty, names rather than a legend, and text that is readable at the size it is printed. The plot types are in [the gallery](https://github.com/fqueiro/figtools#gallery). They and all the rest work under [whatever style is in force](https://github.com/fqueiro/figtools#using-another-style). `setup` applies the package's own to every figure of a document, inspired by Kieran Healy's *Data Visualization* (hat tip to Paul Goldsmith-Pinkham for [the introduction](https://paulgp.substack.com/p/from-an-empty-folder-to-a-figure)). In either, `save` writes each figure at the exact width of a paper's text column and of a slide, so its type lands on the page at the point size chosen.

These make figtools suited to coding agents. An agent can look at a rendered figure, but each look is costly, approximate and not always the same; the check gives it an exact pass or fail to work towards, and the companion the exact values a figure shows and the code to change ([more below](https://github.com/fqueiro/figtools#working-with-coding-agents)).

![Two panels drawn with figtools: four employment series labelled at their line ends, and a coefficient dot plot with confidence intervals and a named zero rule](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/readme_figure.png)

*Synthetic data, drawn by [docs/readme_figure.py](https://github.com/fqueiro/figtools/blob/main/docs/readme_figure.py).*

## Install

```sh
pip install figtools
```

or, in a [uv](https://docs.astral.sh/uv/) project, `uv add figtools`. figtools needs Python 3.11 or later, matplotlib and NumPy, and works in scripts and in notebooks.

Pin the version in each project that uses figtools. The library decides sizes, colours and label placement, so a new release can change how a figure is drawn, and a pinned project changes its figures only when it upgrades. A uv project pins the version in `uv.lock`; with pip, pin it with `==` in the requirements file. The [changelog](https://github.com/fqueiro/figtools/blob/main/CHANGELOG.md) marks each change that alters figures.

## Quick start

```python
import matplotlib.pyplot as plt
import numpy as np

import figtools as ft

ft.setup()                                  # figtools' style, or leave it out for yours

rng = np.random.default_rng(0)
years = np.arange(2000, 2025)
fig, ax = plt.subplots()
for region, growth in [('North', 1.5), ('Centre', 0.7), ('South', -0.4)]:
    y = 100 + growth * (years - 2000) + rng.normal(0, 1, len(years))
    ax.plot(years, y, label=region)
    ft.band(ax, years, y - 3, y + 3)        # in the colour of the line just drawn
ft.refline(ax, 100, '2000 level')           # a grey rule, named on the line
ax.set_ylabel('Employment (2000 = 100)')
ft.label_lines(ax)                          # each line named at its end
ft.save(fig, 'employment')                  # the PDFs, and their data and code beside them
```

`save` writes `employment.pdf`, 5.9 inches wide for a paper, and `employment_slides.pdf`, 4.1 inches wide for a slide. It checks the figure at each size first, and where a label overlaps something at any of them it raises an error and writes no file. In a notebook the figure also appears below the cell.

Beside the PDFs it writes `employment.digest.txt`, which any editor reads. With the code above in `employment.py`, it holds (`...` for what is left out here):

```text
figure: employment
source: employment.py:18
created: employment.py:10
file: employment.pdf, 5.9 x 4.425 in
file: employment_slides.pdf, 4.1 x 3.075 in
digest: every plotted value, one per line, to six significant digits; tab-separated columns

panel 1
x: (number)
y: Employment (2000 = 100) (number)

series 1: North (line, #0077bb)
x	y
2000	100.126
2001	101.368
...

series 4: band: North (band, #0077bb)
x	lo	hi
2000	97.1257	103.126
...

reference line: y = 100 "2000 level"
```

The figure was created on line 10 of `employment.py` and saved on line 18, and in 2001 employment in the North stood at 101.368.

`python -m figtools` prints a short usage guide, and `help(ft.label_lines)` gives the full reference of any function.

## Gallery

Each figure is drawn from synthetic data by the script linked under it. The scripts run with the tests, which fail if any label collides.

| | |
|:-:|:-:|
| ![Three wage series with confidence bands, labelled at their ends, and a rule named 2005 level](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/time_series.png)<br>Time series with bands and a named reference rule ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/time_series.py)) | ![Three employment series with the years 2008 to 2013 shaded and named recession](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/shaded_period.png)<br>A period shaded and named in place ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/shaded_period.py)) |
| ![Event-study estimates with intervals, a zero rule and a vertical rule named tax cut](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/event_study.png)<br>Event study with a zero rule and the treatment date ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/event_study.py)) | ![Ranked coefficients for eight industries with intervals and a vertical rule named no premium](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/coefficient_plot.png)<br>Coefficient plot, ranked ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/coefficient_plot.py)) |
| ![Raw and adjusted pay gaps by industry, a filled and a hollow dot joined by a line in each row](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/dumbbell.png)<br>Dumbbell: two measurements per row, told apart by fill ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/dumbbell.py)) | ![Bin means of log wages against firm size, with a fitted line](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/binned_scatter.png)<br>Binned scatter net of a control, with the fitted slope ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/binned_scatter.py)) |
| ![Sixteen industry names placed at their values, with a fitted line and a note giving N and R squared](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/labelled_scatter.png)<br>Scatter in which each name is the mark ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/labelled_scatter.py)) | ![A scatter of regions with six of them named, one name joined to its point by a leader](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/named_points.png)<br>A few points named, each label clear of every point ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/named_points.py)) |
| ![Four panels of unemployment by age group, the three groups named once by coloured words in the first panel](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/small_multiples.png)<br>Small multiples with the series named once ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/small_multiples.py)) | ![Occupational choice by wealth and ability: wage work, credit-constrained entrepreneurs and entrepreneurs at full scale, each region named inside it](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/region_map.png)<br>A region map, each region named inside it ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/region_map.py)) |
| ![Output per person in three regions relative to the national average, each region named beside its line in the plot and its first and last values printed in the margins](https://raw.githubusercontent.com/fqueiro/figtools/main/docs/gallery/names_inside.png)<br>Lines named in the plot, their first and last values in the margins ([script](https://github.com/fqueiro/figtools/blob/main/docs/gallery/names_inside.py)) | |

## Figures that lead back to their data and code

Months after a figure is drawn, the questions are which script made it and what the number behind a point is. A figure file answers neither. `save` keeps both answers beside it, in one plain-text companion that is read without figtools, such as the one in the [quick start](https://github.com/fqueiro/figtools#quick-start).

The `created:` line gives the file and line of the code that created the figure (`plt.subplots`, `panels`), and the `source:` line those of the call to `save`. Each file is named relative to the companion's folder, so with the figures in a folder of their own the line reads `created: ../../code/employment.py:12`, and an editor can follow it from the companion to the code. Both are kept because figures drawn in functions of their own are often saved in one loop: every `source:` line then names the loop, and each `created:` line the function that drew its figure. Below the `file:` lines comes the figure's [digest](https://github.com/fqueiro/figtools#the-digest): each panel's axes, each series with the values it plots, one row per line, and the panel's reference lines, shaded periods, named points and notes. What the figure shows and the companion does not hold is named in a line `not digested:`.

It is the companion that leads back, so keep it with the figure. A PDF sent by email or included in a paper is traced by its name: the companion of `employment.pdf` and of `employment_slides.pdf` is `employment.digest.txt`, in the folder `save` wrote them to. A companion covers the files of the last call under its path, so a slide version drawn apart from the paper's, with a larger base, takes a path of its own: `save(fig, 'employment_talk', targets=('slides',))`.

In version control, track the companions and ignore the PDFs. A change to a figure then shows as a diff of the values it plots, which can be reviewed line by line, while the binary PDFs stay out of the history. The text is deterministic: it holds no time, values keep six significant digits, and every list keeps the figure's own order, so rerunning unchanged code gives the same bytes. `save` rewrites the companion only when its text changes other than in the line numbers of the call and of the creation. Code moved within its file would otherwise change the companion of every figure saved below the move, though no figure looks different; each recorded line is therefore where the code was when the figure last changed, and an editor following it should look near it. `save` writes the companion on every call that succeeds, also when it finds the PDFs current, so a deleted or stale companion comes back.

The caller is the first stack frame outside figtools. An editor that runs a script cell by cell sends each cell to a notebook kernel, which compiles it under the name of a temporary file and counts its lines from the cell's top. `save` therefore looks among the `.py` and `.qmd` files of the working directory for the one whose lines hold the cell's lines as one block, and adds the line within the cell to where the block starts. A wrong record is worse than none: a cell found in no file or in two places, or code run from a string, gets no `source:` line. A relative path holds when the project moves or syncs to another machine with its figures and code together; where none exists, as across two drives, the path is absolute.

The creation is noted when pyplot creates the figure, through matplotlib's figure hooks, to which importing figtools adds its own. No figure looks different for it, and a figure never given to `save` leaves no trace of it. Should the note fail, the figure is drawn all the same and a warning says why. The place is the innermost line of your code then running, past figtools, matplotlib and every other installed library, so a figure that `panels` or pandas' `plot` creates is placed at your call to it. In a cell it is placed as the call to `save` is, and kept beside the figure rather than on it, so the figure's fingerprint does not move with the line. A figure created before figtools was imported or other than through pyplot, or one whose place is not known for certain, gets no `created:` line.

No document that includes a figure carries its companion, or anything figtools recorded of its data. A saved file's one figtools entry is the fingerprint `save` compares to leave a current file alone ([below](https://github.com/fqueiro/figtools#figures-at-the-size-of-their-destination)), a hash of what drew it. In a PDF it sits in the document catalog: pdfLaTeX and LuaLaTeX copy an included PDF's document information into the paper, but no LaTeX engine copies its catalog. In a PNG it sits in a text chunk, which a page embedding the PNG carries along.

## The digest

A figure is a picture of data that a program reads back only with effort. figtools reads each figure into a *digest*: for each panel, its title, the axis labels, scales and kinds; each series with its label, colour and values (lines, markers, bars, scatters, bands, intervals, error bars, and contours level by level: the outline of each region a filled contour colours, and each contour line); the reference rules and shaded periods with their names; named points; and notes. An inset is a panel of its own, and the figure's shared axis labels, sources and legend stand before the panels. Where a series stands beside the named ticks of its axis, as grouped bars do, a line says which name stands at which position. A series takes its name from its label, from the name `label_area` wrote inside it ("named in place"), or from the entry of a key or a legend drawn as it is ("named by the key"). `save` writes the digest into the figure's companion, and `describe(fig)` in `figtools.digest` returns that of a live figure. A figure that is only displayed leaves no record.

Where the bars, points or intervals of one series differ in colour, the series ends in a column with each one's, and a scatter coloured by a variable in a column with that variable. The digest gives a large image grid by its shape and range only, and leaves out a marker size that varies point by point, arrows, tables, hexagonal bins and the values of a 3D panel. It says so where any of these happens.

### Confidential data

The companion holds every plotted point, raw observations of a scatter included, so anyone who has it can read them back, and a repository that tracks it publishes them. A binned or aggregated figure holds only the aggregates it plots. The digest is on by default. Turn it off for every figure with `ft.setup(digest=False)`, or with `ft.set_digest(False)` if you use another style; for those of a block with `with ft.style(digest=False):`; or for one with `ft.save(fig, path, digest=False)`. The companion then keeps its source, creation and file lines and a line saying the digest is off. A figure drawn while it is off, or drawn on then, is saved without its values wherever that happens, also after the block, or once the digest is on again, and from an earlier cell of a notebook, unless `save` is told `digest=True`. The choice holds until another is made: a plain `setup()`, as in a cell run again, keeps it, and `ft.setup(digest=True)` or `ft.set_digest(True)` turns the digest on.

That keeps the values out of the companion, and not out of the figure. A PDF draws each point at its exact position, as any vector file does, and a short program reads the observations of a scatter back from it, whoever drew it. For observations that must not be published, plot means of bins (`binscatter`), pass `rasterized=True` to the scatter, or publish the PNG alone.

## Direct labels

A legend makes the reader hold a colour in memory and move back and forth between the key and the data; a name at the end of each line does not. `label_lines` puts the names in the margin beyond the panel, moves them clear of one another and of the lines, and draws a hairline leader back to a line once its label has moved far enough that the pairing stops being obvious. Matplotlib's constrained layout, which `setup` turns on for every figure and `label_lines` [for its own](https://github.com/fqueiro/figtools#using-another-style) under another style, measures the margin the labels need and shrinks the axes to fit, so the panel ends where the data end, those of an unlabelled series included, past the whole of a marker there, and the grid stops with it. A `tight_layout()` call on such a figure warns and switches the layout engine off. A label wider than a fifth of the figure is broken at spaces into two or three balanced lines, decided again at each output size; a label broken by hand, with a newline, or one holding a formula (a `$`) is kept as written.

`label_lines(ax, texts=first, side='left')` does the same at the lines' starts, in the left margin: values spread apart, right-aligned against the lines, with leaders and room made for them. A call per side keeps every argument meaning one thing. Values at both ends say more than a y-axis does, and take its place: while the axis has tick labels or a label of its own in that margin the call raises, and says how to hide them, since the two would overprint. So does a call for the right-hand ends where the names would stand among the numbers of a second axis (`twinx`), since a name between two numbers reads as one of them: hide the numbers, or name the lines with `label_lines_inside` or `key`.

The margin is sometimes wanted for something else, such as the lines' end values, and `label_lines_inside` then names the lines in the plot, each name beside its own line. Placing such names by hand gives uneven results: at one offset, a name over a level line sits close along its whole width, while one beside a steep line touches at a corner and leaves the rest far away, so the first looks much nearer. The function therefore measures the distance as the eye seems to, as the white between the letters and the line, averaged over the half of the name nearest the line, and gives every name in the panel the same one, 0.6 of the text size. An average can hide a corner of the name, or a kink in the line, that all but touches, so no letter comes nearer its line than 0.4 of the text size either. A name goes where its line lets it come that near, which favours level stretches; where some line has none, the other names stand back to match, up to the text size. A name is accepted only where every other line is at least half as far again as its own, so never at a crossing, and where it clears the texts, rules, shaded spans and shapes already there. Among such places it prefers one with room on its far side too, two thirds of the white between it and its line or more: pressed between its line and the axis, a name reads as part of the axis. One that has no acceptable place is drawn where it comes closest, with a warning, and `collisions` reports it. `at` gives one name its place by hand, `at={'North': 2004}` or `{'North': (2004, 'below')}`, and leaves the distance and the other names automatic. Densities that overlap want it, each name over its own peak: `at={'Treated': (-0.8, 'above'), 'Control': (0.8, 'above')}`, since a name left to itself goes to its curve's level tail, often under the other curve. `label_lines(ax, texts=values)` writes the end values beside names placed this way.

Where line ends crowd, as in small multiples, `key` stacks the names in a free corner, each word in its series' colour. `label_points` names some points of a scatter, each name moved clear of the others, of the points and of the lines; `label_scatter` prints names as the marks themselves. Reference rules and shaded periods are named in place too: an unlabelled rule at 0 or 1 leaves the reader to work out what it marks, so `refline` and `shade` write the name on the rule or the band, where the data leave room, or in room made at the top of the panel, two names side by side going one below the other; a band that runs past the panel is named over the part that shows. A rule is not a series: `label_lines` raises for an `axhline` that carries a label. A filled area is named inside it: `label_area` writes a name in a band, or in a layer of a filled contour map such as a map of occupational choices, near the middle of the area where the name has room, clear of the lines and the other labels, beside a reference rule rather than across it where there is room, and on two or three lines where the area is narrow. An area too thin for its name, such as a wedge between two curves, gets it just outside, with a hairline leader into the area.

## Checking figures

Direct labelling fails silently: a label on a line or on another label still renders and raises nothing. `collisions(fig)` draws the figure and measures it. It returns one `(panel, kind, description)` tuple per problem, and an empty list when the figure is clean. The kinds are `'label/label'`, `'label/line'`, `'label/marker'`, `'label/shape'`, `'label/frame'` (a label the panel's frame is drawn through, under a style that draws one), `'label/outside'` (a rule's label, or a name from `label_lines_inside`, outside its panel), `'label/area'` (the name of an area or of a shaded period that shows nowhere in the panel), `'label/place'` (a line's name that `label_lines_inside` found no acceptable place for, even if it touches nothing), `'text/text'` (tick labels, axis labels or titles printed over one another or over a label, as when the years of an axis run together at a slide's size), `'text/edge'` (text that runs off the figure), `'fit/scale'` (a fitted line whose axis was then made logarithmic) and `'mark/outline'` (a hollow or white mark drawn without the outline it was asked for, so that on the bare panel nothing of it shows). It measures every piece of text, a legend or a key built from offset boxes counting as one label, against other text, plotted lines as they are drawn, with their steps and their gaps, contour lines, markers at their drawn size, whether `scatter` or `plot` drew them, and the outlines of filled shapes such as bars, arrows and bands. Axes laid over each other for a second scale are read as one panel, and a label hidden under an inset is reported. Reference rules, shaded periods and strokes drawn from edge to edge of the panel are furniture that any label may cross, and the layers of a filled contour map are a field of colour, as heatmap cells are: on a continuous surface their edges run everywhere. A label may sit inside a shape or clear of it, but not across its edge unless it is pinned in the shape, as a value written at the end of its bar is. Where a label comes close to an edge its letters decide, so a value written just above its bar passes. An area's name from `label_area` belongs inside its area, so it is let across neither that area's edge nor, in a contour map, the edge of another layer. The names `label_scatter` prints may overlap one another, since they are the observations, but any other label over one of them is reported. The placement helpers steer clear of everything the check measures; the check catches what they could not resolve and what was drawn by hand.

figtools' own style draws shapes without an outline, so under `setup` a mark that is an outline and nothing else needs its width given: `lw=1` for hollow dots and bars and for `histtype='step'`, and `arrowprops={'arrowstyle': '->', 'lw': 1}` for the arrow of an annotation. Matplotlib's default gives outlines a width, and there only a mark drawn with `lw=0` is reported.

In a script, `assert not ft.collisions(fig)` stops on a bad figure. `save` runs the check at each size it writes. Where labels collide, text is cut off at the edge or a hollow mark has lost its outline at any of them, it raises and writes no file; the files show the labels where the check passed them.

## Working with coding agents

A coding agent can look at a rendered figure, but each look costs time and tokens, can miss a small overlap, reads values only approximately, and may not give the same verdict twice. figtools gives it exact, repeatable answers instead, and leaves looking for what no check measures, such as whether a figure reads well:

- `python -m figtools` prints a short usage guide matching the installed version, written to be read before writing figure code. One line in a project's `AGENTS.md` or `CLAUDE.md` points an agent at it:

  ```md
  Before writing figure code, read the output of `uv run python -m figtools`.
  ```

- `collisions` and `save` turn "is this figure readable?" into a check that passes or fails, so an agent fixes overlaps until it passes, without looking at the figure after every change.
- The digest lets an agent read the numbers a figure shows from its companion, so the prose it writes about a figure rests on the figure's values rather than on values read off its pixels, and the companion's `created:` and `source:` lines take it to the code that drew the figure and the call that saved it.
- Errors name the function and the fix, which an agent can act on directly.

## Figures at the size of their destination

`save` renders each file at the physical width of where it goes, 5.9 inches for a paper's text column and 4.1 inches for a slide by default, re-solving the label placement at each size. The files of a size show the labels where the check at that size passed them. Include the PDFs in LaTeX at their natural size, with no `width=` option: the type then lands on the page at the point size the style chose. Scaling a figure when it is included is what changes the size of its type. Each file is written whole, uncropped, so figures built alike come out the same size and subfigures stacked in a paper line up; the usage guide gives the recipe for figures read at one scale. Other destinations are a width away: `save(fig, path, widths={'poster': 9.0})` also writes `path_poster.pdf`.

A page that shows images rather than PDFs, such as a Markdown note, a web page or a slide program, takes a PNG: `save(fig, path, png=150)` also writes `path.png` and `path_slides.png` at 150 dots per inch, each drawn with its PDF, at the same size and after the same check, so the two show the same figure. The companion lists the PNGs, and leads back from them as from the PDFs.

Rerunning a document rewrites only the figures that changed. Drawing, checking and writing each PDF is most of what `save` costs, about 16 of the 17 seconds a 17-figure document spends in it, and a rewritten file also looks new to LaTeX, to version control and to a file sync. So each PDF carries a fingerprint, in its document catalog, of what it was drawn and written from: the figure itself, read from its pickle, with every artist, value, colour, font setting and size in it; the rcParams; the fonts matplotlib can find; the matplotlib and figtools versions; the target, its width and the digest choice; and the file that called `save`, but not the line, so code moved within its file leaves the PDF as it is. A PDF whose fingerprint matches is current and is left as it is, without the check, which it passed when it was written. A change to any of those writes the file again. A figure that carries code of your own, as one with a tick formatter you wrote does, has no fingerprint and is written every time, since nothing in the figure says whether that code has changed; matplotlib's formatters leave it one. A font file replaced on disk under the same name is the one change to how a figure is drawn that the fingerprint does not see. The fingerprint depends on the fonts of the machine that drew the figure, which is why it stays in the PDF, which version control ignores, and out of the companion. A PNG carries the same fingerprint, with its resolution, in a text chunk, and is likewise left as it is when current, so a PNG deleted or wanted at another resolution is written again while its PDF is left alone.

## Using another style

Leave `setup()` out, and the helpers, `collisions` and `save` work under the style in force: matplotlib's default, a `plt.style.use(...)`, a matplotlibrc of your own.

```python
import matplotlib.pyplot as plt
import figtools as ft

plt.style.use('ggplot')                     # or nothing, for matplotlib's default

fig, ax = plt.subplots()
ax.plot([2000, 2010, 2020], [1, 3, 2], label='North')
ft.refline(ax, 2, 'target')
ft.label_lines(ax)
ft.save(fig, 'north')
```

What the helpers write is as large as the tick labels, and a dot plot or a binned scatter with no colour given takes the first of the style's. Their greys are set against the panel's background, darker than it or, on a dark one, lighter. A reference rule is drawn over the grid line at its value, and the names `label_lines` and `label_last` write in the margin stand clear of a frame and its tick marks. The check reports any other label the frame runs through: the value above the tallest bar, for one, which `ax.margins(y=0.1)` gives room. Whole-number ticks and shapes without an outline belong to figtools' own style, and nothing here brings them along.

Names in the margin need room there, which matplotlib's default layout does not make. So `label_lines`, `label_last`, `dotplot`, `panels` and `save` turn on constrained layout for the figure they are given, and for no other, when no layout was chosen for it. A layout you chose stays: `layout='none'` or `'tight'`, an axes box placed by hand, margins set with `subplots_adjust`. The names then have the margin there is, and the check reports one that runs off the figure. Set margins before the helpers: once the layout is on, matplotlib's `subplots_adjust` warns and does nothing.

For confidential data, `ft.set_digest(False)` turns the digest off without taking the style ([above](https://github.com/fqueiro/figtools#confidential-data)).

## Figures other packages draw

Seaborn, pandas, plotnine and statsmodels draw with matplotlib, so what they draw can be named, checked and saved like any other figure. `save` takes the figure itself: `ax.figure`, `g.figure` of a seaborn grid, `plot.draw()` of plotnine.

```python
g = sns.relplot(df, x='year', y='pay', hue='region', kind='line')
g.set(xticks=[2000, 2010, 2020])
ft.label_lines(g.ax)
g.legend.remove()
ft.save(g.figure, 'pay')
```

**Names.** Seaborn and plotnine leave their lines without names and write them in the legend alone. `label_lines` and `label_lines_inside` take them from there, by the colour, the dashes and the marker of each line, and so does the digest. `ft.key(ax)` with no entries writes those of the legend, which suits points and bars. Where the legend does not say which line is which, or there is none, the error lists the lines in the order they were drawn, and `texts=` names them in that order. Take the legend off after the call: `ax.get_legend().remove()`, `g.legend.remove()` for a seaborn grid, `fig.legends.clear()` for seaborn.objects. Plotnine lays out its figure itself and leaves no margin for the names, so turn its legend off and ask for the room as you draw, `theme(legend_position='none', plot_margin_right=0.12)`, and give the names in `texts=`.

**Margins.** Seaborn's grids and several figures of statsmodels fit their margins once, with `tight_layout()`. `save` keeps those margins as wide in inches at each size it writes, and gives the figure back as it was.

**What the check finds most often**, and what to write:

- Years that run together, in a narrow panel or where two panels meet. Matplotlib labels twenty years 2002.5, 2005.0, 2007.5. Ask for fewer ticks: `g.set(xticks=[2000, 2010, 2020])`, or with plotnine `scale_x_continuous(breaks=[2005, 2015])`.
- The legend of seaborn.objects, which stands outside the figure and shows only where a notebook widens it. Name the lines instead, or bring it in with `legend.set_loc('outside right center')` and `legend.set_bbox_to_anchor(None)`, where `legend` is `fig.legends[0]`.
- A legend that covers the data at the slide's width, where it takes a larger share of the figure. Name the series instead, or save with `targets=('paper',)`.

**What does not work.**

- Under `setup()`, `tight_layout()` switches off the layout that makes room, so the grids of seaborn and the figures of statsmodels that call it are often refused. Replace the legend by names, then call `g.figure.set_layout_engine('constrained')`. Seaborn's `clustermap` raises under `setup()`: draw it without.
- The digest holds the lines, bars, bands and points these packages draw, and seaborn's heat maps. Points coloured by group are one series with a colour for each, and the legend says whose it is. The whiskers and medians of a box plot are lines without names, a violin is a band without one, each bar of plotnine is a band, and its axis titles are notes. The boxes of seaborn's and plotnine's box plots, the slices of a pie and the cells of `hexbin` are only remarked on.

## figtools' own style

`setup()` applies the choices below to every figure. They are made for figures on white.

**One palette in a fixed order.** Paul Tol's vibrant scheme, which readers with colour-blindness can tell apart, with black in place of its grey: seven colours, which series receive in the same order in every figure. Up to four series, the colour alone identifies each; past four, the labels carry the identification. Grey is kept for everything that is not data: rules, the grid, shaded periods, notes.

**No frame, and a grid on the measured axis only.** There are no spines and no tick marks: the grid and the tick labels give the reader every reference needed, and a frame is ink that carries no data. The grid is light, sits behind the data, runs along the axis that carries the measurement only (horizontal lines for a time series, vertical ones for a dot plot), and stops where the data stop.

**Ticks at values the data can take.** Where everything plotted against an axis is a whole number, in every panel that shares it, so are its ticks: lines, points and bars alike, bars grouped side by side counting as the number they are grouped at and a histogram's bins by their edges. Matplotlib's default steps include 2.5, which labels a sixteen-year axis 2007.5, 2010.0, 2012.5, and whether a panel lands on that step depends on how much margin its labels take, so one longer series name can flip it. An axis of fractional data keeps its fractional ticks, as do bars that stand between whole numbers; a reference rule at 2020.5 is furniture and does not count as data.

**Type from one base size.** `setup(base=11)` puts titles and axis labels, the figure's own included, at the base size, and the ticks and everything the helpers write (line labels, key entries, notes) half a point below it. Text written with matplotlib's own `ax.text` or `ax.annotate` comes out at the base. The one exception is the names that `label_points` and `label_scatter` print at scatter points, two points smaller again so that many of them fit in the panel. Every helper reads its sizes from the base, so sizes cannot drift apart element by element, and a slide deck is `setup(base=13)` rather than a retouching session. The default of 11 points is ggplot's base size.

**`setup` changes the whole process.** It sets matplotlib's rcParams globally, and replaces the linear scale with one that applies the whole-number tick rule to every axes created afterwards by any library. Code that shares a process with other plotting can use `with ft.style():` instead, which applies the same inside the block and undoes it on leaving.

## What the helpers assume

The choices below hold under any style. A figure that departs from one still draws, but its labels and its check may not behave as described.

**A colour for each series.** A label names its series by colour, so `label_lines` and `label_lines_inside` raise an error when two lines they would name cannot be told apart by colour, line style and marker, as happens once the colour cycle comes round, at the eighth series of figtools' palette. A `key`'s colours are chosen by hand, and its entries may share a colour when their words tell them apart.

**Dots instead of bars.** Where a figure compares magnitudes across categories, `dotplot` draws a Cleveland dot plot. A bar spends ink on the length from zero, which misleads when zero is not a meaningful origin; a dot marks the value alone.

**The caption carries the quantity.** The helpers assume that the caption names the quantity, its unit and its sign convention, and that each reference rule is named on its line, so no axis label or panel title repeats them. An axis label is kept where the ticks alone would mislead, as on a scatter whose two axes are different variables. A panel title, set with `ax.set_title`, names what tells the panels of a figure apart, such as a group or a scenario, which the caption names only once.

**Limits left to autoscale.** A helper moves an axis limit only while that limit autoscales: `label_lines` ends the panel at the data and the markers there; the label of a rule at the top of the data, or the name of a vertical rule or a shaded period that the data leave no room for, raises the top to fit; and `label_lines_inside` makes room above the top line or below the bottom one when a name has no place elsewhere. A limit set by hand, such as a scale shared across figures, is never moved. A rule's label that then does not fit on its usual side goes to the other side of the rule, or stays outside the panel for the check to report.

**In a notebook, a figure cell shows the figure and nothing else.** A notebook displays the value of a cell's last statement, so a cell ending on a bare matplotlib call such as `ax.set_xlabel(...)` prints the object it returns under the figure. The drawing helpers and `save` return values that a notebook displays as nothing, so a cell may end on one of them; `panels` and `collisions` return values a notebook shows. End any other figure cell with `plt.show()`.

**Data in any array form.** Lists, NumPy arrays, pandas Series and Polars columns all go in as they are. What is measured is read as numbers, a missing value or one a NumPy mask hides as NaN. Where a mark stands may also be a date or a category's name, as the x of an event study drawn with `pointrange`. `dotplot` and `binscatter` raise on dates, which read as numbers would be nanoseconds since 1970.

## Public names

| Name | What it is |
|---|---|
| `setup(base=11, digest=None)` | Applies figtools' own style to the whole process. Call it once, before any figure; the rest works without it. `digest=False` keeps the plotted values out of the companions, `digest=True` puts them back, and without it the digest stays on or off as it was. |
| `style(base=11, digest=None)` | The same as `setup` inside a `with` block, undone on leaving. Without `digest=` the digest stays on or off as it was. |
| `set_digest(on)` | `set_digest(False)` keeps the plotted values out of the companions, under any style, as `setup(digest=False)` does with figtools' own; `set_digest(True)` puts them back. |
| `label_lines(ax, texts=None, side='right')` | Names each line at its end, in its colour, in the margin, or writes `texts` there, such as the last values; `side='left'` does so at the lines' starts. Call it once per side, after every series. |
| `label_lines_inside(ax, at=None)` | Names each line in the plot, beside the line, every name at the same distance; `at={'North': 2004}` places one by hand. For figures whose margin holds the lines' end values, or whose line ends crowd. |
| `label_points(ax, x, y, labels)` | Names some points of a scatter, each label moved clear of the others, of the points and of the lines. |
| `label_last(ax, x, y, text, color)` | One direct label, for a series drawn without a line. |
| `key(ax, entries=None)` | Coloured names stacked in a free corner, for small multiples or crowded line ends: the entries given, or the names of the lines or the legend. |
| `refline(ax, value, label=None, axis='y')` | A grey reference rule, horizontal or (with `axis='x'`) vertical, named on the line. |
| `shade(ax, x0, x1, label=None)` | A shaded range of x, named at its top. |
| `label_area(ax, area, text, value=None)` | Names a filled area inside it, or just outside with a leader when it is too thin: a band from `band` or `fill_between`, or with `value` the layer of a filled contour map (`contourf`) that holds it. The digest records the area under the name. |
| `refcurve(ax, x, y)` | A grey background curve (a fit, a 45-degree line, a bound) that labels may cross. |
| `band(ax, x, lo, hi)` | A confidence band in the colour of the line drawn just before. |
| `pointrange(ax, x, y, lo, hi)` | Estimates with vertical intervals, for event studies and coefficient profiles. |
| `dotplot(ax, labels, values, ci=None)` | A Cleveland dot plot ranked by value; with `ci`, a horizontal coefficient plot. Several calls on one y-axis take their rows in one order, with `sort=False`. |
| `binscatter(ax, x, y, controls=None, bins=20)` | Means of y within quantile bins of x, with an OLS fit on every observation. Returns the bin means and the slope. |
| `label_scatter(ax, x, y, labels)` | A scatter whose marks are the names, with an optional fit line and a note giving N and R². The fits of both are for linear axes: pass logs to fit in logs. |
| `panels(n=2)` | A row of `n` panels sized as one figure. Returns `(fig, axes)`. |
| `grid_axis(ax, axis)` | Draws the grid on `'x'`, `'y'` or `'both'` only. |
| `collisions(fig)` | Lists each label that overlaps something or that the panel's frame runs through, any other text printed over text, each text that runs off the figure, and each hollow mark drawn without its outline. Empty when the figure is clean. |
| `save(fig, path, png=None)` | Writes `path.pdf` and `path_slides.pdf` at their exact widths, with `png=150` a PNG beside each, and beside them `path.digest.txt` with every plotted value and the files and lines that created the figure and called `save`; writes no file when the check fails at any size; leaves a file already drawn from the same figure as it is. Returns the files' paths. |
| `PALETTE` | The seven colours of figtools' own style, in the order series receive them. |
| `GREY` | The greys for rules, the grid, notes and shaded periods on white, from which those for another background are derived. |
| `TARGET_WIDTHS` | The widths `save` writes, in inches: `{'paper': 5.9, 'slides': 4.1}`. `save(..., widths={'poster': 9.0})` also writes `path_poster.pdf`, and `widths={'paper': 6.2}` overrides a default. `targets=` chooses the files, and must name every target `widths` gives. |
| `BASE_SIZE` | The default base type size, 11 points. |
| `__version__` | The installed version. |
| `figtools.digest` | Reads and writes the digest; `describe(fig)` returns a live figure's digest, `find_companion(pdf)` the companion of a saved figure. |
| `python -m figtools` | Prints the usage guide; `python -m figtools readme` prints this README. |

The drawing helpers return what they drew (lines, labels, bands, markers) in a list, so that it can be restyled; `rule, label = ft.refline(ax, 0, 'zero')` is a typical use. A notebook displays the list as nothing.

## Versions and changes

Until version 1.0, a minor release (0.8 to 0.9) may change the interface and how figures are drawn. The [changelog](https://github.com/fqueiro/figtools/blob/main/CHANGELOG.md) lists each release's changes, marks those that alter figures, and gives the steps to upgrade. Read it before upgrading a pinned project, and compare the figures after. [CONTRIBUTING.md](https://github.com/fqueiro/figtools/blob/main/CONTRIBUTING.md) covers the tests and the release steps.

## License

MIT; see [LICENSE](https://github.com/fqueiro/figtools/blob/main/LICENSE).
