# Changelog

Each release lists first the changes that alter how a figure is drawn, so that a project can tell whether upgrading will change its figures, and then the steps to upgrade.

## 0.15.1 (unreleased)

The style is optional. The helpers raised without `setup()`; they, `collisions` and `save` now work under whatever matplotlib style is in force, and `setup()` and `style()` are there for figtools' own. Figures drawn with either are the same to the pixel. Two changes may ask something of a project: one of when a companion holds the plotted values, for a project that turns them off and on again, and one of the check, for a figure whose `fig.legend` lies over its data.

### Changes that alter the companions

- A plain `setup()` keeps the digest on or off as it was, where it used to turn it on: after `setup(digest=False)` or `set_digest(False)`, a second `setup()`, as in a notebook cell run again, leaves confidential values out. Nothing changes for a project that never turned the digest off. One that relied on a plain `setup()` to turn it on again writes `ft.setup(digest=True)` there; without it, the companions of the figures drawn after say that the digest is off.
- In a panel without a key or legend entries of its own, an unlabelled series takes the name that a legend of the figure (`fig.legend`) has in its colour, and that name is no longer among the figure's notes. An unlabelled line also takes the name of a legend entry that shares its colour with others and has the line's dashes, marker or width.
- The cells of a `pcolormesh` all of one size are listed like those of an image, a filled polygon that bounds a band (`ax.fill`) is listed as one, and a line drawn in no colour is left out. The words of a legend entry with no sample have no colour.
- Where matplotlib could not draw the sample of a legend entry, and warned of it, each name after it was read with the colour of the entry before, and could go to the wrong unlabelled series. The names are right now.

### Without `setup()`

- The helpers take the size of the tick labels, given as a number or as a word such as `'medium'`. Their greys are set against the panel's background, lighter than it on a dark one, and a dot plot, a binned scatter or the names of `label_scatter` take the first colour of the style's cycle. A dot plot keeps the style's grid to the axis of its values, and adds none where the style has none.
- A reference rule is drawn over the grid line at its value, which would hide it, and the names of `label_lines` and `label_last` stand clear of a frame and its tick marks. An offset given to `label_last` (`dx`, `xytext`) is kept.
- The check reports a label that a line of the panel's frame runs through, whatever wrote it, as `'label/frame'`, and `save` refuses the figure. It leaves out the names of `label_scatter`, which are the marks, and figures of figtools' own style, which has no frame: one with a frame line turned on by hand is saved as before.
- `label_lines`, `label_last`, `dotplot`, `panels` and `save` turn on matplotlib's constrained layout for the figure they are given when no layout was chosen for it. One that was chosen stays: `layout='none'` or `'tight'`, an axes box placed by hand, margins set with `subplots_adjust`.
- The companion has its `created:` line. Importing figtools, rather than `setup()`, now adds the hook that notes where each figure is created, and `plt.rcdefaults()`, `plt.style.use('default')` and the like leave it in place. No figure looks different for it, and an error in the hook stops none: a warning says what could not be noted, and why.
- `set_digest(False)`, new, turns the digest off for confidential data without taking the style, and is as strict as `setup(digest=False)`.
- The ticks at whole numbers and the shapes without an outline remain `setup()`'s alone.

### Figures drawn by other packages

What seaborn, pandas, plotnine and statsmodels draw can be named, checked and saved like any other figure. The README says [what works and what does not](https://github.com/fqueiro/figtools#figures-other-packages-draw). figtools imports none of them.

- `label_lines` and `label_lines_inside` take the names of lines that carry none from the legend, by their colour, dashes and marker, where they raised "no labelled lines" or "series 'North' is empty". Where the legend does not say which line is which, the error lists the lines, and `texts=` names them. `key(ax)` without entries writes the names of the lines, or else those of the legend.
- Margins that `fig.tight_layout()` fitted, as in seaborn's `relplot`, `lmplot`, `catplot` and `pairplot` and several figures of statsmodels, are as wide in inches at each size `save` draws as the figure had them, and wider where a text would run off. They kept their shares of the figure, so labels ran off the narrower sizes and the figure was refused. The figure is given back as it was. Margins set by `subplots_adjust` alone stay as they are, and so do figures under `setup()`.

### Other changes

- `label_points` has `color=None` for its default, which is black as before, or white on a dark panel without `setup()`. `label_last` has `dx=None`, which is 4 points as before, or what it takes to clear a frame without `setup()`.
- The check measures a legend the figure holds (`fig.legend`) against the data and the labels of every panel, as it does a panel's own. One that lies over a line passed, and `save` now refuses the figure: move the legend off the data.
- The check takes a figure with no background colour (`facecolor='none'`) for white paper, so it reports a white dot or bar drawn there without its outline, which passed.
- `plt.rcdefaults()` after `setup(digest=False)` no longer takes away the note, kept for a figure pickled meanwhile, that the digest was off when the figure was created.

## 0.15.0 (2027-01-01)

Two reviews of the package found figures that came out wrong without an error: data cut off, labels printed over legends, steps and a second axis, files showing the labels elsewhere than the check had passed them, a wrong slope, wrong or missing names and values in the companion. They are fixed, and many figures change a little with them. `save` is also the one place a figure's values are now recorded: the Quarto hook, the store of displayed figures, the commands `render-digest` and `fig-check`, and `load` with `save`'s `retouch` are gone. *Migrating*, below, has the steps.

### Changes that alter figures

- The files show the labels and the panels where the check passed them. Labels were placed and the figure laid out again while each file was written, and text measures a little differently in the PDF's renderer and at a PNG's resolution, so a label could move over a line or off the page.
- `label_lines` ends the panel where the data end, not where the last labelled line does: a scatter, a band, a bar or an unlabelled line that runs further is no longer cut off. Panels sharing the x-axis end at the data of the longest. The limits of an equal aspect stay, a point at 0 on a log axis no longer moves the end, and with all data at a single x the limits are left alone.
- The panel also ends past the whole of a marker or a bar at the end of the data, and the name of a line that ends there starts past it, level with the line; over a wide bar, where the name has room beside its line, it stays there. The last marker was cut in half on slides and in figures of several panels, and so was the last bar under a labelled line.
- Names in the margin keep apart by half the height of each two neighbours, where the tallest used to set the distance for all. Beside a name broken onto two or three lines, the one-line names stay on their lines. Two names in one colour, one of them on several lines, stand half a line farther apart, or they would read as one. A lone name stays inside the panel where its line ends close to the top or bottom (reported by ryurikoneko, fixed by MakaBaka67).
- The gap between a line's end and its label holds when the x-range changes after `label_lines`, whose labels are placed anew across the panel as well as up it: their column is set with `x`, not by moving them.
- Labels keep clear of lines as they are drawn. A stepped line is followed step by step, the gap of a missing value is free, and a line cut off by a limit ends at the panel's edge. A line that is switched off counts for nothing, and `label_lines` and `label_lines_inside` do not name it.
- Labels keep clear of dots drawn with `plot`, `errorbar` and `pointrange`, as of a scatter's; of a legend and a boxed note such as 'N = 1,234'; of what a second axis draws in the same place; and of insets. Where no corner leaves a key, or no stretch a rule's name, white to spare between them, it takes the first where it touches nothing. A key and the name of a level rule stand off the edges of shaded periods where they can.
- An axis goes on autoscaling after a helper has made room on it. A rule's or a shaded period's label, or names inside the panel, used to fix the limits, so a taller series drawn next was cut off. As in matplotlib alone, ticks that widen an axis past the data therefore go after everything plotted, shaded periods included.
- The room made at the top for the name of a shaded period or a vertical rule is what the name takes, over bars and markers too, and on a log axis. It could leave the axis many times as tall as the data, or too little room, so that `save` refused the figure. Two names side by side there, as of a reform and the period that starts with it, go one below the other, with the room for both. The second was printed over the first.
- `shade` writes a period's name over the part of the period that shows, and inside the panel. The name of a forecast shaded past the data stood in the margin.
- A name of three words with no room on one line is tried on two lines before three, in `label_lines_inside` and `label_area`. `label_area` puts a name beside a reference rule through the area where it has the room, and `label_lines_inside` reads a place given as a list, `[2004, 'below']`, as it reads the tuple.
- An axis of whole numbers has whole ticks when bars or a histogram are drawn on it too, and not only lines, points and areas: sixteen bars over 2008–2023 read 2010, 2015, 2020 on a slide, not 2007.5, 2010.0, 2012.5. Series set a little to either side of whole numbers, as two sets of estimates are, areas drawn in steps around them (`step='mid'`), `stairs`, violins and box plots keep matplotlib's ticks. Panels sharing an axis take ticks that suit the data of all, and bars of shares beside a line at 1 no longer have 0 and 1 for their only ticks.
- A figure's own title and axis labels (`fig.suptitle`, `fig.supxlabel`, `fig.supylabel`) are set at the base size, as a panel's are. They came out a fifth larger.
- `pointrange` draws a column of dates against a date axis, and category names against theirs. It drew dates as counts of days or nanoseconds. On an axis pandas drew by month or quarter, `pointrange`, `band`, `refcurve` and `label_scatter` put dates at its periods. `refcurve` drew them far outside the panel, and the companion then read the whole axis as days in 1971; the others raised or did the same, depending on the kind of column.
- `pointrange`, `dotplot` and `band` leave out a value that a NumPy mask hides. They drew it.
- Labels in a subfigure are placed at every draw, as in a figure. `dotplot` leaves rows with equal values in the order given. A figure whose axes box is placed by hand (`layout='none'`) keeps it when a script calls matplotlib's own `savefig` before `save`.

### What the check reports

`save` refuses a figure for these where it wrote one before.

- Tick labels, axis labels, titles and figure-level text printed over one another or over a label, as `'text/text'`: the years of an axis at a slide's size, the titles of neighbouring panels, the ticks of an inset or a secondary axis. Two texts are reported when their letters overlap, a minus sign included, or when they stand on one line with less than half a space between them.
- A label on a step of a line, on a dot drawn with `plot`, `errorbar` or `pointrange` (`'label/marker'`), on what a second axis draws in the same place, under an inset, or in the margin under the next panel or a colour bar.
- A name `label_lines` wrote that stands in the column of the numbers of an axis on the right, between two of them too, as `'label/label'`: where the axis is made after the names, or a slide has too little room before it.
- A mark that was asked for an outline and is drawn with none, as `'mark/outline'`. `setup` gives shapes no outline, so hollow dots (`facecolors='none', edgecolors='k'`), white or unfilled bars with an edge colour, `histtype='step'`, `stairs`, `indicate_inset_zoom` and the `->` arrow of an annotation were not drawn at all, and `save` wrote the figure without them. Pass `lw=1`, or `'lw': 1` in `arrowprops`; white marks over a map or a coloured bar, which show without their outline, are reported too, and `edgecolor='none'` says that they need none. No width changes by itself, so no figure is drawn differently.
- The name of a shaded period wholly out of view, as `'label/area'`.
- A fit whose axis was made logarithmic after it was drawn, as `'fit/scale'`.

It no longer refuses one for text matplotlib does not draw, for a secondary axis, or for a label in the gap of a line, beside a step, or over what is switched off or past the panel's edge; for a value written clear above its bar; for a label across recession bars drawn by `fill_between` over the height of the panel, which are spans like those of `axvspan`; or, beside a heatmap, a map or a 3D panel, for a name that runs off the figure only until the layout has settled.

### Errors where a figure was wrong

- `label_lines` raises where its names would stand in the column of the numbers of an axis on the right, as that of `twinx`, of `secondary_yaxis` or of pandas' `secondary_y`, whether the x-limits are free or set by hand; for a labelled `axhline` or `axvline`, which `refline` draws and names; and for a line that ends where the axis has no place, such as at 0 on a log scale. `label_points` names the labels whose point is missing, where matplotlib stopped with an empty error.
- `label_scatter` with `fit` or `note`, and `binscatter`'s fit, raise on an axis that is not linear, where the line drawn was the fit neither in levels nor in logs.
- `dotplot` raises when an earlier call on the same y-axis has its rows in another order: the second call renamed the rows of the first.
- `binscatter` raises when the controls determine x, when x is constant, and on values a NumPy mask hides. `dotplot` and `binscatter` raise on dates, as `pointrange` and `band` do for dates on y.

### Values corrected

- `binscatter` with controls gave a wrong slope and wrong bin means when a control was large in scale or a polynomial, such as a year and its square, from some 30,000 observations. The controls are now centred and scaled before they are partialled out.
- A figure created while the digest is off, by `setup(digest=False)` or inside `with ft.style(digest=False)`, is saved without its values wherever that happens, unless `save` is told `digest=True`. A `style` block that says nothing of the digest leaves it as it was, where it used to turn it on, so that `with ft.style(base=14):` after `setup(digest=False)` had the values written; `with ft.style(digest=True):` turns it on. So is a figure there was before and that is given anything then: a series, data in an inset or on a line already drawn, a title, a name on a tick, also in a notebook, which closes each figure once it has shown it. A figure left alone keeps its values. Saved after the block, such a figure had them all written. The docstring of `setup` names the few cases that go unseen, such as a figure made without pyplot that is pickled in the block and opened after it. If such companions are tracked in git, look at what the earlier versions hold.
- The companion no longer holds the values of points a scatter hides, masked in the data or not drawn for want of a value to be coloured by, whether the variable was given by `c=`, `set_array` or the `array=` of `vlines`, nor of error bars and bars that were hidden or taken off.
- In the companion, a series on an axis with named ticks is written by the names when each of its positions has one, and otherwise by position throughout: a share of 1 was recorded as 100 where it fell on a relabelled tick. A line `x ticks: 0 "North", 1 "Centre"` says which name stands where for grouped bars, for heatmaps and for bars along ticks renamed by hand, as shares on ticks in per cent, whose names were nowhere.
- In the companion, bars, points and intervals that differ in colour within a series are listed with each one's own, in a last column `colour`, or `colour value` for a scatter coloured by a variable. The whole series had the first one's colour, and the name of the key's entry in it.
- In the companion, a rule inside a shaded period keeps its name, which went to the period, and a rule or a span named by `label=` or by a text beside it has that name, unless the text is one of a row, as the sample sizes along an event study or the months over a panel are; a band is named after the line it was drawn around; series sharing a colour that several key entries have are left unnamed rather than all given the last entry's.
- In the companion, dates drawn by pandas' `.plot()` are the periods of its axis, not dates in 1970. Recession shading drawn by the height of the panel is a shaded span and not a band from 0 to 1. Bands drawn along y or in steps have the bounds they show, curves of one collection keep every point, and the reference row of a coefficient plot is no longer back to front. What is no band, line or point (hexagonal bins, arrows, a 3D panel) is listed as not digested.
- `save` failed on a rule or a shaded period named at a date or a category, and on error bars with a missing value. `shade` names a period between two categories, which raised.
- `save` kept a PDF as current when the code of a tick formatter, of a scale's function or of a function called on a change of limits had changed. A figure carrying code of your own is now written every time. A PNG cut short by a crash is written again.

### Other changes

- The error `save` raises for a figure it refuses begins `save: the figure fails the check at the paper size, no file written`, and no longer says that labels overlap, which was not always the reason.
- `save` writes its files only once the figure has passed at every size, so a refusal leaves the earlier files and their companion as they were.
- The companion also holds the insets, the figure's shared axis labels, source notes and legends, the label of a colour bar, the titles of subfigures and the label of a secondary axis. `help('figtools.digest')` describes the whole format.
- `setup` no longer files the values of the figures a notebook displays under `~/.local/share/render-digests`, nor touches how a notebook displays them. A figure's values are kept when it is saved.
- The post-render step `python -m figtools.digest post-render`, which wrote a rendered Quarto document's figures, tables and printed output as text, is gone, and the environment variable `FIGTOOLS_DIGEST_DIR` with it. `python -m figtools.digest` now exits with an error saying that it is not a command.
- `fig-check` is gone, and the extra `figtools[check]` with it. `save` runs the same check at each size it writes, and `collisions(fig)` on any figure. `render-digest` is gone: the companion is a text file, read as it is. `save(..., retouch=True)` and `load`, which pickled a figure and reopened it, are gone.
- `label_points` and `label_scatter` take dates and category names.
- The library is thirteen modules in place of one file. Functions, classes and warnings now come from modules such as `figtools._label_lines`; the public names and their signatures are as they were.
- In `figtools.digest`, `describe(fig)` takes no `cap`, returns every point, and has new keys for the entries above. `markdown`, `csv_rows` and the functions behind the commands are gone; `describe`, `companion`, `read_companion` and `find_companion` stay.
- A cell run in a notebook kernel is placed in the `.py` or `.qmd` of the working directory that holds it, during a Quarto render too, where the document Quarto named used to be the only one searched. A cell that two files of the folder share gets no `source:` line.
- `collisions` and `save` work on a figure that has been closed, on one made without pyplot, and under matplotlib's `pdf`, `svg` and `ps` backends.
- Zeros on a log axis, and many background lines under `label_lines_inside`, no longer make a figure slow to draw and save.
- `python -m figtools readme` works on Python 3.15.

### Migrating from 0.14

1. In a project that renders with Quarto, delete the line `post-render: python -m figtools.digest post-render` from `_quarto.yml`. With it, a render still writes its page and then ends in an error.
2. Save with `save` any figure whose values a program should read.
3. Replace a `fig-check` step by running the code: `save` raises on a figure whose labels collide. For a figure that is not saved, add `assert not ft.collisions(fig)`.
4. Change `figtools[check]` to `figtools` in the project's dependencies.
5. Delete `~/.local/share/render-digests` once nothing reads it.
6. Where `save` now refuses a slide for text over text, show fewer ticks (`ax.set_xticks`), turn or shorten the labels, or write the paper version alone with `targets=('paper',)`: a figure refused at one size is written at none.
7. Where `label_lines` now raises beside a second axis, name the lines with `label_lines_inside` or `key`, hide that axis's numbers with `tick_params(labelright=False)`, or make room for the names before it with `ax.set_xlim(right=...)`. Draw a labelled `axhline` or `axvline` with `refline`.
8. Where `save` now refuses a figure for `'mark/outline'`, give the mark its outline with `lw=1`, or `'lw': 1` in the `arrowprops` of an annotation, or take its edge colour away. Look also for `-|>` arrows without one: only their head is drawn, which the check does not report.
9. Look at the ticks of bar charts and histograms, and set by hand any that should stand between whole numbers.
10. Drop `retouch=True` and `load`: rerun the code that draws the figure. Do the same for any figure or `binscatter` result you pickled yourself: one pickled under an earlier version does not open.
11. Code that gives `ft.PALETTE`, `ft.GREY`, `ft.TARGET_WIDTHS` or `ft.BASE_SIZE` a new value now raises. Change the first three in place, as in `ft.TARGET_WIDTHS['paper'] = 6.2`, or pass `widths=` to `save` and `base=` to `setup`.
12. Companions of the figures under *Values corrected* change once. A program that reads them should allow for the new lines and columns, and code that looks for `'label/line'` in what `collisions` returns should look for `'label/marker'` where a series is markers alone.

## 0.14.0 (2026-12-30)

`label_lines` writes at the lines' starts too, in the left margin, and `label_lines_inside` keeps names from being squeezed between their line and the axis. Code written for 0.13 runs unchanged.

### Changes that alter figures

- Names `label_lines_inside` places may move. A name now prefers a place with room on its far side: at least two thirds as much white to the panel's top or bottom, where the axis and its tick labels run, or to a text or a rule, as between the name and its line. In 0.13 a name could stand pressed against the axis though its line left it room further along. Its distance to its line and the rule on other lines are as they were. Where the y-limits make room for a name, they make as much past it as between it and its line, so such a panel's range is a little wider.
- Figures without `label_lines_inside` are drawn as before. The first run after upgrading writes every PDF once more, as after any upgrade, since the fingerprint `save` compares includes figtools' version.

### Other changes

- `label_lines(ax, texts=values, side='left')` labels the lines at their starts, alone or beside a call for the right-hand side: the same type size, colours, spreading apart, wrapping and leaders, right-aligned in the left margin, with room made for them and the panel beginning at the data. While the y-axis has tick labels or a label in that margin the call raises and says how to hide them; with the axis kept and room made by a left-hand limit set by hand, `collisions` reports a label that still meets the axis.
- `label_lines` may be called once per side of an axes. Without `texts` it raises when the lines are already named, on the other side as well as inside the panel.
- The gallery's figure with the names inside prints the lines' first values as well as their last, in place of a y-axis.

## 0.13.0 (2026-12-30)

`label_lines_inside` names lines in the plot, each name beside its own line and all at the same distance from their lines, for figures whose right margin is wanted for the lines' end values or whose line ends crowd. Code written for 0.12 runs unchanged.

### Changes that alter figures

- None alters a figure drawn with 0.12. The first run after upgrading writes every PDF once more, as after any upgrade, since the fingerprint `save` compares includes figtools' version.

### Other changes

- `label_lines_inside(ax, at=None, texts=None, fontsize=None)` names each line that carries a label inside the panel, horizontally, in the line's colour. The distance between a name and its line is the white between the letters and the line's edge, averaged over the half of the name nearest the line, so that a name over a level line and one beside a sloping line look equally near; it is 0.6 of the text size, or more for the whole panel, up to the text size, where some line has no stretch level enough. No letter comes nearer its line than 0.4 of the text size, so that no corner of a name and no kink in a line seems to touch. A name is accepted only where every other line is at least half as far again as its own, clear of lines, markers, texts, shapes, rules and the edges of shaded spans. The names are placed when the figure is drawn and again at each size `save` writes, give way to every other label, and break into two or three lines where they have no room whole. Where a name has no place elsewhere, the limit above the top line or below the bottom one makes room for it while the y-axis autoscales.
- A name with no acceptable place is drawn where it comes closest and reported: drawing the figure warns, `collisions` lists it under a new kind, `'label/place'`, and `save` refuses the figure.
- `at` places one name by hand and leaves the others automatic: `at={'North': 2004}`, `'above'`, `'below'` or `(2004, 'below')`.
- `label_lines(ax, texts=values)` writes the lines' end values in the margin of a figure whose names are inside; without `texts` it raises there, since each line would be named twice.
- The gallery gains a figure with the names inside and the end values in the margin.

## 0.12.0 (2026-12-16)

`label_area` names a filled area in place: a band, or a region of a map of categories drawn with `contourf`, with the name inside the area or, where the area is too thin, just outside with a leader. The check now sees contour lines, and a figure's fingerprint no longer changes when the figure is pickled again. Code written for 0.11 runs unchanged; a figure whose labels cross a drawn contour line is now refused by `save`.

### Changes that alter figures

- `collisions`, and so `save`, sees contour lines (`contour`), which count as plotted lines: a label across one is reported, and `save` refuses to write the figure. Up to 0.11 the check did not see contour plots at all, so a hand-placed name across a drawn region boundary passed. The placement helpers (`label_lines`, `label_points`, `key`, `label_last`) keep clear of contour lines too. The layers of a filled contour map (`contourf`) stay a field of colour to these labels, as heatmap cells are, so a key, a rule's label or the numbers on contour lines may sit across them; they are shapes only to an area's name.
- The first run after upgrading writes every PDF once more, as after any upgrade, since the fingerprint `save` compares includes figtools' version.

### Other changes

- `label_area(ax, area, text, value=None)` names a filled area inside it: a band from `band` or `fill_between`, or, with `value`, the layer of a filled contour map that holds that value, such as a category's code in a map of occupational choices. The name is placed when the figure is drawn, and again at each size `save` writes, near the middle of the area where it has room, clear of the area's edge, the other labels, the lines, the markers and the edges of other shapes, in the grey `shade` names a range in. A name too wide for its area is broken into two or three lines. One that still fits nowhere inside, as in a thin wedge between two curves, goes outside the area, as near as it has room, with a hairline leader to a point inside. One that fits nowhere at all is left where it comes closest, for `collisions` to report and `save` to refuse: the check does not let an area's name across the edge of its own area, nor across the edges of the other layers of its contour map. A name whose area shows nowhere in the panel is reported under a new kind, `'label/area'`. The placement is worked out in points, so it is the same at any resolution, and while `save` writes a file the names hold where its check placed them, so the PDF and the PNG show the placement that passed. The digest records the area's series under the name, marked "named in place", instead of listing the name as a labelled point. The gallery gains a region map drawn this way.
- A figure's fingerprint no longer moves when the figure is pickled again. matplotlib's callback registries take a new callback id each time they are pickled, so up to 0.11 the fingerprint of the same figure changed with every pickle, and a figure saved twice in one run, or pickled before `save`, was written again although nothing in it had changed.
- The label placement resamples lines and outlines for all segments at once, to the same points as before, which makes placing labels among many-sided shapes, such as contour regions, several times faster.
- The README and `save`'s docstring say that a saved PNG carries one figtools entry, its fingerprint, as a saved PDF does; they said no figure file carried anything figtools wrote.

## 0.11.0 (2026-12-16)

The companion of each saved figure now names the code that created the figure as well as the call that saved it, `save` writes a PNG beside each PDF on request, and the digest reads contour plots. No figure is drawn differently, and code written for 0.10 runs unchanged.

### Changes that alter figures

- None alters how a figure is drawn. The first run after upgrading writes every PDF once more, as after any upgrade, since the fingerprint `save` compares includes figtools' version; it also adds the `created:` line to every companion, so tracked companions show that line as a change.

### Other changes

- The companion `save` writes gains a line `created: <file>:<line>`, after `source:`, giving where the figure was created: the innermost line of your code that was running when pyplot created it (`plt.figure`, `plt.subplots`, `panels`), past figtools, matplotlib and other libraries, written as `source:` is and placed in a notebook's document the same way. Figures drawn in functions of their own and saved in one loop share their `source:` line, the loop's, while each `created:` line names its function, so an editor can open the code that drew a figure. `setup()` notes the place through matplotlib's figure hooks (`rcParams['figure.hooks']`); a figure created before `setup()` or not through pyplot, or whose place is not known for certain, has no such line. As with `source:`, a change in the line number alone leaves the companion as it is, and the place is kept off the figure, so it never enters the fingerprint.
- `save(fig, path, png=150)` also writes a PNG beside each PDF, `path.png` and `path_<target>.png`, at the resolution given in dots per inch, for a page that shows images rather than PDFs, such as a Markdown note. Each PNG is drawn with its PDF, at the same size and after the same check. It carries the PDF's kind of fingerprint, with the resolution, in a text chunk, so a current PNG is left as it is, and one deleted or wanted at another resolution is written again while its PDF is left alone. The companion lists each PNG on a `file:` line ending in its resolution, and `find_companion` and `render-digest figure` lead from a PNG to its companion. A path ending in `.png` is still an error, so that it is not read as the name `fig.png.pdf`.
- The digest reads contour plots. Each layer a filled contour (`contourf`) colours is a `region` series, with the two levels it lies between and the rings of its outline, holes included; each contour line (`contour`) is a `contour` series, with its level and its pieces. A missing value separates one ring or piece from the next. Up to 0.10 the digest listed a contour set as not digested, so the companion of a region map held none of its regions.
- The guide and the README say "axis label" for what they called an axis title, and that a panel title set with `ax.set_title`, naming what tells the panels apart, such as a group or a scenario, is within the style; only a label or title that repeats the caption is not.

## 0.10.0 (2026-11-09)

Versions up to 0.9 wrote each figure's plotted data inside its files: into every PDF `save` wrote, in its document information, which pdfLaTeX and LuaLaTeX copy into any document that includes the figure, so a paper carried the data of every figure in it; and into every PNG a notebook displayed, in a text chunk, so a self-contained HTML page carried the data of every figure on it. This release keeps that data out of every figure file, and so out of every paper and page. `save` writes it instead into a plain-text companion beside the PDFs, with the line of code that called `save`, and a displayed figure's digest goes into a store outside the project. No figure is drawn differently, and code written for 0.9 runs unchanged unless it calls the functions of `figtools.digest` that wrote or read digests inside image files (*Migrating from 0.9* below).

### Changes that alter figures

- The PDFs `save` writes carry no digest. Their one figtools entry is the fingerprint, which moves from the document information to the document catalog, which no LaTeX engine copies into a document. The first run after upgrading writes every PDF once more.
- Figures a notebook kernel displays, as PNG, JPEG, SVG or PDF, are the images matplotlib draws, with nothing added.

### Other changes

- `save(fig, path)` writes `path.digest.txt` beside the PDFs: the figure's name; `source: <file>:<line>`, where `save` was called, the file relative to the companion's folder with forward slashes (absolute where no relative path exists) and, in a notebook kernel such as a Quarto render's, the document holding the calling cell, left out when the caller cannot be placed with certainty; a `file:` line per PDF with its size; and every plotted value, one per line, with no thinning. The text is deterministic, and `save` rewrites the file only when it changes other than in the line number of the call, so companions can be tracked in version control, where a change to a figure shows as a diff, while the PDFs are ignored. It is written on every call, also when the PDFs are current, and not under `fig-check`. With the digest off it holds the source and file lines and says the digest is off.
- A figure a notebook kernel displays has its digest filed in the store, `~/.local/share/render-digests/_figures/<sha256>.json` (or under `FIGTOOLS_DIGEST_DIR`), keyed by the hash of the image's bytes. The post-render hook finds each figure of a rendered page there by the hash of the image the page embeds or links, now for SVG and JPEG figures as well as PNG and PDF.
- A document rendered to PDF has its figures' digests recorded by the kernel in drawing order, since Quarto deletes the figure files after LaTeX has included them; the hook takes the newest render of the document's present source. It no longer reads digests out of the compiled PDF.
- `render-digest figure <file>` prints the companion of a PDF `save` wrote or of one of its variants, or the store's digest of an image a kernel displayed, and says when there is none.
- `render-digest prune [<project folder>]` lists the digests of documents and projects that no longer exist, store entries neither written nor read in 30 days and, given a project folder, companions none of whose PDFs exists, and removes them after asking (`--yes` skips the question).
- `fig-check --figs` writes plain PNGs and files their digests in the store.
- A digest whose recorded project root is a junction to the current project, such as a folder's former name that Dropbox leaves behind when it moves the folder, is recognised as the project's own, and the next render replaces it; before, the render refused it as another project's.

### Migrating from 0.9

- Figures and documents made with 0.9 or earlier still carry their data. Rerunning the code that saves the figures rewrites the PDFs without it; rebuild the papers that include them and render the pages again.
- Track `*.digest.txt` beside the figures and ignore the PDFs, if the repository tracked the PDFs to review figure changes.
- `figtools.digest` no longer has `KEY`, `encode`, `decode`, `png_text`, `from_png`, `pdf_metadata`, `pdf_digests`, `from_pdf` or `from_image`, which wrote and read digests inside image files. Read a saved figure's digest from its companion (`find_companion`, `read_companion`) and a displayed figure's from the store (`recall`).

## 0.9.0 (2026-10-19)

`save` leaves a PDF that is already current as it is, so rerunning a document writes only the figures that changed. Code written for 0.8 runs unchanged; `save` still returns the paths of its PDFs, those it found current among them.

### Changes that alter figures

- The PDFs `save` writes gain one entry in their document information, the fingerprint of what they were drawn from, so the first run after upgrading writes every PDF once more.
- A figure whose files are all current is not redrawn at the end of `save`, so its on-screen rendering can differ from one drawn after writing by antialiasing noise at the edges of lines, sub-pixel and invisible; positions, values and labels are the same.

### Other changes

- `save` leaves a PDF as it is when the figure, the rcParams, the fonts, the versions, the target, its width and the digest choice are those it was written from, which the fingerprint records; rerunning a document then writes only the figures that changed (17 unchanged figures: about 16 s of saving down to under 1 s). A figure that cannot be pickled is written every time, as before.
- The README's passage on coding agents says what looking at a figure costs an agent (time, tokens, missed overlaps, approximate values, verdicts that vary) rather than that an agent cannot look at all.

## 0.8.2 (2026-10-15)

Documentation only: the README says how figtools serves coding agents, and credits where its design came from. Nothing in the package changes.

## 0.8.1 (2026-10-15)

No change alters a figure, and code written for 0.8.0 runs unchanged.

- `key` accepts entries that share a colour, as a key naming line styles has ('WCDE, solid'; 'census rounds, dashed'). 0.8.0 refused them, which broke keys whose words already tell their entries apart. The check meant for the colour cycle's eighth series stays in `label_lines`, where the cycle applies.
- Under `fig-check`, `save` measures the figure at each size and raises as before, but writes nothing, so checking a document leaves its figure files as they were.
- The README opens with what figtools does, the digest among it, and leaves the style choices for last.

## 0.8.0 (2026-10-15)

The first release on PyPI. It fixes the defects a review for public release found and makes the interface consistent, which breaks some code written for 0.7.0; *Migrating from 0.7.0* below lists what to change.

### Changes that alter figures

- `save` writes each PDF at the exact width of its target, 5.9 in for the paper and 4.1 in for slides by default. 0.7.0 cropped each PDF to its drawn content and padded it, so a figure meant to be 5.9 in wide could come out 6.02 in, and two figures built alike came out at different widths. PDFs included in LaTeX at natural size change size on the page.
- The colour cycle runs through all seven colours of `PALETTE`. In 0.7.0 it had four, so a fifth series took the first series' colour.
- `binscatter` keeps observations with the same x in one bin, cutting the bins at quantiles of x as Stata's `xtile` does. Where x has mass points there are fewer bins than `bins`, and where x takes at most `bins` values each value is one bin. 0.7.0 cut equal-count slices, which split tied values across bins and made the bin means depend on the order of the rows.
- `binscatter` draws its fit line from the first bin mean to the last, as Stata's `binscatter` does. In 0.7.0 it ran from the smallest observation to the largest, so with skewed x it ran far past the dots and set the width of the panel.
- `label_lines` labels each line at the end that is rightmost on screen. In 0.7.0 a series stored newest first was labelled at its left end, and the panel was cut off there.
- `label_lines` on a log x-axis: the gap between a line's end and its label, and the pad at the end of the panel, are shares of the panel's width on screen. In 0.7.0 they were in data units, and a label touched its line's end.
- `label_points` moves its labels clear of plotted lines and strokes (dumbbell connectors, dot-plot stems, intervals) as well as of other labels and points.
- The N and R² note of `label_scatter(note=True)` is printed at the running text size, half a point below the base; in 0.7.0 it was one point smaller.
- A colour given as an RGB tuple to `dotplot`, `label_points` or `label_scatter` is one colour for every row. 0.7.0 read the tuple as three colours, one per row: sorting could permute them, so a red plot came out blue, and a plot with another number of rows raised an error.

### Migrating from 0.7.0

- Install from PyPI: `pip install figtools`. A uv project that depends on the git repository replaces the dependency with `uv remove figtools` and then `uv add figtools`.
- `guide` is renamed `refcurve`, so that it no longer shares a name with the usage guide `python -m figtools` prints. A digest's markdown calls its series a reference curve; the JSON keeps the role `guide`.
- `PALETTE` holds the seven colours, and `PALETTE_LONG` is removed: use `PALETTE`.
- Every drawing helper returns what it drew in a list, which a notebook displays as nothing, so a helper call ending a captioned cell no longer splits the figure from its caption:
  - `dotplot` returns the interval or stem collection followed by the markers. It returned the axes in 0.7.0; use the `ax` you passed it.
  - `pointrange` returns a list whose first element is the marker series it returned in 0.7.0, followed by the interval collection.
  - `band` and `refcurve` return their artist in a one-element list.
  - `label_lines`, `label_last`, `refline`, `shade` and `label_scatter` return their labels and artists; in 0.7.0 they returned None.
  - `key`, `label_points` and `save` return the same lists as in 0.7.0, in the list type a notebook does not display.
  - `binscatter` returns a named tuple `(x, y, slope)`, which unpacks as the plain tuple did.
- `save` writes exact widths (see above). Check figures included in a paper or slides at natural size after upgrading.
- `save` writes every target that `widths` names. With `targets` left out it writes paper, slides and then each other target in `widths`, so `save(fig, 'fig', widths={'poster': 9.0})` also writes `fig_poster.pdf`; 0.7.0 wrote the poster only when `targets` named it. With `targets` given, a target that `widths` names and `targets` leaves out raises `ValueError` before anything is written; 0.7.0 ignored its width.
- PyYAML is no longer installed with figtools. `fig-check` needs the `check` extra: `pip install "figtools[check]"`.
- `fig-check` exits 2 when a document raises an error or the check cannot start, and 1 only when a document has overlaps. It checks every document even after one fails, and names crashed documents apart from those with overlaps. In 0.7.0 a crash exited 1, like an overlap; a script that tests for exit code 1 should test for any non-zero code.
- `label_lines` raises when two series it would name cannot be told apart by colour, line style and marker, as happens to the eighth series of an unstyled plot. Give such lines their own colours, dashes or markers. `key` raises when two entries share a colour.
- `label_lines` raises when called a second time on the same axes. Call it once, after plotting every series.
- `binscatter` keeps ties together (see above), and raises when `bins` is not a whole number.
- Arguments are checked. An unknown `key(loc=...)`, `refline(axis=...)` or `grid_axis` axis, a `dotplot` with fewer or more labels than values, and a `save` path ending in the extension of any format other than PDF that matplotlib saves to (`.png`, `.svg`, `.pgf` and the rest) each raise `ValueError`. 0.7.0 read some of these loosely: `key(loc='top left')` went to the lower left, and `save(fig, 'fig.png')` wrote `fig.png.pdf`.
- `save(..., retouch=True)` pickles `fig.v2` as `fig.v2.pkl`; 0.7.0 wrote `fig.pkl`. `load` reopens only a pickle that the same figtools version wrote and refuses any other, those of 0.7.0 included, since the private state a pickle holds changes between versions: rerun the code that drew the figure and save it again with `retouch=True`.
- `collisions` reports a label printed over a `label_scatter` name, which 0.7.0 ignored, so a figure that passed may now fail `save` or `fig-check`.
- The Quarto post-render hook reads `QUARTO_PROJECT_DIR`, `QUARTO_PROJECT_OUTPUT_DIR` and `QUARTO_PROJECT_OUTPUT_FILES` from its environment and fails without them. A script that runs `render-digest post-render` outside Quarto has to set them.
- In a digest, an unlabelled series is named only by a `key` entry, a line of a key packed from offset boxes, or a legend entry in its colour. In 0.7.0 any coloured note in axes coordinates named it, so a black panel letter could name a black series.

### New

- `setup(digest=False)` turns the digest off for every figure, and `save(..., digest=False)` for one figure's files. The digest stays on by default. A `digest` other than True or False (or None for `save`) raises `TypeError`.
- `style()`, a context manager that applies the style inside a `with` block and undoes it on leaving: the rcParams, the linear scale and the notebook's figure formatters.
- `__version__`.
- `label_lines` works on an inverted x-axis; 0.7.0 raised an error.
- `fig-check` accepts a document's file name as well as its stem, which tells apart two documents that share a stem.
- `figtools.digest`: `uninstall()` and `installed()`; `cache_root()` and the environment variable `FIGTOOLS_DIGEST_DIR`, which moves the digest cache; `source_for(output, output_dir, project)` and `SOURCES`.
- The Quarto post-render hook reads each figure linked beside the page, in the `<document>_files` folder Quarto writes by default, as well as those embedded in it, so a document no longer needs `embed-resources: true` for its digest.
- The hook skips a page made from plain Markdown (`.md`, `.markdown`, `.Rmd`), which runs no figtools code, and a PDF that no single document made, such as a book's, and prints a line saying why.
- A gallery of nine figures in `docs/gallery`, each with the script that draws it; the tests run every script.
- Python 3.14 is supported. The tests run on Linux, Windows and macOS, and each week against the newest release of every dependency.

### Fixed

- The Quarto post-render hook works in projects with an output folder (websites, books, `output-dir`): it finds each output's source through the paths Quarto passes. In 0.7.0 it failed the render.
- `setup()` in terminal IPython leaves the backend alone; it arms the digest only in a notebook kernel. In 0.7.0 it switched the backend to inline, and `plt.show()` opened no window.
- Two projects with the same folder name no longer overwrite each other's digests. The manifest records the project's path; while the other project's folder still holds its `_quarto.yml`, the hook refuses to overwrite its digest and `render-digest check` returns 2 for it. The digest of a project that has moved or been deleted is stale, and the next render replaces it.
- `render-digest where`, `check` and `extract` exit 2 with a one-line message for a document in no Quarto project. In 0.7.0 they printed a traceback and exited 1, which a script gating on `check` read as a changed source.
- `fig-check` reads the front matter of a percent-format `.py` held in a raw string, a markdown cell that opens with `r"""`. 0.7.0 missed that front matter and the figure size it set.
- `refline(..., color=...)`, `shade(..., color=...)`, `refcurve(..., zorder=...)` and `label_last(..., va=...)` override the defaults, and `label_last(..., xytext=..., textcoords=...)` replaces its offset. In 0.7.0 a keyword that matched a default raised `TypeError`.
- Importing `figtools.check` leaves matplotlib's backend alone; in 0.7.0 the import switched it to Agg.

## Earlier versions

Versions up to 0.7.0 were installed from the git repository and have no changelog; their changes are in the [git history](https://github.com/fqueiro/figtools/commits/v0.7.0).
