# figtools: how to use it

figtools is a matplotlib style with helpers for research figures: direct
labels in place of legends, a check that no label collides with anything,
export at the physical size of a paper and of a slide, and a plain-text
digest of each figure's data, with the lines of code that created and
saved it, kept beside the figure. This guide says what to do.
`python -m figtools readme` prints the README, which gives the reasons, and
`help(ft.<function>)` gives each function's full reference.

## A figure

```python
import matplotlib.pyplot as plt
import figtools as ft

ft.setup()                                    # once per document, before any figure

fig, ax = plt.subplots()
for (region,), d in df.sort('year').group_by('region', maintain_order=True):
    ax.plot(d['year'], d['share'], label=region)
    ft.band(ax, d['year'], d['lo'], d['hi'])  # interval of the line just drawn
ft.refline(ax, 0, 'no change')                # a reference rule, named in place
ft.label_lines(ax)                            # direct labels; never ax.legend()
ft.save(fig, 'share')                         # share.pdf and share_slides.pdf
plt.show()                                    # the cell's last statement
```

`df` is a Polars frame here. With pandas, loop over
`df.sort_values('year').groupby('region', sort=False)` and unpack
`region, d`.

Regression coefficients:

- An event study or a profile: `ft.pointrange(ax, x, est, lo, hi)`, with
  `ft.refline(ax, 0)` for the zero rule and
  `ft.refline(ax, date, 'reform', axis='x')` at the treatment date.
- A ranked list: `ft.dotplot(ax, names, est, ci=(lo, hi))`, with
  `ft.refline(ax, 0, axis='x')`. A dot plot's values lie along x, so its
  zero rule is vertical.

## Inputs

- Every helper converts its data with `np.asarray(..., float)`, so NumPy
  arrays, lists, pandas Series and Polars columns go in as they are.
- Aggregate large data before plotting. A scatter of a million points is
  slow to draw and makes a heavy PDF, and the digest keeps at most 5,000
  points per series. `ft.binscatter(ax, x, y)` bins the microdata itself
  and fits the slope on every observation.
- `binscatter` cuts bins at quantiles of x and keeps tied values in one
  bin, so `bins` is a maximum and a discrete x gets one bin per value.
  `controls=` partials the controls out of x and y by dense least squares,
  which suits a few continuous controls; absorb high-dimensional fixed
  effects first and pass the residuals. Its docstring says when the
  residualised bin means misstate the shape of E[y | x, w].
- A missing value (NaN, a pandas NA, a Polars null) is NaN to the helpers:
  `binscatter` raises on any, and a line breaks at one. Drop or fill
  missing values first.

## Rules the helpers assume

- `setup()` turns on constrained layout, which makes room for the labels
  hanging in the margin; never call `tight_layout()`. In code that shares
  a process with other plotting, use `with ft.style():` instead, which
  undoes the style on leaving. Calling `set_matplotlib_formats` after
  `setup()` drops the digest; call `setup()` again after it.
- No legends, and no axis label or panel title that repeats the caption;
  an axis label stays where the ticks alone would mislead, as on a
  scatter of two variables. A panel title (`ax.set_title`) names what
  tells the panels apart, such as a group or a scenario. `label_lines`
  names each line at its end; call it once per axes, after plotting every
  series, since a second call for the same side raises. `label_last` names a series drawn
  without a line, and `key` stacks coloured names in a corner where line
  ends crowd, as in small multiples (name the series once, in the first
  panel).
- For the lines' first values in the left margin, add
  `ft.label_lines(ax, texts=first, side='left')`, `first` in the order
  plotted, with or without a call for the right. Hide the y-axis's tick
  labels before it, `ax.set_yticks([])`, or `ax.tick_params(labelleft=False)`
  to keep the grid, and set no y label: the call raises while the axis writes
  in that margin. To keep the axis, make room between it and the lines with
  `ax.set_xlim`. Never space such values by hand.
- `label_lines_inside(ax)` names each line in the plot instead, beside the
  line. Use it where the right margin is wanted for the lines' end values,
  `ft.label_lines(ax, texts=['12%', '−3%'])` in the order plotted, or where
  the line ends crowd. It finds each name a place clear of everything drawn
  and nearest its own line, all at one distance from their lines (0.6 of the
  text size on average, no letter nearer than 0.4), at each size `save`
  writes. A name between two lines needs them about 23 points apart at the
  default text size, so in short panels, as in small multiples, use `key` or
  a taller figure. Never place a line's name by hand with `ax.text` or
  `ax.annotate`. To move one name, give its place and leave the rest
  automatic: `at={'North': 2004}` (the x to centre it on), `'below'`,
  `'above'` or `(2004, 'below')`, under the line's label. When a name has no
  acceptable place, drawing the figure warns, the check reports
  `'label/place'` and `save` refuses the figure: go back to `label_lines`
  or `key`, make the figure larger, or place that name with `at`.
- Name a filled area inside it with `label_area`: a band,
  `ft.label_area(ax, shade, 'gap')` with `(shade,) = ft.band(...)` or the
  result of `fill_between`, or a layer of a filled contour map,
  `ft.label_area(ax, cs, 'program', value=2)` with
  `cs = ax.contourf(...)` and `value` inside the layer, as a category's
  code. It finds the room, wraps a name too wide for its area, and puts
  the name of an area too thin for it just outside, with a leader in.
  Never place an area's name by hand with `ax.text`, and never name it
  with a key entry in a colour of its own: the digest would give the name
  to whichever series is drawn in that colour.
- Series take the seven colours of `ft.PALETTE` in order. `label_lines` and
  `label_lines_inside` raise when two lines they name cannot be told apart,
  so past seven series give each line its own colour, dash pattern or
  marker. `key` entries may share a colour when their words tell them apart
  ('WCDE, solid'; 'census rounds, dashed').
- Text sizes come from `setup(base=...)` alone; pass no font size by hand.
  For slides, raise the base.
- Axis limits are left to autoscale; a limit set by hand states its reason
  in a comment. Helpers move a limit only while it autoscales (ending the
  panel at the data for direct labels, raising the top to fit a rule's
  label, making room above or below for a line's name inside); a limit set by hand, such as a scale shared across figures, is
  never moved. A rule's label that then does not fit on its usual side goes
  to the other side of the rule, or is left outside the panel for the check
  to report.
- Figures read at one scale, such as subfigures the paper stacks, share one
  size, one axes box and one span of data. Make each with
  `fig = plt.figure(figsize=(w, h), layout='none')` and
  `ax = fig.add_axes([l / w, b / h, 1 - (l + r) / w, 1 - (b + t) / h])`,
  margins in inches wide enough for the tick and direct labels, since the
  layout engine sizes each axes to its own labels. Set every figure's limits
  by hand to windows of the same span, with room inside the axes for rule
  labels near the top. figtools keeps the limits and the box, `save` writes
  each figure at the same size, and the check refuses a label that does not
  fit.
- In a Quarto or Jupyter document, a captioned figure cell produces the
  figure and nothing else: end it with `plt.show()`, a drawing helper or
  `save`, and give tables cells of their own. A cell ending on a bare
  matplotlib call such as `ax.set_xlabel(...)`, or on `panels` or
  `collisions`, displays its return value as a second output, and Quarto
  splits the figure into subfigures with the caption on the wrong one.
- `save(fig, path)` writes `path.pdf` 5.9 in wide and `path_slides.pdf`
  4.1 in wide, uncropped, so figures built alike come out the same size,
  and refuses any size at which labels collide or text runs off the
  figure. Give `path` without an extension. `widths={'poster': 9.0}` also
  writes `path_poster.pdf`, and `widths={'paper': 6.2}` changes a default
  width; `targets=('poster',)` writes only the targets named, and must
  name every target `widths` gives. Include the PDFs in LaTeX with no
  `width=`: they already have their final size.
- A page that shows images rather than PDFs (a Markdown note, a web page)
  takes the PNG `save(fig, path, png=150)` writes beside each PDF
  (`path.png`, `path_slides.png`, at 150 dpi), drawn with it at the same
  size. Never convert the PDF or call `savefig` for one.
- Beside the PDFs, `save(fig, path)` writes `path.digest.txt`, a plain-text
  companion: the line `source: <file>:<line>` where `save` was called, the
  line `created: <file>:<line>` where the figure was created (each file
  relative to the companion's folder), a `file:` line per PDF and PNG, and
  every value the figure plots, one per line. Track the companions in git
  and ignore the PDFs and PNGs (`*.pdf` and `*.png` in the figures folder's
  `.gitignore`), so a change to a figure shows as a diff of its values.
  Read a figure's data from its companion (`render-digest figure
  <file>.pdf` prints it for a PDF, a PNG or a variant such as
  `path_slides.pdf`), never from the image, which holds none.
- The source line names the first caller of `save` outside figtools, so a
  wrapper of your own records its own line. The creation line names the
  innermost line of your code that was running when pyplot created the
  figure (`plt.subplots`, `panels`), past figtools, matplotlib and other
  libraries, so figures drawn in functions of their own and saved in one
  loop each name their function; a helper of your own that creates every
  figure names itself. `setup()` arms the creation record: a figure created
  before it, or not through pyplot, has no creation line. In a notebook
  kernel, as in a Quarto render, both lines name the document holding the
  cell: the one Quarto names, else a `.py` or `.qmd` in the working
  directory. A cell found in no document, or in two places (two identical
  cells; outside Quarto, a copy of the document in the same folder), gets
  no line.
- The companion is rewritten only when its text changes other than in the
  line numbers of the call and of the creation, so after code moves within
  its file a recorded line is a hint: look near it. Rerunning unchanged
  code leaves the companion as it is.
- Each PDF carries a fingerprint of what drew it (the figure, the
  rcParams, the fonts, the matplotlib and figtools versions, the target,
  its width, the digest choice and the calling file), and `save` leaves a
  PDF whose fingerprint matches as it is, so rerunning a document writes
  only the figures that changed. A figure that cannot be pickled, as one
  with a lambda tick formatter, is written every time: pass a named
  function.
- The drawing helpers return what they drew in a list, for restyling:
  `rule, label = ft.refline(ax, 0, 'zero')`,
  `stems, dots = ft.dotplot(ax, names, est)`,
  `xm, ym, slope = ft.binscatter(ax, x, y)`. A notebook displays the list
  as nothing.
- The digest holds every plotted point, a scatter's observations
  included, and a tracked companion publishes them with the repository.
  For confidential data use `ft.setup(digest=False)`, or
  `ft.save(fig, path, digest=False)` for one figure; the companion then
  keeps only its source and file lines.

## Checking and reading figures

- `assert not ft.collisions(fig)` checks a figure in a script; `save` runs
  the same check at each size it writes.
- `fig-check <folder>` runs every document in the folder (percent-format
  `.py`, `.qmd`, `.ipynb`) and checks each figure; `fig-check <folder>
  <document>` runs one, named by its stem or its file name. It exits 0 when
  every figure is clean, 1 on overlaps, 2 when a document raised an error.
  It needs `pip install "figtools[check]"`, and runs each document in the
  folder Quarto would, so it can be called from anywhere. `save` measures
  but writes nothing under it, so a check leaves figure files as they were.
- The check measures every text the figure draws, including a key packed
  from offset boxes or a legend, each counted as one label. It tests text
  against other text, the figure's edge, lines (`plot`, `hlines`,
  `vlines`, `contour`), scatter markers at their drawn size, and the drawn
  outlines of filled shapes: bars, arrows, rectangles, polygons and bands.
- A label may sit wholly inside a shape or clear of it, never across its
  edge, unless it is pinned in that shape: an annotation anchored, or a
  text positioned, in data coordinates inside the shape or on its edge. So
  a value at its bar's end (`ax.bar_label`) or inside its bar passes, and a
  label straddling two bars does not. Shaded spans (`shade`, `axvspan`) and
  reference rules are furniture any label may cross; heatmap cells, images
  and the layers of filled contours (`contourf`) are a field of colour, not
  measured. An area's name from `label_area` is the exception: it is let
  across neither its own area's edge nor another layer's. The names `label_scatter` prints may overlap one
  another, but any other label over one is reported. The placement helpers
  steer clear of what the check measures.
- With `post-render: python -m figtools.digest post-render` in the
  project's `_quarto.yml`, `render-digest where <document>` names the folder
  holding the rendered document's figures as text (`outputs.md`, a CSV per
  figure), under `~/.local/share/render-digests` or `FIGTOOLS_DIGEST_DIR`.
  The hook reads figures linked beside the page as well as embedded ones,
  so `embed-resources` is not needed, and skips pages made from plain
  `.md`; a PDF render's figures are under `pdf/` in the same folder,
  numbered in drawing order.
- A figure a notebook displays carries nothing figtools wrote: its digest
  is filed in the store, `_figures/` under the same root, keyed by the
  hash of the image, so `render-digest figure <image>` reads it back for a
  PNG, JPEG, SVG or PDF a kernel displayed. Pages and PNGs need no
  tracking for this; ignore them in git with the PDFs.
- `render-digest prune [<project folder>]` lists the digests of documents
  that no longer exist, store entries unused for 30 days, and companions
  in the project whose PDFs are gone, and removes them after asking
  (`--yes` without).
