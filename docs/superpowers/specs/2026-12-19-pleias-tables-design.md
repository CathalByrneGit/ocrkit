# Table structure from Pleias-OCR's rel2 model

## Why

ocrkit builds tables from where text sits on the page. That works for simple
ruled and borderless tables, but fails on two common cases (checked on
rendered test pages):

- **Cells that wrap onto several lines.** A work order with long descriptions
  becomes a one-row table followed by loose paragraphs.
- **Spanning headers.** "Q1" over "Units | Value" drops out of the table, so
  the columns lose their group names.

Pleias-OCR (MIT, `PleIAs/Pleias-OCR`) ships `rel2`, a 4M-parameter model that
predicts, for the text lines of a page, which share a row, a column and a
cell, which are table headers, and how far cells span. Its Python package
turns those predictions into a grid (`pleias_ocr/layout.py`,
`pleias_ocr/_vendor/tablefmt.py`). `rel2.onnx` runs on goonnx. Its inputs are
built from each line's box and text, the page's ruling lines and ink
statistics, so it can run on ocrkit's own OCR lines, whichever recogniser
read them.

## Goals

- Optional "Pleias tables" layout step that rebuilds tables from `rel2`,
  fixing multi-line cells and spanning headers, in pure Go on goonnx.
- Works after any model (language packs, PP-OCRv6, docTR, ...).
- Every table cell keeps its lines and a bounding box, so citations and the
  web UI's "where it was read" keep working.
- Same outputs everywhere tables go today: Markdown, text, JSON, CSV,
  schema extraction, MCP.
- Available from the CLI (`-layout pleias`), the web UI (Advanced settings)
  and the TUI settings overlay.

## Non-goals (for this change)

- rel2's other outputs: reading order, roles (header/footer/page number),
  field label/value pairs, checkboxes. They may come later.
- Pleias's own detector, router, recognisers, maths and handwriting.
- Tables that continue across pages.

## Anti-goals

- Slowing down the default. The built-in method stays the default; Pleias
  runs only when chosen.
- A Python or ONNX Runtime dependency at run time.
- Tables whose cells can no longer be traced back to the page.

## Approaches considered

1. **Port the rel2 table path to Go (chosen).** Features, decoding and the
   grid builder, ~1,000 lines of Python. Single binary, any recogniser,
   default unchanged. Cost: a careful port; features must match Python closely
   or predictions drift.
2. **Run the whole Pleias pipeline as a model** (its detector, router and
   recognisers too). Possibly better reading on hard pages, but a much larger
   port, mostly unrelated to tables.
3. **Call the Pleias Python package.** Quickest, but breaks the pure-Go single
   binary. Rejected.

## Design

### Model files

Only `onnx/rel2.onnx` (13 MB) and `onnx/rel2_gemb.npy` (3 MB) are needed.
`models.KnownModels` gains a "layout" entry for `PleIAs/Pleias-OCR` with
install patterns `onnx/rel2*`, so the Hugging Face tab and
`ocrkit models known` offer it. The store resolves the two files from an
installed `PleIAs/Pleias-OCR`; if they're missing, choosing Pleias fails with
the exact install command.

### Pipeline (new package `layout/pleias`)

Runs per page after OCR, on the grayscale page image and `ocr.Result` lines:

1. **Lines**: sort by (round(center_y/8), x0); cap at 2048.
2. **Features**, 34 per line, matching `layout.py`:
   - `base_feats` (18): geometry, text statistics.
   - `rule_feats` (8): from horizontal/vertical rule maps. Rule maps = mean
     adaptive threshold (block 31, C 15, inverted) then morphological opening
     with a `max(25, W/40)`×1 and 1×`max(25, H/40)` rectangle.
   - `vis_feats` (8): from the line crop (`crop_rec_line`, H=64, max width
     512, 18 % padding; axis-aligned boxes, so an affine resample with
     replicated borders. Bilinear throughout: OpenCV's `warpPerspective`
     treats the area filter Pleias asks for as bilinear).
3. **Glyph embedding** `ge` (192): mean of `rel2_gemb` rows for the line's
   character-trigram CRC32 buckets (`^text$`, lower-cased, mod 4096, ≤ 64).
   A small `.npy` reader (float32/float64, C order) goes in the package.
4. **rec_emb / has_emb**: zeros (ocrkit has no Pleias recogniser embeddings).
5. **Run rel2**, then decode: classes = argmax of `cls` over the 25 Pleias
   classes; element groups = union-find over `same > 0`; cell groups =
   `strict_groups` over min(cell, row, col) symmetric sigmoids; per table
   element, row and column groups via `strict_groups`; `cspan`/`rspan` argmax.
6. **Grid**: port `tablefmt.build` (rows/columns as bands, cell hulls, span
   extension, header rows, rule detection with the horizontal rule map,
   `grid_ok`).

### Into ocrkit's document

`doc.Block` gains:

```go
Cells      []Cell `json:"cells,omitempty"`       // set when the table came from a structure model
HeaderRows int    `json:"header_rows,omitempty"`
// Cell: Row, Col, RowSpan, ColSpan int; Text string; Lines []int; BBox ocr.Rect; Header bool
```

`Rows` stays the flat grid every consumer already reads: a cell spanning
columns fills each of them, and several header rows fold into one, joined
top to bottom ("Q1 Units", "Q1 Value"). Text inside a cell joins its visual
lines with spaces.

Merging with the built-in layout: `doc.Analyze` runs as today. Each rel2
table replaces the built-in blocks whose lines it takes over, at the
position of the first of them. Lines rel2 puts in a table that the built-in
layout had in paragraphs move into the table. Everything else is unchanged.

### Settings and surfaces

- `app.Settings.Layout`: `""` (built-in, default) or `"pleias"`. CLI flag
  `-layout pleias`; web Advanced settings "Tables: Built-in / Pleias model";
  TUI settings overlay; included in the web run key, so changing it marks
  results out of date.
- Markdown and the web Markdown view use the folded header row. JSON
  carries `cells` and `header_rows` for anyone who wants the spans.

### Testing

- **Reference fixtures from Python.** A script (kept in the repository, run
  by hand, needs onnxruntime + opencv + numpy) takes ocrkit's lines for the
  four test pages (work order, quarterly sales, borderless results, two
  tables), runs Pleias's own `layout.py` code and writes `testdata/` JSON:
  input lines, features, rel2 outputs and the final cells.
- **Go tests without the model**: features against the fixture (tolerance
  1e-3; rule and visual features checked against the fixture images);
  decoding and `tablefmt` against the recorded rel2 outputs, exact cells.
- **Go test with the model**: skipped unless rel2 is installed
  (`OCRKIT_MODELS`); checks the end-to-end grid for each page.
- End to end in the CLI and web UI on the test pages, before and after.

## Calls made by the builder (not discussed)

- Pleias is opt-in, not switched on automatically when installed.
- Spanning headers fold into one header row in `Rows` and Markdown, rather
  than HTML tables in Markdown.
- The package is `layout/pleias`; the flag and setting are named `layout`.
- rec_emb is left empty rather than porting Pleias's recogniser.
