# Pleias Table Structure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An opt-in "Pleias tables" layout step that rebuilds a page's tables from Pleias-OCR's `rel2` model in pure Go, fixing multi-line cells and spanning headers.

**Architecture:** New package `layout/pleias` turns a page's OCR lines and grayscale image into rel2's inputs, runs `rel2.onnx` on goonnx, decodes element/cell/row/column groups, and ports Pleias's grid builder (`tablefmt.build`). It returns `doc.Block` tables with `Cells`; `doc.MergeTables` swaps them into the built-in layout. `app.Settings.Layout = "pleias"` switches it on from the CLI, web and TUI.

**Tech Stack:** Go, goonnx (`github.com/CathalByrneGit/goonnx`), Svelte 5 + kit-ui. Python 3 (onnxruntime, opencv-python-headless, numpy) is needed only by hand, to make test fixtures.

**Spec:** `docs/superpowers/specs/2026-12-19-pleias-tables-design.md`

## Global Constraints

- The built-in layout stays the default; nothing Pleias runs unless `Layout == "pleias"`.
- No Python or ONNX Runtime at run time. Python only regenerates fixtures.
- Model files: `onnx/rel2.onnx` and `onnx/rel2_gemb.npy` from `PleIAs/Pleias-OCR`. The install patterns are `rel2*`, because `models.Store.Install` matches patterns against the file's base name.
- Missing model error text: `Pleias tables need rel2: run ocrkit models install PleIAs/Pleias-OCR -p 'rel2*'`.
- Constants from `pleias_ocr/layout.py`: `NB = 4096`, `MAXL = 2048`, 25 `CLASSES` in this order: paragraph, header, heading, title, footer, page_number, field_label, field_value, table_cell, table_header, handwritten_note, label, other, checkbox_label, checkbox_box, field_pair, marginalia, footnote, caption, catch_word, signature_mark, drop_capital, advert, noise, equation.
- `sigmoid(x) = 1/(1+exp(-clip(x, -40, 40)))`.
- `rec_emb` is zeros `[1,n,192]` and `has_emb` is zeros `[1,n]`.
- Every ported Go file starts with a comment naming its source file in `PleIAs/Pleias-OCR` (MIT). If the repository has a LICENSE file, copy it to `layout/pleias/LICENSE-PLEIAS`.
- Every table cell keeps `Lines` (indices into `Page.Lines`) and a `BBox`. Empty cells have no lines and a zero box.
- `Rows` stays a flat grid: a spanning cell's text fills every column it covers. Header rows fold into one row, top to bottom, joined by a space ("Q1 Units"). Text inside a cell joins its visual lines with spaces.
- The package is `layout/pleias`, the CLI flag is `-layout`, and the setting is `layout`. Values are `""` (built-in) or `"pleias"`. `"builtin"` is accepted and stored as `""`.
- Commit messages end with the two attribution lines the session requires. No model identifiers go in commits or code.

## Review Focus

- **A page with no table, or whose tables rel2 doesn't find.** Output must be identical to the built-in layout, byte for byte in Markdown. Test: `TestMergeTablesNoTables` (Task 5).
- **Lines lost or doubled in the merge.** This can happen when rel2 takes some lines of a built-in paragraph or table and leaves the rest. Every line index must appear in exactly one block afterwards; the leftover lines of a partly taken built-in block become a paragraph. Test: `TestMergeTablesEveryLineOnce` (Task 5).
- **Degenerate lines.** Empty text, boxes under 3 px, boxes touching or crossing the page edge, and lines wider than the 512 px crop limit. Features must stay finite (no NaN or Inf) and the crop returns zeros. Test: `TestFeaturesDegenerateLines` (Task 2).
- **Pleias chosen but rel2 not installed.** The run must fail before any page is OCR'd, with the install command in the error. Test: `TestProcessPleiasMissingModel` (Task 6).
- **Concurrent web requests on one rel2 model.** The goonnx model is shared between requests, so `Model.Tables` is serialised with a mutex. Test: `TestTablesConcurrent` (Task 5), run with `-race`, skipped without the model.
- **Pages over 2048 lines.** Only the first 2048 lines in sorted order go to rel2, with no panic. Test: `TestPrepareCapsLines` (Task 2).

---

### Task 1: Reference fixtures from Pleias's Python

**Files:**
- Create: `layout/pleias/testdata/reference.py`
- Create: `layout/pleias/testdata/{borderless,multiline,spanning,two}.png` (copied from `scratchpad/tables/`)
- Create: `layout/pleias/testdata/{borderless,multiline,spanning,two}.json` (generated)

**Interfaces:**
- Produces fixture JSON that later tasks read, with these keys:
  `width, height` (int);
  `lines` (the page's OCR lines in ocrkit order: `[{bbox:[x0,y0,x1,y1], text}]`);
  `order` (ints: ocrkit line index of each sorted line, already capped at MAXL);
  `feats` (`[n][34]` float, in sorted order);
  `bags` (`[n][]int` trigram buckets);
  `ge` (`[n][192]` float);
  `out` (`{succ,start,same,cell,cls,row,col,before,cspan,rspan}`, raw rel2 outputs with batch dimension 0 dropped);
  `cls` (`[n]int` argmax);
  `grp` (`[n]int` union-find root);
  `cellg` (`[n]int`);
  `tables` (`[{idx:[]int, rowg:{i:g}, colg:{i:g}, cspan:{i:k}, rspan:{i:k}, result:{n_rows,n_cols,header_rows,grid_ok,cells:[{row,col,row_span,col_span,text,lines,bbox_px,is_header,empty}]}}]`).
  Indices in `idx`, `rowg` and the other table fields are positions in sorted order.

- [ ] **Step 1: Get ocrkit's lines for the four pages.**
  Run: `go build -o $S/ocrkit ./cmd/ocrkit && for f in borderless multiline spanning two; do $S/ocrkit json -model english $S/tables/$f.png > $S/tables/$f.ocr.json; done`
  Here `S=/tmp/claude-0/s/350906293219/scratchpad`.
  Expected: four JSON files, each with `pages[0].lines` non-empty.

- [ ] **Step 2: Fetch the Pleias source into its own directory.**
  Run: `$S/ocrkit -models $S/known/cache models install PleIAs/Pleias-OCR -p '*.py'`
  Expected: `pleias_ocr/layout.py`, `pleias_ocr/_vendor/tablefmt.py` and the modules they import are under `$S/known/cache/hub/PleIAs/Pleias-OCR/`.

- [ ] **Step 3: Write `reference.py`.**
  - Usage: `python3 -I reference.py --src DIR --onnx DIR --ocr page.ocr.json --image page.png --out page.json`.
  - Put `--src` first on `sys.path` and import `pleias_ocr.layout as L` and `pleias_ocr._vendor.tablefmt as TF2`.
  - Load the image with `cv2.imread(path, cv2.IMREAD_COLOR)`, then `cv2.cvtColor(..., COLOR_BGR2GRAY)`.
  - Mirror the table branch of `L.RelV2Layout.assemble_page`, using its functions unchanged: `base_feats`, `rule_maps`, `rule_feats`, `vis_feats`, `groups`, `strict_groups` and `TF2.build`. Run rel2 with `onnxruntime.InferenceSession(rel2.onnx)` and the zero `rec_emb`/`has_emb`.
  - One deliberate difference: elements are gathered by iterating lines in sorted order instead of the reading-order decoder. That keeps reading order (a non-goal) out of the port. Element class = `Counter(...).most_common(1)`, ties to the first line in sorted order. Lines of class `noise` are skipped, as in Pleias.
  - Write every key listed under Interfaces, with floats rounded to 6 decimals.

- [ ] **Step 4: Generate the fixtures in a scratch virtualenv.**
  Run: `python3 -m venv $S/venv && $S/venv/bin/pip install onnxruntime opencv-python-headless numpy && for f in borderless multiline spanning two; do $S/venv/bin/python -I layout/pleias/testdata/reference.py --src $S/known/cache/hub/PleIAs/Pleias-OCR --onnx $S/known/cache/hub/PleIAs/Pleias-OCR/onnx --ocr $S/tables/$f.ocr.json --image layout/pleias/testdata/$f.png --out layout/pleias/testdata/$f.json; done`
  Expected: four JSON files.
  - `multiline.json` has a table whose cells have ≥2 lines.
  - `spanning.json` has a cell with `col_span` ≥ 2 and `header_rows` ≥ 2.
  - `two.json` has 2 tables.
  - If rel2 does not produce these, stop and report it: the premise of the spec fails.

- [ ] **Step 5: Commit** fixtures and script: "Pleias tables: Python reference fixtures".

### Task 2: Page features

**Files:**
- Create: `layout/pleias/npy.go`, `layout/pleias/features.go`, `layout/pleias/rules.go`, `layout/pleias/crop.go`
- Test: `layout/pleias/features_test.go`, `layout/pleias/fixture_test.go` (shared fixture loader)

**Interfaces:**
- Consumes: Task 1 fixtures.
- Produces:
  - `ReadNpy(r io.Reader) (data []float32, shape []int, err error)`: `<f4`/`<f8`, C order, versions 1.0–3.0.
  - `Gray(img image.Image) *image.Gray`: OpenCV BGR2GRAY fixed point, `(R*4899 + G*9617 + B*1868 + 8192) >> 14`, on 8-bit channels.
  - `type pline struct{ BBox ocr.Rect; Text string; Src int }`: Src = index in `Page.Lines`.
  - `prepare(lines []ocr.Line) []pline`: sort by `(round(cy/8), x0)`, stable, Python `round` (half to even), cap `MAXL`.
  - `baseFeats(ls []pline, W, H int) (f [][]float32, bags [][]int)`.
  - `ruleMaps(g *image.Gray) (hr, vr []uint8, w, h int)`: values 0/1.
  - `ruleFeats(ls []pline, hr, vr []uint8, w, h int) [][]float32`.
  - `cropLine(g *image.Gray, b ocr.Rect) (pix []uint8, w int)`: H=64, maxW=512; nil when `h<3 || w<3 || W<4 || W>512`.
  - `visFeats(g *image.Gray, ls []pline) [][]float32`.
  - `glyphEmb(gemb []float32, dim int, bags [][]int) [][]float32`.
  - `features(g *image.Gray, ls []pline) (f [][]float32, bags [][]int)`: 34 = base 18 + rule 8 + vis 8.

- [ ] **Step 1: Write the failing tests.**
  - `loadFixture(t, name) *fixture` reads `testdata/<name>.json` and `<name>.png`.
  - `TestReadNpy`: writes a v1.0 header for a `<f4 (2,3)` and a `<f8 (2,)` array, then reads them back. Checks shape and values; a `>f4` array and a Fortran-order array return an error.
  - `TestPrepareOrder`: for each fixture, `prepare` gives `Src` equal to `fx.Order`.
  - `TestPrepareCapsLines`: 2100 synthetic lines give 2048.
  - `TestBaseFeats`: `|go-py| ≤ 1e-4` on columns 0–17, and bags exactly equal.
    - Text first goes through `strings.TrimSpace` after replacing `\x1f`. Lengths and `isdigit`/`isupper` count runes, as Python counts code points.
    - The bullet class is `^[-•·*–—▪◦●□☐]`. Bag bytes are the UTF-8 of the 3-rune slices of `"^"+lower+"$"`, at most 64. For text with fewer than 3 runes, use one slice, the whole string.
  - `TestRuleFeats`: columns 18–25 within 1e-3.
  - `TestVisFeats`: columns 26–33 within 1e-3.
  - `TestGlyphEmb`: within 1e-5 of `fx.GE`. Skipped unless `OCRKIT_MODELS` holds `hub/PleIAs/Pleias-OCR/onnx/rel2_gemb.npy`.
  - `TestFeaturesDegenerateLines`: lines with text `""`, a 2×2 box, a box past the right edge, and a 4000-px-wide line. Every value is finite; the 2×2 and 4000-px lines have 8 zero vis features.

- [ ] **Step 2: Run them and see them fail.**
  Run: `go test ./layout/pleias/`
  Expected: compile errors for the missing functions.

- [ ] **Step 3: Implement**, following `pleias_ocr/layout.py` (`base_feats`, `rule_maps`, `rule_feats`, `vis_feats`) and `pleias_ocr/rec.py:crop_rec_line`. To match OpenCV exactly:
  - **adaptiveThreshold MEAN_C.**
    - mean = 31×31 box mean, borders replicated, rounded to nearest (`(sum + 480) / 961`).
    - Pixel = 1 when `src - mean <= -15`, else 0.
  - **Morphological open with a k-long rectangle.**
    - Erode, then dilate, both over the window `[x - k/2, x - k/2 + k - 1]` (anchor `k/2`, integer division, the same window for both).
    - Pixels outside the image are ignored.
    - `k = max(25, W/40)` horizontally and `max(25, H/40)` vertically.
  - **rule_feats** truncates the box with Python `int()`, i.e. toward zero, then clamps as the Python does.
  - **Crop.**
    - The box grows by `0.18*0.5*h` on every side. `W = round(w2*64/h2)` with `h2 = 1.18h` and `w2 = w + 0.18h`, using Python `round`.
    - The map is axis-aligned: `sx = q0x + x*(q1x-q0x)/W`, likewise y. This is computed as OpenCV does: the source coordinate in float64 is multiplied by 32 and rounded to int. Integer part = `>>5`, fraction = `&31`.
    - Bilinear weights come from a 32-entry table of `round(32768*w)` products, adjusted so the four sum to 32768. Result = `(Σ v·w + 16384) >> 15`.
    - Borders are replicated (clamp the coordinate).
  - **Percentiles** use numpy linear interpolation. `searchsorted` is side `left`.

- [ ] **Step 4: Run the tests and see them pass.**
  Run: `go test ./layout/pleias/ -run 'Npy|Prepare|Feats|Glyph|Degenerate' -v`
  Expected: PASS. `TestGlyphEmb` passes with `OCRKIT_MODELS=$S/known/cache`.

- [ ] **Step 5: Commit**: "Pleias tables: page features for rel2".

### Task 3: Run rel2 and decode groups

**Files:**
- Create: `layout/pleias/model.go`, `layout/pleias/decode.go`
- Test: `layout/pleias/decode_test.go`, `layout/pleias/model_test.go`

**Interfaces:**
- Consumes: `features`, `glyphEmb`, `prepare`, `ReadNpy`, `Gray` (Task 2).
- Produces:
  - `type Model struct` (holds `*onnx.Model`, `gemb []float32`, `dim int`, `mu sync.Mutex`).
  - `Load(rel2Path, gembPath string) (*Model, error)`.
  - `type outputs struct{ Same, Cell, Row, Col, Cls, CSpan, RSpan [][]float32 }`: row-major `[n][k]`.
  - `(m *Model) run(f, ge [][]float32) (*outputs, error)`: inputs `f[1,n,34]`, `ge[1,n,192]`, `rec_emb[1,n,192]`, `has_emb[1,n]`. Outputs are taken by position from `m.onnx.Outputs`: 0 succ, 1 start, 2 same, 3 cell, 4 cls, 5 row, 6 col, 7 before, 8 cspan, 9 rspan.
  - `type tableIn struct{ Idx []int; RowG, ColG, CellG map[int]int; Head map[int]bool; CSpan, RSpan map[int]int }`.
  - `decode(ls []pline, o *outputs) []tableIn`: tables in order of their first line.
  - `strictGroups(prob [][]float32, idx []int, less func(a, b int) bool) map[int]int`.

- [ ] **Step 1: Write the failing tests.**
  - `TestDecodeMatchesReference`: for each fixture, `decode(prepare(lines), fx.Out)`. Compare:
    - `cls` (argmax), `grp` and `cellg` with the fixture. Groups are compared as partitions, not by label.
    - `tables[k].Idx`, and row, column and cell partitions, equal to the fixture.
    - `Head[i] == (cls[i] == table_header)`, plus cspan and rspan.
  - `TestStrictGroups`: a 3×3 probability matrix `[[1,.9,.1],[.9,1,.2],[.1,.2,1]]` gives `{0:0,1:0,2:1}`. A mean of exactly 0.5 does not join (strict `>`).
  - `TestRel2MatchesReference` (skipped without the model): `run(fx.Feats, fx.GE)` is within `1e-3·max(1,|v|)` of `fx.Out` for same, cell, row, col, cls, cspan and rspan.

- [ ] **Step 2: Run them and see them fail.**
  Run: `go test ./layout/pleias/ -run 'Decode|Strict|Rel2'`
  Expected: compile errors.

- [ ] **Step 3: Implement**, following `layout.py:groups`, `strict_groups` and the table branch of `assemble_page`.
  - `groups` joins i and j where `0.5*(same[i][j]+same[j][i]) > 0`.
  - The cell matrix is `min(sym(σcell), sym(σrow), sym(σcol))`, with `sym(a) = 0.5(a+aᵀ)`. Its strict groups are keyed by `(y0, x0)` over all lines.
  - An element is a `grp` component without `noise` lines. Its class is the most common class, ties to the first line in sorted order. It is a table when that class is table_cell or table_header.
  - Per table: row groups come from `strictGroups(σrow, idx, by (y0,x0))` and column groups from `strictGroups(σcol, idx, by (x0,y0))`. cspan and rspan are the argmax.
  - For ties, sorting is stable over the original index.

- [ ] **Step 4: Run the tests and see them pass.**
  Run: `OCRKIT_MODELS=$S/known/cache go test -race ./layout/pleias/ -run 'Decode|Strict|Rel2' -v`
  Expected: PASS.

- [ ] **Step 5: Commit**: "Pleias tables: run rel2 and decode groups".

### Task 4: Grid builder (port of tablefmt.build)

**Files:**
- Create: `layout/pleias/tablefmt.go`
- Test: `layout/pleias/tablefmt_test.go`

**Interfaces:**
- Consumes: `tableIn`, `pline`, `ruleMaps` output `hr` (Tasks 2–3).
- Produces:
  - `type gridCell struct{ Row, Col, RowSpan, ColSpan int; Text string; Lines []int; BBox ocr.Rect; Header, Empty bool }`. `Lines` holds sorted-order positions; `Text` keeps Pleias's `\n` between visual lines.
  - `type grid struct{ NRows, NCols, HeaderRows int; Cells []gridCell; OK bool }`.
  - `build(ls []pline, t tableIn, hr []uint8, w, h int) *grid`: nil for an empty table.

- [ ] **Step 1: Write the failing test.**
  `TestBuildMatchesReference`: for each fixture table, call `build` with the fixture's `rowg`, `colg`, `cellg`, `cls == table_header`, `cspan`, `rspan` and the `hr` map from `ruleMaps(Gray(png))`. Then check:
  - `NRows`, `NCols`, `HeaderRows` and `OK` equal `result`.
  - The cells (sorted by row, col) equal `result.cells` in row, col, spans, text, lines, header and empty, and bbox within 1e-6.

- [ ] **Step 2: Run it and see it fail.**
  Run: `go test ./layout/pleias/ -run Build`
  Expected: compile error.

- [ ] **Step 3: Implement** a line-by-line port of `pleias_ocr/_vendor/tablefmt.py`: `build`, `_split`, `_dissolve`, `_deskew`, `_pct`, `_text`, `_max_zero_run`, `_has_cmidrule`, `_is_full_rule`.
  - Constants: `EXT = 0.6`, with `BAND_ROWS`, `FUSE` and `STUB_DOWN` false. Leave out the code behind false flags (and `_fuse`).
  - Keep Python's iteration orders where they decide results:
    - The `grp` dict follows first appearance in `idx` order.
    - `sorted(...)` keys use Python tuple order, stable.
    - `_split`'s pair loop runs over the `cb` dict in first-appearance order.
    - `min(range, key=...)` returns the first minimum.
  - `median` is `statistics.median` (mean of the two middle values).
  - Group keys after `_split` become `(g, j)` pairs: represent them as `int64(g)<<16 | j+1`.
  - `bbox_px` uses the boxes from before deskew.

- [ ] **Step 4: Run it and see it pass.**
  Run: `go test ./layout/pleias/ -run Build -v`
  Expected: PASS on all four fixtures.

- [ ] **Step 5: Commit**: "Pleias tables: grid builder".

### Task 5: Tables in ocrkit's document

**Files:**
- Modify: `doc/layout.go` (Block fields, `Cell`)
- Create: `doc/tables.go` (`FoldRows`, `MergeTables`)
- Create: `layout/pleias/page.go` (`Model.Tables`)
- Test: `doc/tables_test.go`, `layout/pleias/page_test.go`

**Interfaces:**
- Consumes: `build`, `decode`, `run`, `features` (Tasks 2–4).
- Produces:
  - `type Cell struct{ Row, Col, RowSpan, ColSpan int; Text string; Lines []int; BBox ocr.Rect; Header bool }`. JSON tags: `row, col, row_span, col_span, text, lines, bbox, header`.
  - `Block.Cells []Cell` (`json:"cells,omitempty"`) and `Block.HeaderRows int` (`json:"header_rows,omitempty"`).
  - `FoldRows(cells []Cell, headerRows int) [][]string`.
  - `MergeTables(p *Page, tables []Block)`.
  - `(m *Model) Tables(img image.Image, lines []ocr.Line) ([]doc.Block, error)`: blocks of type `doc.Table` with `Cells`, `HeaderRows`, `Rows = FoldRows(...)`, `Lines` (sorted ocrkit indices), `BBox` and `Text` empty.

- [ ] **Step 1: Write the failing tests.**
  - `TestFoldRowsSpanningHeader`: cells Q1 (0,1,span 1×2), Units (1,1), Value (1,2), Item (0,0,rowspan 2), then body a,1,2. With `headerRows=2` the result is `[["Item","Q1 Units","Q1 Value"],["a","1","2"]]`.
  - `TestFoldRowsColSpanBody`: a body cell spanning 3 columns repeats its text in all 3.
  - `TestFoldRowsNoHeader`: `headerRows=0` keeps every row.
  - `TestMergeTablesNoTables`: `MergeTables(p, nil)` leaves `p.Blocks` deep-equal to before.
  - `TestMergeTablesReplacesBlocks`: built-in blocks are [heading L0], [table L1–4], [paragraph L5–6], [paragraph L7]. A table over L1–6 gives [heading], [new table], [paragraph L7].
  - `TestMergeTablesEveryLineOnce`: a table taking L3 out of paragraph L2–4 gives the table in the paragraph's place, then a paragraph of L2 and L4 with text from those lines. Every index 0..n-1 appears once across blocks.
  - `TestTablesReference` (page_test, skipped without the model):
    - On each fixture page, `Tables` returns as many blocks as the fixture has tables of at least 2 rows and 2 columns.
    - Cell `Lines` map through `order` to ocrkit indices.
    - `multiline` has a cell with ≥2 lines.
    - `spanning`'s folded first row contains a "<group> <sub>" joined header.
  - `TestTablesConcurrent` (skipped without the model): 4 goroutines call `Tables` on `two.png`; run with `-race`.

- [ ] **Step 2: Run them and see them fail.**
  Run: `go test ./doc/ ./layout/pleias/ -run 'Fold|Merge|TablesReference'`
  Expected: compile errors.

- [ ] **Step 3: Implement.**
  - **Folding.** `FoldRows` makes an `NRows × NCols` grid with every covered slot set to its cell's text. Header rows `0..h-1` fold column by column: non-empty texts top to bottom, a repeat of the slot above skipped, joined by a space. If `h == 0`, there is no folding.
  - **Merging.** `MergeTables` places each table at the index of the first built-in block holding any of its lines. A built-in block that keeps only some of its lines becomes a paragraph of the rest. Its text is the line texts joined by spaces in reading order, its `BBox` is their union, and it stays in its original place. Blocks left with no lines are dropped.
  - **Building blocks in `Tables`.**
    - Tables smaller than 2×2 are dropped, leaving the built-in layout for those lines.
    - Cell `Text` replaces `\n` with a space.
    - Empty grid cells are kept with no lines and a zero box.
    - Hold `m.mu` for the whole call.

- [ ] **Step 4: Run the tests and see them pass.**
  Run: `OCRKIT_MODELS=$S/known/cache go test -race ./doc/ ./layout/pleias/ -v -run 'Fold|Merge|TablesReference|Concurrent' && go test ./...`
  Expected: PASS, and the rest of the suite is still green (Markdown, CSV, extract and nested consumers read `Rows` unchanged).

- [ ] **Step 5: Commit**: "Pleias tables: cells in the document and merge with the built-in layout".

### Task 6: Settings, model files and surfaces

**Files:**
- Modify: `models/known.go` (add `Patterns`, a layout entry), `models/store.go` (`TableModel`)
- Modify: `app/settings.go` (`Layout`, `LayoutChoices`), `app/app.go` (load before OCR, merge after Analyze)
- Modify: `cmd/ocrkit/main.go` (`-layout`, usage line, `models known` prints Kind "layout")
- Modify: `web/server.go` (`layout` in the choices the info endpoint returns), `web/ui/src/AdvancedSettings.svelte`, `web/ui/src/HubView.svelte`, `web/ui/src/api.ts`
- Modify: `tui/tui.go` (a "Tables" choice row in the settings overlay)
- Test: `models/known_test.go` (new), `app/app_test.go` (new or existing), `models/store` tests

**Interfaces:**
- Consumes: `pleias.Load`, `(*pleias.Model).Tables`, `doc.MergeTables`.
- Produces:
  - `KnownModel.Patterns []string` (`json:"patterns,omitempty"`). New entry: `{Repo:"PleIAs/Pleias-OCR", Kind:"layout", SizeMB:16, Score:"", Note:"table structure; choose Tables: Pleias model", Patterns:[]string{"rel2*"}}`.
  - `(s *Store) TableModel() (*pleias.Model, error)`: loaded once and cached on the Store under `s.mu`. The error text is from Global Constraints.
  - `Settings.Layout string` (`json:"layout,omitempty"`).
  - `var LayoutChoices = []string{"builtin", "pleias"}`.

- [ ] **Step 1: Write the failing tests.**
  - `TestSettingsLayoutNormalised`: `"builtin"` → `""`, `"pleias"` → `"pleias"`, `"bogus"` → `""`.
  - `TestTableModelMissing`: a Store on an empty temp dir gives an error equal to the Global Constraints text.
  - `TestProcessPleiasMissingModel`: `app.Process` with `Settings{Layout:"pleias"}` on an empty store returns that error. No engine is built, and no `Progress` call happens.
  - `TestKnownLayoutEntry`: exactly one `Kind=="layout"` entry, with `Patterns == ["rel2*"]`.

- [ ] **Step 2: Run them and see them fail.**
  Run: `go test ./app/ ./models/ -run 'Layout|TableModel|Pleias|Known'`
  Expected: compile errors.

- [ ] **Step 3: Implement.**
  - **app.Process.** When `st.Layout == "pleias"`, call `store.TableModel()` before `store.Engine`. After `doc.Analyze`, call `doc.MergeTables(&d.Pages[i], tables)` for each page, where `tables, err := tm.Tables(pages[i], results[i].Lines)`. Errors wrap as `page %d: %w`.
  - **CLI.** `fs.StringVar(&st.Layout, "layout", "", "table layout: builtin|pleias")`, plus a usage line `-layout pleias  rebuild tables with Pleias-OCR's rel2 model (models install PleIAs/Pleias-OCR -p 'rel2*')`.
  - **Web Advanced settings.**
    - A "Tables" SelectDropdown with options "Built-in" (`""`) and "Pleias model" (`"pleias"`), and help text "Pleias rebuilds tables with a structure model: better on wrapped cells and spanning headers. Install PleIAs/Pleias-OCR first."
    - `layout` is already in `settings`, so the run key covers it.
  - **HubView.**
    - A third Known group, "Find tables", with hint "choose under Advanced settings", from `kind === "layout"`.
    - Installing a known entry that has `patterns` sends those patterns. The file list preselects only matching files.
  - **TUI.** A choice row "Tables" (`gets` on `Layout`, options builtin/pleias, help "pleias: table structure model; needs PleIAs/Pleias-OCR rel2").

- [ ] **Step 4: Run the tests and see them pass.**
  Run: `go test ./... && go vet ./... && (cd web/ui && npm run check && npm run build) && go build ./...`
  Expected: all pass; svelte-check reports 0 errors.

- [ ] **Step 5: Commit**: "Pleias tables: -layout setting in the CLI, web UI and TUI".

### Task 7: End to end, README, push

**Files:**
- Modify: `README.md` (Tables section, `-layout` flag, Known-to-work "Tables" row)
- Modify: `docs/` screenshots only if the Advanced settings or Hub screenshots change visibly (`web-hub.png`)

- [ ] **Step 1: CLI before/after.**
  Run: `for f in multiline spanning borderless two; do $S/ocrkit md -models $S/known/cache $S/tables/$f.png > $S/tables/$f.builtin.md; $S/ocrkit md -models $S/known/cache -layout pleias $S/tables/$f.png > $S/tables/$f.pleias.md; done`
  Expected:
  - `multiline.pleias.md` has one table with every work-order row; long descriptions sit inside their cells, not as paragraphs.
  - `spanning.pleias.md`'s header row has "Q1 Units"-style folded names.
  - `borderless` and `two` are no worse than built-in: same table count, same cells.
  - Record the timing difference per page.

- [ ] **Step 2: Web UI.** Start `ocrkit serve -models $S/known/cache`. With Playwright:
  - Set Advanced settings → Tables → Pleias model on `spanning.png`. The run is marked out of date, then re-runs.
  - The Markdown view shows the folded header, and clicking a cell highlights its box on the page.
  - Screenshot at deviceScaleFactor 1 for checking.
  - Stop the server with `pkill -f "ocrkit serve"`.

- [ ] **Step 3: Missing model.** `ocrkit md -models $(mktemp -d) -offline -layout pleias $S/tables/two.png` prints the install command and exits non-zero.

- [ ] **Step 4: README.**
  - A "### Tables" subsection: what Pleias tables fix, how to install, the `-layout pleias` flag and web setting, the measured speed cost, and the MIT credit with a link to `PleIAs/Pleias-OCR`.
  - Add the layout row to the Known to work table.

- [ ] **Step 5: Final check and push.**
  Run: `go test ./... && go vet ./... && git push -u origin claude/tender-heisenberg-kcxk8j`
  Expected: green and pushed.
  Commit: "Pleias tables: README and end-to-end check".
