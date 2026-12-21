# Pleias Engine, Stage 1 (Printed Pages) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Read printed pages in Go exactly as `pleias_ocr.engine.PleiasOCR.predict_image` does: orientation, line finding, script routing, the four printed readers, rel2 reading order and elements, and Pleias's Markdown. Every step is checked against Pleias's own Python.

**Architecture:** The engine lives in `layout/pleias`, next to the rel2 table port whose unexported pieces it reuses (features, groups, `build`). There is one Go file per Python module: det, orient, route, rec, assemble, markdown, engine. A `Bundle` reads `onnx/manifest.json`. A committed reference script runs Pleias's Python on fixture pages and writes each stage's inputs and outputs. Go tests feed each stage the Python inputs, so mismatches don't compound, then run the whole page end to end. OpenCV operations are ported with golden vectors produced by cv2 itself.

**Tech Stack:** Go 1.27, goonnx, stdlib `image`; Python reference: onnxruntime 1.32, opencv 5.1, numpy (scratch venv, run by hand).

**Spec:** `docs/superpowers/specs/2026-12-21-pleias-engine-design.md` (stage 1 row of "Stages and when entries join").

## Global Constraints

- Pure Go on goonnx; no new Go dependencies.
- Pinned bundle: PleIAs/Pleias-OCR @ `62cdc1b3e666d80e03c27183315808670ab22a9c`, `onnx/*` (the models this stage uses: det, orient2_page, orient2_line, route_v2_enc, route_v2_page, rec_base, rec_cjk, rec_rtl, rec_world, rel2, rel2_gemb.npy, vocabs.json, manifest.json).
- Config values come from the manifest's `defaults`, falling back to the same defaults the Python `cfg.get(...)` calls use (e.g. `adaptive_dense_trig` 9.0, `adaptive_mh_dense` 22.0, `det_dense_thr` 0.60, `det_col_rule_cut` true, `rec_pix` 8192, `norm_dark_microfilm` true, `rec_empty_fallback` true, `bilingual_recheck` true).
- Tests that need the models skip unless `OCRKIT_PLEIAS_BUNDLE` names a directory that holds `manifest.json`. Tests on JSON fixtures and cv2 vectors always run.
- Fixture images are grayscale PNGs decoded by cv2 from Pleias's MIT samples, or derived from them, so Go and Python see identical pixels.
- Python is run with `-I`. The script loads `pleias_ocr` without its `__init__` (which imports music); it loads no pickle.
- Comparison tolerances: boxes and quads 1.0 px; probabilities 2e-3; texts, element types, element order and Markdown exact. A test that needs a looser bound gets a ledger ruling.
- No model identifiers in code, commits or docs; commit trailers as the repository uses them.
- Not in this stage: LineNet, handwriting readers, maths (`Math1DReader`), app/catalogue wiring. The engine treats `handwriting` as `"auto"` with no handwriting models, and keeps `math_lines` at 0.

## Review Focus

1. A blank page (no lines found) gives an empty element list and `"\n"` Markdown, with no panic. Test in Task 10.
2. A tiny-print or very large page takes the adaptive second detection pass. The `small` fixture (sample 01 at half size) and sample 03 (2748 px wide) cover it in Tasks 4 and 10.
3. A page that is rotated 90° comes out upright, with element boxes mapped back to the input. The `rotated` fixture covers it in Tasks 5 and 10.
4. A single-line strip image is read as one line through the strip path. The `strip` fixture covers it in Task 10.
5. Two goroutines reading pages at once through one `Engine` don't race. A `-race` test in Task 10.

---

### Task 1: Reference script, fixtures and cv2 vectors

**Files:**
- Create: `layout/pleias/testdata/engine/reference.py`
- Create: `layout/pleias/testdata/engine/{dutch,korean,arabic,natural,gazetteer,small,rotated,strip}.png` and a `.json` beside each
- Create: `layout/pleias/testdata/engine/cv2ops.json`
- Modify: `NOTICE` (credit the sample pages)

**Interfaces:**
- Produces: one JSON per fixture with these keys (all numbers rounded to 6 places):
  - `gray`: sha256 of the normalised grayscale pixels;
  - `orient`: `{page_k, page_p, lines, p180_mean, p180_share, flip, rot_k}`;
  - `det`: `{boxes, quads, regs}` for the final upright image (`quads` aligned with `boxes`, null where qmap had none);
  - `route`: `{p_script4, p_math, p_hand, doc_hm, nt_mask}` on the detected boxes;
  - `kept`: indices after non-text filtering;
  - `reads`: `[{i, text, hw, conf, emb8}]` (`emb8` = the first 8 values of rec_emb);
  - `lines`: the line dicts passed to `assemble_page`, with the full `rec_emb` where present;
  - `doc`: `predict_image(...)["json"]`;
  - `markdown`.
- Produces: `cv2ops.json` holding cases for `resize_area`, `resize_linear`, `warp`, `components`, `adaptive_mean`, `close_ellipse`, `percentile`. Each case gives the input (small seeded random or striped uint8 images, as base64 plus shape), the parameters, and cv2's output.

- [ ] **Step 1: Write `reference.py`.** Usage: `python3 -I reference.py --src DIR --out DIR`, where `--src` is a checkout of the pinned revision (the directory holding `pleias_ocr/`, `onnx/` and `samples/`).
  - It registers `pleias_ocr` and `pleias_ocr._vendor` as bare packages, like `layout/pleias/testdata/reference.py`.
  - It builds `PleiasOCR(src/onnx, threads=1)` and wraps `orient_page`, `line_flip_vote`, `detect_page`, `router.route`, `recognizer.read_page` and `layout.assemble_page` to record each call's inputs and outputs, then calls `predict_image` once per fixture. It keeps the records from the last call of each function, so the final upright image is the one recorded.
  - It writes the fixture images:
    - `dutch` = 01, `korean` = 02, `arabic` = 07, `natural` = 03, `gazetteer` = 05, each decoded with `cv2.IMREAD_GRAYSCALE`;
    - `small` = 01 resized to half size with INTER_AREA;
    - `rotated` = 01 put through `np.rot90(…, -1)` (90° clockwise);
    - `strip` = sample 03 cropped to the box of its longest detected line, padded 6 px.
  - It asserts `doc.page.math_lines == 0` for every fixture.
  - It generates `cv2ops.json` with a fixed `np.random.default_rng(7)`. Cases:
    - INTER_AREA down 2×, down 2.5×, down 3×, and up 1.7×;
    - INTER_LINEAR up 1.6× and down 1.3×;
    - `warpPerspective` of a slanted quad with INTER_LINEAR and BORDER_REPLICATE;
    - `connectedComponentsWithStats` with connectivity 8 on a 40×30 random binary image;
    - `adaptiveThreshold` MEAN_C with block 31 and C 12;
    - MORPH_CLOSE with a (15,15) ellipse;
    - `np.percentile` with q (2, 50, 98) and (5, 95).

- [ ] **Step 2: Run it.**
  Run: `cd /tmp/claude-0/s/350906293219/scratchpad && venv/bin/python -I /home/user/ocrkit/layout/pleias/testdata/engine/reference.py --src pocr --out /home/user/ocrkit/layout/pleias/testdata/engine`
  Expected: 8 PNG + 8 JSON + `cv2ops.json`, no assertion error. `rotated.json` has `orient.rot_k` 1 or 3. `strip.json` has one element.

- [ ] **Step 3: Add the NOTICE paragraph and commit.** The paragraph says the test pages are derived from Pleias-OCR's `samples/` (MIT, © PleIAs).
```bash
git add layout/pleias/testdata/engine NOTICE && git commit -m "pleias engine: reference fixtures from Pleias's own Python"
```

### Task 2: OpenCV operations

**Files:**
- Create: `layout/pleias/cv.go`
- Test: `layout/pleias/cv_test.go`

**Interfaces:**
- Produces, on `type gray struct{ W, H int; Pix []uint8 }` with `func (g *gray) at(x, y int) uint8` and `func toGray(*image.Gray) *gray`:
  - `resizeArea(g *gray, w, h int) *gray`: cv2 INTER_AREA for uint8, both its downscale (area-weight) and upscale paths, with cv2's rounding.
  - `resizeLinear(g *gray, w, h int) *gray`: cv2 INTER_LINEAR for uint8 (its 11-bit fixed-point coefficients).
  - `perspective(src [4][2]float32, dst [4][2]float32) [9]float64`: getPerspectiveTransform.
  - `warp(g *gray, m [9]float64, w, h int) *gray`: warpPerspective with INTER_LINEAR and BORDER_REPLICATE, using the arithmetic that `cropLine` already matches. `cropLine` is then rewritten on top of `warp`, keeping its tests green.
  - `components(bin []uint8, w, h int) (n int, lab []int32, stats [][5]int)`: connectedComponentsWithStats with connectivity 8; label numbering and stats as cv2 gives them.
  - `adaptiveMean(g *gray, block int, c float64) []uint8`: generalises `adaptiveThreshold` in rules.go, which calls it.
  - `closeEllipse(bin []uint8, w, h, kw, kh int) []uint8` and `dilateRect(bin []uint8, w, h, kw, kh int) []uint8`.
  - `percentileU8(pix []uint8, qs ...float64) []float64`: numpy linear interpolation.

- [ ] **Step 1: Write `TestCV2Vectors`.** It loads `cv2ops.json` and, for each case, runs the matching Go function and requires identical bytes. Labels and stats must be equal, and percentiles must agree within 1e-9.
- [ ] **Step 2: Run it.** Run: `go test ./layout/pleias -run TestCV2Vectors`. Expected: FAIL (undefined functions).
- [ ] **Step 3: Implement `cv.go`.** Port each function from OpenCV 5.1's `imgproc` sources (resize.cpp, imgwarp.cpp, connectedcomponents.cpp, thresh.cpp, morph.cpp), keeping cv2's integer and rounding behaviour.
- [ ] **Step 4: Run it, plus the existing package tests.** Run: `go test ./layout/pleias`. Expected: PASS.
- [ ] **Step 5: Commit.** `git add layout/pleias/cv.go layout/pleias/cv_test.go layout/pleias/crop.go layout/pleias/rules.go && git commit -m "pleias: OpenCV operations matched to cv2"`

### Task 3: Bundle

**Files:**
- Create: `layout/pleias/bundle.go`
- Test: `layout/pleias/bundle_test.go`

**Interfaces:**
- Produces:
  - `type Config struct`: one field per manifest default this stage reads, plus the `cfg.get` fallbacks listed in Global Constraints.
  - `type Bundle struct{ Dir string; Name string; Cfg Config; Vocabs map[string][]string }`.
  - `func OpenBundle(dir string) (*Bundle, error)`: accepts `dir` or `dir/onnx`, like the Python.
  - `func (b *Bundle) model(key string) (*onnx.Model, error)`: loads on first use, caches, and is safe for concurrent use.
  - `func (b *Bundle) Has(key string) bool`.
- Helpers used by later tasks: `func bundleDir(t *testing.T) string`, which skips unless `OCRKIT_PLEIAS_BUNDLE` is set, and `func loadFixture(t *testing.T, name string) (*gray, fixture)`.

- [ ] **Step 1: Write the tests.**
  - `TestOpenBundleManifest`: with a temporary directory holding a copied `manifest.json` and a tiny `vocabs.json`, it checks `Cfg.DetCanvas == [2]int{1024, 768}`, `Cfg.Orient2Thr == 0.9` and `Cfg.RelEmbDim == 192`, and that `Has("rec_hw_latin")` is false when the file is missing.
  - `TestOpenBundleMissing`: the error names `manifest.json`.
- [ ] **Step 2: Run them.** Run: `go test ./layout/pleias -run TestOpenBundle`. Expected: FAIL.
- [ ] **Step 3: Implement `bundle.go`.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "pleias: bundle manifest and lazy models"` with the files named.

### Task 4: Detection

**Files:**
- Create: `layout/pleias/det.go`
- Test: `layout/pleias/det_test.go`

**Interfaces:**
- Consumes: `gray`, the cv functions, `Bundle.model("det")`.
- Produces:
  - `type region struct{ Cls string; BBox ocr.Rect; Score float64 }`;
  - `type detOut struct{ core, dist, reg []float32; h, w int }` (one det run);
  - `type detCache struct{ can *canvas; out detOut }`;
  - `func normalizeDarkMicrofilm(g *gray) *gray`;
  - `func letterbox(g *gray, H, W int) *canvas` (`canvas{H, W int; Pix []float32; S float64}`);
  - `func decodeBoxes(core, dist []float32, h, w int, thr float64) []ocr.Rect`;
  - `func decodeQuads(...) ([]ocr.Rect, []ocr.Quad)`;
  - `func decodeRegions(reg []float32, k, h, w int, thr float64, close map[string]int) []region`;
  - `func detectVerticalRules(g *gray) []uint8`;
  - `func (e *Engine) detectPage(g *gray, cache *detCache) (boxes []ocr.Rect, quads map[[4]float64]ocr.Quad, regs []region, err error)`. The quad map key is the box rounded to 0.1, as in Python.

- [ ] **Step 1: Write the tests.**
  - `TestDetectPageFixtures`: for each fixture except `strip`, run `detectPage(upright image, nil)` and require:
    - the same number of boxes as `det.boxes`, matched in order, each within 1.0 px;
    - the same quads within 1.0 px;
    - the same region classes, with boxes within 1.0 px.
    The upright image is the fixture rotated by `orient.rot_k`.
  - `TestNormalizeDarkMicrofilm`: a uniform image with p50 = 80 and p95 = 120 is scaled by 242/120; a white page is unchanged.
- [ ] **Step 2: Run them.** Run: `OCRKIT_PLEIAS_BUNDLE=/tmp/claude-0/s/350906293219/scratchpad/pocr/onnx go test ./layout/pleias -run 'TestDetectPage|TestNormalize'`. Expected: FAIL.
- [ ] **Step 3: Implement `det.go`** from det.py, including the adaptive second pass, the dense column-rule cut and the landscape canvas swap.
- [ ] **Step 4: Run them.** Expected: PASS for all 7 fixtures.
- [ ] **Step 5: Commit.**

### Task 5: Orientation

**Files:**
- Create: `layout/pleias/orient.go`
- Test: `layout/pleias/orient_test.go`

**Interfaces:**
- Produces:
  - `func rot90(g *gray, k int) *gray` (numpy `rot90` semantics: counter-clockwise);
  - `func (e *Engine) orientPage(g *gray) (k int, p float64, err error)`;
  - `func (e *Engine) lineFlipVote(g *gray) (n int, pMean, share float64, cache *detCache, err error)`;
  - `func (e *Engine) orient(g *gray) (up *gray, rotK int, info Orient2, cache *detCache, err error)`. This holds the orientation block of `predict_image`, including the fallback that re-votes on the original image and the flip rule. `Orient2` mirrors the `orient2` JSON keys.

- [ ] **Step 1: Write `TestOrientFixtures`.** For each fixture except `strip`, `orient(fixture image)` gives `rotK == orient.rot_k`, `page_k` and `flip` equal, `lines` equal, and `page_p`, `p180_mean`, `p180_share` within 2e-3.
- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run it.** Expected: PASS, with `rotated` giving `rot_k` 1 or 3 as the fixture says.
- [ ] **Step 5: Commit.**

### Task 6: Routing

**Files:**
- Create: `layout/pleias/route.go`
- Test: `layout/pleias/route_test.go`

**Interfaces:**
- Produces:
  - `type routing struct{ Script [][4]float32; Math, Hand []float32; DocHM [2]float32; NonText []bool }`;
  - `func tightenStripBox(g *gray, b ocr.Rect) ocr.Rect`;
  - `func cropRouteLine(g *gray, b ocr.Rect, maxW int) ([]float32, int)` (window 1, dark_line false: the manifest values);
  - `func (e *Engine) route(g *gray, boxes []ocr.Rect, strip bool) (routing, error)`.

- [ ] **Step 1: Write the tests.**
  - `TestRouteFixtures`: feed `det.boxes` and the upright image. Require every probability within 2e-3 of `route`, the argmax of each script row equal, and `nt_mask` equal.
  - `TestTightenStripBox`: a 200×60 white image with a black bar at x 40–160, y 20–40 gives `[40-p, 20-p, 160+p, 40+p]` with `p = max(2, 0.08*20)`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement them.** Batches of up to 384 crops, sorted by width, as in `_prep_v2`.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 7: Printed recognition

**Files:**
- Create: `layout/pleias/rec.go`
- Test: `layout/pleias/rec_test.go`

**Interfaces:**
- Produces:
  - `type read struct{ Text string; HW bool; Conf float64; Emb []float32 }`;
  - `func cropRecLine(g *gray, q *ocr.Quad, b ocr.Rect, H, maxW int) *gray` (the quad path when `q != nil`);
  - `func ctcGreedy(lg []float32, T, C, n int, chars []string) (string, float64)`;
  - `func visualRTL(s string) string`;
  - `func countScriptChars(s, group string) int`;
  - `func (e *Engine) readPage(g *gray, boxes []ocr.Rect, quads map[[4]float64]ocr.Quad, rt routing, strip bool) (map[int]read, int, error)`. It covers the printed groups, the vertical-line double crop, the `rec_pix` chunking, the printed branch of fallback 1 (with no handwriting models, every candidate goes to the `fb_pr` path when its gate allows) and the bilingual recheck. It returns the reads and `n_crop_dropped`.

- [ ] **Step 1: Write the tests.**
  - `TestCTCDecode`: ids `[0,5,5,0,6,1,7]` over a vocab where id k is `chars[k-2]` decode to `chars[3]+chars[4]+chars[5]`. A `\alpha` token followed by a letter gets a space.
  - `TestVisualRTL`: `visualRTL("abc 12")` is `"abc 12"` (the reversed string `"21 cba"` is one LTR run, reversed back), and `visualRTL("שלום 12")` is `"12 םולש"`.
  - `TestReadPageFixtures`: feed `det.boxes`/`quads` filtered by `kept`, plus the fixture's `route`. Every read's text must equal `reads[].text` exactly, its `conf` must be within 2e-3, its `hw` must be equal, and its first 8 embedding values within 2e-3.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement `rec.go`** from rec.py's printed path.
- [ ] **Step 4: Run them.** Expected: PASS on all fixtures, including `korean` (cjk) and `arabic` (rtl).
- [ ] **Step 5: Commit.**

### Task 8: Page assembly

**Files:**
- Create: `layout/pleias/assemble.go`
- Modify: `layout/pleias/model.go` (`run` takes the recogniser embeddings and returns outputs 0, 1 and 7 too)
- Test: `layout/pleias/assemble_test.go`

**Interfaces:**
- Consumes: `features`/`featuresWith`, `glyphEmb`, `unionGroups`, `strictGroups`, `build` (existing); `cropRecLine`.
- Produces:
  - `type pageLine struct{ BBox ocr.Rect; Quad ocr.Quad; Text string; HW bool; Conf float64; Emb []float32 }`;
  - `type Element struct{ ID, Type, Ink, Text, Label, Value string; BBox ocr.Rect /*px*/; ValueBBox *ocr.Rect; Lines []int /*indices into Page.Lines*/; Table *grid }`;
  - `func logHingeJML(succ [][]float32, start []float32, before [][]float32, n int) []int`;
  - `func (m *Model) assemble(g *gray, lines []pageLine, regs []region) ([]Element, []pageLine, error)`. It returns the elements and the lines in their sorted (`S_`) order, which `Element.Lines` indexes.
  - `func elementsJSON(els []Element, lines []pageLine, W, H int) []map[string]any`: Pleias's `doc.elements` form (0–1000 ints), for comparison and for Markdown.
  - `func unrotate(els []map[string]any, k int)`.
- `Tables` keeps its behaviour. It passes zero embeddings as before, and its tests stay green.

- [ ] **Step 1: Write the tests.**
  - `TestLogHingeJML`: hand-made 3-line matrices where `before` forbids 1 before 0 give the order `[0,1,2]`; n = 1 gives `[0]`.
  - `TestAssembleFixtures`: feed the fixture's `lines` (with their `rec_emb`) and `det.regs`. `elementsJSON` must equal `doc.elements` for `id`, `type`, `text`, `label`, `value`, `ink` and table cells exactly, and for `bbox` within 1. Fixtures rotated by Python are compared after `unrotate`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement `assemble.go`**, including:
  - the region insertion: image, signature, barcode and qr_code, placed by y;
  - the `_SEP` scrub;
  - the noise drop;
  - the `hw_page` ordering branch (unused in this stage), left out with a comment that it arrives in stage 2.
- [ ] **Step 4: Run them, plus `go test ./layout/pleias`.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 9: Markdown

**Files:**
- Create: `layout/pleias/markdown.go`
- Test: `layout/pleias/markdown_test.go`

**Interfaces:**
- Produces: `func Markdown(elements []map[string]any, furniture bool) string`, a port of `_vendor/markdown.py`'s `to_md` with `PARASPLIT` and `FILL` false, as they are when the engine imports it. It covers `balance_math`, `close_element`, `join_lines`, `table_html`, `table_html_v2`, the SKIP set and the equation rule. HTML escaping matches Python's `html.escape` (it escapes `&`, `<`, `>`, `"` and `'`).

- [ ] **Step 1: Write the tests.**
  - `TestMarkdownFixtures`: `Markdown(fixture doc.elements, false)` equals the fixture's `markdown` exactly, for all 8. These run without the bundle.
  - `TestBalanceMath`: `"a $x$ b $"` becomes `"a $x$ b "`; `"$$y$$"` is unchanged.
  - `TestJoinHyphen`: lines `"exam-"` and `"ple"` join to `"example"`.
- [ ] **Step 2: Run them.** Run: `go test ./layout/pleias -run 'TestMarkdown|TestBalance|TestJoin'`. Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 10: Engine and doc mapping

**Files:**
- Create: `layout/pleias/engine.go`
- Modify: `doc/layout.go` (add `Kind string \`json:"kind,omitempty"\`` to `Block`)
- Test: `layout/pleias/engine_test.go`

**Interfaces:**
- Consumes everything above.
- Produces:
  - `type Engine struct` (bundle, rel2 `*Model`, mutex);
  - `func NewEngine(b *Bundle) (*Engine, error)`, which loads rel2 from the bundle;
  - `type PageResult struct{ Elements []map[string]any; Markdown string; Page doc.Page; Orient2 *Orient2; Rotation int }`;
  - `func (e *Engine) Read(img image.Image) (*PageResult, error)`: `predict_image` with script auto, handwriting auto (no handwriting models in this stage) and single_line auto. It covers the strip check with `countTextRows`, orientation, detection, routing with the non-text drop, reading, assembly (the strip path builds the one-element doc), unrotate and Markdown. It is safe for concurrent use.
  - `func countTextRows(boxes []ocr.Rect, width int) int`.
  - `doc.Page` mapping:
    - `Lines` holds the assembled lines in pixel coordinates of the input image, with `Confidence` = rconf.
    - Each element becomes a `doc.Block` with `Kind` = the Pleias type.
    - `Type`: title → heading, Level 1; heading → heading, Level 2; table → table, with Cells, HeaderRows and `Rows = doc.FoldRows`; everything else → paragraph, with Text (a field's Text is `"label: value"`).
    - `BBox` in pixels; `Lines` as indices into `Page.Lines`.

- [ ] **Step 1: Write the tests.**
  - `TestCountTextRows`: two side-by-side word boxes on one row give 1; two stacked full-width rows give 2; no boxes give 0.
  - `TestReadFixtures`: for each of the 8 fixtures, `Read(png)` gives `Elements` equal to `doc.elements` under Task 8's rules and `Markdown` equal to `markdown` exactly.
  - `TestReadBlank`: a 800×600 white image gives no elements and Markdown `"\n"`.
  - `TestReadConcurrent`: two goroutines reading `dutch` and `korean` at once both match their fixtures. Run under `-race`.
  - `TestPageMapping`: on `korean`, the table block has Cells and `Kind` `"table"`, a heading element maps to Type heading, and every block's `Lines` index into `Page.Lines`.
- [ ] **Step 2: Run them.** Run: `OCRKIT_PLEIAS_BUNDLE=… go test -race ./layout/pleias -run 'TestCountTextRows|TestRead|TestPageMapping'`. Expected: FAIL.
- [ ] **Step 3: Implement `engine.go` and the `Kind` field.**
- [ ] **Step 4: Run the whole suite.** Run: `go vet ./... && OCRKIT_PLEIAS_BUNDLE=… go test -race ./...`, then `go test ./...` without the variable. Expected: all PASS; the bundle tests skip without it.
- [ ] **Step 5: Commit.**

## Closing checks

- `gofmt -l .` prints nothing.
- `go test ./...` passes without `OCRKIT_PLEIAS_BUNDLE`, the same as CI.
- With `OCRKIT_PLEIAS_BUNDLE` set, `go test -race ./layout/pleias` passes, and the per-page time logged by `TestReadFixtures` is reported (no target in this stage).
