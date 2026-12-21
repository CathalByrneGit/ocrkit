# Pleias-OCR engine in Go

## Intent

Someone who hears "Pleias released a new OCR model" should be able to pick
"Pleias-OCR" in ocrkit and get what Pleias's own engine gives them: the page
turned upright, every line found and read by the right reader (printed or
handwritten, Latin, CJK, right-to-left, other scripts, maths), in reading
order, with tables rebuilt. No choosing detectors or readers. ocrkit runs it
in pure Go on goonnx, so it keeps ocrkit's single binary, its extraction and
CSV, its UIs.

The way to get there is to copy the creators' own Python setup
(`pleias_ocr/` in PleIAs/Pleias-OCR and PleIAs/Pleias-OCR-Extended, MIT) step
by step, checking each step against Pleias's own output.

## Goals

- `-model pleias-ocr` and `-model pleias-ocr-extended`: two catalogue models,
  each one choice, downloading on first use.
- The same pipeline as `pleias_ocr.engine.PleiasOCR.predict_image`, driven by
  the bundle's `manifest.json` (models, configs, defaults), so a Pleias
  upgrade that changes only the bundle needs only a new pinned revision.
- Output as ocrkit's `doc.Document` (so Text, JSON, fields, CSV, schema
  extraction work as for every model), and Markdown as Pleias writes it.
- Every stage checked against Pleias's Python on fixture pages.

## Non-goals

- Sheet music (`det_music`, `omr_runtime`, `music.py`): its own runtime,
  a later project.
- The handwriting language model ("engram", `use_hw_engram`): Pleias-OCR
  ships its decoder but no pack, so regular Pleias already reads handwriting
  greedily; only Extended ships the pack, as Python pickles, which ocrkit
  won't load. Extended handwriting is read greedily too. *(Decided here.)*
- Ancient scripts (`rec_ancient`, Extended): Pleias runs them through a
  separate class, `PleiasAncientOCR`, with its own detector decoding, not
  through `predict_image`. A possible later catalogue entry of its own.
  *(My call, from reading the code.)*
- The GPU and PyTorch paths (`gpu.py`, `torch_engine.py`).
- Pleias's `single_line`/`script`/`handwriting` overrides as user settings:
  they stay at `auto`. *(Builder may expose later.)*

## Anti-goals

- A Pleias catalogue entry that doesn't run the whole engine it names.
- Output that silently differs from Pleias's on the fixture pages beyond the
  tolerance the tests set.
- A change to how any other model reads.

## Constraints

- Pure Go on goonnx; all 12 core models were checked to load (`models
  check`): det, orient2_page, orient2_line, route_v2_enc, route_v2_page,
  rec_base, rec_cjk, rec_rtl, rec_world, math1d_v2_enc,
  math1d_v2_dec_step_kv, linenet_v4. The Extended readers (rec_hw_cjk,
  rec_hw_rtl, rec_hw_world) must be checked in stage 3.
- OpenCV and NumPy behaviour the Python relies on (resize interpolation,
  warps, morphology, connected components, rounding) must be matched where it
  changes results; the table work found OpenCV 5.1's float32 bilinear warp
  and matched it exactly.
- Reference outputs come from the pinned Pleias revision run with
  onnxruntime + opencv-python-headless + numpy + pillow (the scratch venv used
  for the table fixtures), by a committed script run by hand, like
  `layout/pleias/testdata/reference.py`.
- Licence: Pleias-OCR is MIT; NOTICE already credits the table port and is
  extended to the whole engine.

## Approaches

- **A. Port everything at once.** Nothing usable lands for a long time and
  early mistakes surface late.
- **B. Port only reading, keep ocrkit's layout.** Smaller, but results
  wouldn't match Pleias (reading order, maths, Markdown): picking Pleias
  wouldn't give Pleias.
- **C. Port in stages, each verified against Pleias (chosen).** Stage 1
  printed pages, stage 2 maths and Latin handwriting (then "Pleias-OCR" joins
  the catalogue), stage 3 Extended's readers (then "Pleias-OCR-Extended"
  joins). Each stage is testable on its own, and nothing joins the catalogue
  until it runs the whole engine it names.

## Design

### Where it lives

- `layout/pleias` (exists: rel2 features, decoding, tablefmt) grows into the
  engine, or a sibling `engine/pleias` package holds the pipeline and reuses
  `layout/pleias` for rel2. *(Builder's call; one package per Python module
  is a good guide: det, orient, route, rec, math, layout, markdown.)*
- A `Bundle` type reads `manifest.json` and opens sessions on goonnx; lazy
  models open on first use, as `LazyOrtSession` does.

### Pipeline (mirrors `predict_image`)

1. Grayscale; dark-microfilm normalisation (`normalize_dark_microfilm`).
2. Strip check: short wide images run the detector and, with ≤1 text row,
   are read as one line (`single_line="auto"`).
3. Orientation: `orient_page` (90/270) with the line-flip vote
   (`line_flip_vote`, 180), as the Python gates them.
4. Detection: `detect_page` → line boxes, quads, regions (signature, barcode,
   qr_code, image, separator).
5. Routing: `UnifiedRouterV2.route` → per-line script (base, cjk, rtl, world,
   + math), handwriting probability, page handwriting score; non-text lines
   dropped.
6. Handwritten pages: LineNet segmentation (`LazyLineNet`) replaces the boxes,
   then re-route.
7. Recognition: `TextRecognizer.read_page`, greedy CTC per group, handwriting
   specialists lazily (`rec_hw_latin`; Extended: `rec_hw_cjk`, `rec_hw_rtl`,
   `rec_hw_world`), including `hw_crop` for handwriting crops.
8. Maths: `Math1DReader.apply` (encoder + KV-cache decoder, pregate, accept,
   prose splice).
9. Layout: `RelV2Layout.assemble_page`, the whole of it now: reading order
   (`log_hinge_jml` decoder), element classes, fields, tables (already
   ported), regions; then unrotate.
10. Markdown: `to_markdown` / `_vendor/markdown.py`.

### Into ocrkit

- A catalogue `Entry` gains an engine form: `Engine: "pleias"` plus the
  bundle's pinned files (`onnx/*` the manifest names, configs, vocabs),
  instead of Det/Rec/Dict. Size, Ready, Pull, Remove work on that file list.
  The engram files are not part of the entry.
- `app.Process`: when the model is a Pleias engine, each page runs the Pleias
  pipeline instead of `ocr.Engine` + `doc.Analyze`. Its elements map onto
  `doc.Page`: lines (with boxes, confidences) and blocks (title→heading
  level 1, heading→heading, paragraph, list items, table with Cells and
  HeaderRows, field, equation, caption, footnote, header/footer/page_number
  as furniture). `Result.Markdown` is Pleias's Markdown; Text, JSON and
  extraction come from the Document.
- Settings that don't apply to Pleias (detector tuning, model input, the
  Tables choice) are ignored for it, and the UIs say so where they show them.
  *(Builder's call how.)*
- `ModelInfo` reports the Pleias pipeline (which readers ran) for `models
  info` and the web's "How the model read it".

### Stages and when entries join

| Stage | Ports | Verified by | Catalogue |
|---|---|---|---|
| 1 Printed | 1-5, 7 (printed groups), 9, 10 | fixture pages: printed Latin, a rotated page, a table page, a CJK or RTL line | none |
| 2 Maths, Latin handwriting | 6, 7 (rec_hw_latin, hw_crop), 8 | a maths page, a handwritten page | **Pleias-OCR** joins, after the review test |
| 3 Extended | rec_hw_cjk, rec_hw_rtl, rec_hw_world | non-Latin handwriting lines | **Pleias-OCR-Extended** joins (without sheet music and ancient scripts, noted on the entry) |

Each stage: reference script output committed as fixtures; Go tests compare
boxes (within a pixel), routes, texts (exact) and element order/types
(exact) per fixture page.

### Review

The catalogue review test reads its two invoices with each Pleias entry like
every other model; its score is recorded. Non-Latin fixtures are covered by
the stage tests, not the review score.

## Left to the builder

- Package layout, names, and how lazy sessions are cached.
- Fixture pages: synthetic, generated as the invoices were (the downloaded
  Pleias files include no sample pages); none from third parties without a
  licence.
- Tolerances where float order makes exact equality impossible (state them in
  the tests).
- How the UIs mark settings that don't apply.
