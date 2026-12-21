# ocrkit reads its models from ocr-formulas

## Why

ocr-formulas is the one catalogue of models. Adding a model, or a new
PaddleOCR or Pleias version, means adding a formula there. ocrkit and the R
package (ocrformulas) are runtimes that read it. A formula ID means the same
thing in every runtime: the same files and the same pipeline, so the R and
Go readers return the same lines.

## Decisions

- **Catalogue (ocr-formulas)**
  - Schema 2 = schema 1 plus two optional parts. `display` holds `family`,
    `variant`, `languages` and `note`, all strings. Artifacts may carry
    `size` in bytes. Schema 1 files stay valid.
  - Paddle pipelines accept a `.txt` character list (one character per line,
    PaddleOCR's dict format) as `config`, as well as `inference.yml`.
  - Runtimes list only the formulas whose pipeline they implement. Loading
    one they don't implement is an error.
  - Verification claims stay out of formulas. `verification/ocrkit.json`
    records, per formula ID and version, the review score and date in ocrkit.
    verification.md keeps the prose.
- **Pipelines:** `paddle-page-v1` stays the one page-level Paddle pipeline,
  as written in the README. R's `detect_lines` is its reference
  implementation; ocrkit implements it exactly. ocrkit's own DB pipeline
  stays for models given by file, not by formula.
- **Every ocrkit model becomes a formula:** the PaddleOCR v3 language packs,
  v5 (mobile, server, English, Latin) and v6 (tiny, small, medium), all on
  `paddle-page-v1`. The old IDs (`english`, `latin`, ...) stay as aliases of
  `ppocr-v3-<lang>`.
- **ocrkit**
  - It embeds a copy of `formulas/*.json` and `verification/ocrkit.json`. Its
    model list holds the formulas it implements that `verification/ocrkit.json`
    marks as reviewed. Name, languages and note come from `display`; the
    score comes from verification.
  - `ocrkit models update [ref]` downloads the catalogue at a commit (default:
    main's latest), validates every file strictly and saves it in the model
    cache. Later runs use it over the built-in copy. Files are still
    hash-checked when downloaded.
  - File pins (repository, revision, path, size, hash) all come from
    formulas, including the Pleias table model.
- **Settings in ocrkit:** a formula's pipeline fixes the algorithm and its
  defaults (max side 1280, binarisation 0.3, box score 0.5, expansion 1.5,
  150 DPI, no lines dropped, review below the preset threshold). Presets and
  Advanced settings still change those parameters, not the algorithm.
- **R (ocrformulas)**
  - Accepts schema 2 and `.txt` configs.
  - `ocr_models()` skips formulas it can't run and shows display names.
  - Bundles the same snapshot of the catalogue.

## Checks

- R and ocrkit agree line for line (text, box, confidence) on the catalogue
  fixtures. R runs through a test-only `onnxr` stand-in backed by goonnx, so
  both use the same arithmetic and any difference is in the pipeline code.
- Every ocrkit model is re-reviewed under `paddle-page-v1`
  (`TestCatalogueReview`), and the scores are recorded in
  `verification/ocrkit.json` and verification.md.
- Strict validation in Go: duplicate keys, unknown fields, bad IDs, paths and
  hashes are rejected, and each check is tested.

## Left for later

- `paddle-page-v2` with rotated boxes, for skewed scans, in both runtimes.
- ocrkit support for `paddle-ctc-v1` (single-line crops) and the Pleias
  pipelines.
