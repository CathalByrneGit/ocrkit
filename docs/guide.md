# ocrkit guide

The detail behind the [README](../README.md).

## Extraction you can check

Inspired by hosted tools such as LlamaExtract, all of it runs locally:

- **Citations.** Every extracted value records the page, a bounding box (word-level
  where possible) and the OCR line it came from. The web UI shows a crop of
  that region beside each value and keeps the page beside the results: hover a
  field to outline where it was read, and the locate button pins it.
- **Confidence and review.** Each field's confidence combines OCR confidence with
  how the value was found (`key_value` > `label` > `table` > `pattern` > `entity`).
  Fields below the review threshold (default 0.8), and missing or empty ones, are
  flagged.
- **Suggest from a sample.** `ocrkit schema` or the web UI's **Suggest**
  drafts a schema from the key/values, sections (as nested objects) and tables found. Edit it in the field builder
  or as JSON.
- **Batch.** Give the CLI several files, drop several into the web UI, or open
  several in the TUI. `extract -jsonl` writes one JSON record per document;
  `csv -what records` writes one row per document, plus `min_confidence` and
  `review` columns. The web UI's **All** tab shows how many fields need checking
  in each document and downloads the same CSV or JSONL.
- **Agents.** `ocrkit mcp` speaks the Model Context Protocol over stdio, with the tools
  `parse_document`, `extract_fields`, `suggest_schema` and `list_models`.

## Schemas

Schemas nest to any depth. Each of these is accepted:

```json
{
  "invoice_number": "string",
  "bill_to": {"name": "string", "address": "string", "email": "email"},
  "lines": {"type": "array", "items": {"product": {"sku": "string", "name": "string"}, "qty": "integer", "amount": "money"}},
  "tags": {"type": "array", "items": "string"}
}
```

- A plain map of field names to types. A map nested inside it is an object.
- `{"fields": {...}}` with types, `labels` (the words printed on the page), `pattern`
  and `items` per field.
- JSON Schema with `properties`, `items`, `format`, `anyOf` and `$ref`/`$defs`. This
  means the output of Pydantic's `model_json_schema()` or `zod-to-json-schema` can be
  used directly.

How nested fields are filled:
- **Objects.** An object is matched to the section of the page under its label
  ("Bill to:", "Ship to:"). Its fields are then looked up inside that section only,
  so two email addresses on one invoice don't get mixed up. Unlabelled lines in a
  section fill fields called `name` and `address`.
- **Tables.** An array of objects maps onto table columns. Nested row fields such as
  `product.sku` match a "SKU" header.
- **Lists.** An array of a scalar type reads a bullet list under a matching heading,
  or a table column.

Citations are keyed by dotted path (`bill_to.email`, `lines`). CSV output flattens the
values the same way: `lines[0].product.sku`.

![Nested schema in the web UI](screenshots/web-schema.png)

In the web UI, groups and tables collapse to a one-line summary, and each
field's page labels open from its tag button. **Paste JSON** (or Ctrl/Cmd+V
over the field list) loads a schema in any of the forms above. The JSON tab
checks the text as you type and says where it breaks (line and column), and
a run with a broken schema is refused with the same message.

## Models and settings

You choose one model by name. Every model in ocrkit's list is **reviewed**:
it runs fully in ocrkit, in pure Go, and was checked on test pages with this
version. A model downloads the first time you use it (or ahead of time), and
you never have to pick a detector, recogniser or character list. The web UI
has a single **Model** dropdown and the Models tab; the TUI's Models screen
uses `enter`; the CLI takes `-model`:

```sh
ocrkit models list                      # reviewed models, then other installed models
ocrkit md -model ppocr-v6-small scan.png
ocrkit models pull ppocr-v5-latin       # download ahead of time
ocrkit models rm ppocr-v5-latin
```

### Reviewed models

| `-model` | Model | Languages | Size | Read right |
| --- | --- | --- | --- | --- |
| `ppocr-v3-english` (default) | PaddleOCR v3 · English | English | 10 MB | 29/29 |
| `ppocr-v3-latin` | PaddleOCR v3 · Latin | English, French, German, Spanish, Italian, Portuguese, Dutch, Polish, Nordic, Turkish, ... | 10 MB | 29/29 |
| `ppocr-v3-chinese` | PaddleOCR v3 · Chinese | Chinese (simplified/traditional), Japanese, English | 87 MB | – |
| `ppocr-v3-korean` | PaddleOCR v3 · Korean | Korean, English | 16 MB | – |
| `ppocr-v3-eslav` | PaddleOCR v3 · East Slavic | Russian, Ukrainian, Belarusian | 10 MB | – |
| `ppocr-v3-greek` | PaddleOCR v3 · Greek | Greek | 10 MB | – |
| `ppocr-v3-arabic` | PaddleOCR v3 · Arabic | Arabic, Persian, Urdu | 11 MB | – |
| `ppocr-v3-hindi` | PaddleOCR v3 · Hindi | Hindi, Marathi, Nepali | 11 MB | – |
| `ppocr-v3-thai` | PaddleOCR v3 · Thai | Thai | 10 MB | – |
| `ppocr-v3-tamil` | PaddleOCR v3 · Tamil | Tamil | 11 MB | – |
| `ppocr-v3-telugu` | PaddleOCR v3 · Telugu | Telugu | 11 MB | – |
| `ppocr-v6-tiny` | PaddleOCR v6 · Tiny | Chinese, English | 6 MB | 29/29 |
| `ppocr-v6-small` | PaddleOCR v6 · Small | Chinese, English | 31 MB | 29/29 |
| `ppocr-v6-medium` | PaddleOCR v6 · Medium | Chinese, English | 139 MB | 29/29 |
| `ppocr-v5-mobile` | PaddleOCR v5 · Mobile | Chinese, English, Japanese | 22 MB | 29/29 |
| `ppocr-v5-server` | PaddleOCR v5 · Server | Chinese, English, Japanese | 173 MB | 28/29 |
| `ppocr-v5-english` | PaddleOCR v5 · English | English | 13 MB | 29/29 |
| `ppocr-v5-latin` | PaddleOCR v5 · Latin | Latin-script languages | 13 MB | 29/29 |

"Read right" counts strings read correctly on two test invoices (29 known
strings, `models/testdata/review`), with default settings. The review pages
are Latin script, so the other v3 languages are listed unscored. Each model's
files are pinned to the revision that was reviewed and checked by SHA-256.
The v3 models also answer to their old names (`english`, `latin`, ...).
Models sharing a file (the v3 languages share one line finder) keep it until
the last of them is removed. `make embed` compiles the english model into the
binary for offline use.

**Where the list comes from.** The models, their pinned files and their
pipelines are defined in [ocr-formulas](https://github.com/CathalByrneGit/ocr-formulas),
which the [ocrformulas](https://github.com/CathalByrneGit/ocrformulas) R
package reads too. Each reviewed model runs ocr-formulas' `paddle-page-v1`
pipeline step for step, so ocrkit and R return the same lines, boxes and
confidences. ocrkit offers a formula only once `verification/ocrkit.json`
there records a review of its current version. A copy is built into the
binary; `ocrkit models update` fetches the latest (or `ocrkit models update
<branch|tag|commit>`), checks every formula, and keeps it in the cache.
`ocrkit models list` shows which copy is in use.

**Adding a model** happens in ocr-formulas: add the formula, then run the
review test here against it (`scripts/sync-formulas.sh ../ocr-formulas`
copies it in), which downloads each model and fails if one reads worse than
its recorded score, and record the score in `verification/ocrkit.json`:

```sh
OCRKIT_REVIEW=1 go test ./models -run TestCatalogueReview -v -timeout 60m
OCRKIT_REVIEW=1 OCRKIT_REVIEW_ONLY=ppocr-v6-tiny go test ./models -run TestCatalogueReview -v
```

The **Review models** GitHub workflow runs the same test by hand.

### Other models

Anything else on Hugging Face can be tried: search, install and use it, from
the Hugging Face tab or the CLI. These models are **not reviewed**: they may
not run, or read well. They are listed under "Other models", and only they
offer **Override parts** (a different detector, recogniser or character list).

```sh
ocrkit models search paddleocr
ocrkit models install someone/some-ocr-model
ocrkit md -model hf:someone/some-ocr-model/rec.onnx scan.png
ocrkit models info hf:someone/some-ocr-model/rec.onnx     # how it is fed and read
```

What was tried and left out of the reviewed list:
- **docTR CRNN readers** (`Felix92/onnxtr-crnn-*`) read 27 of 29 strings, word
  by word, and pair with another project's line finder.
- **docTR detectors** (`Felix92/onnxtr-db-*`, `-fast-*`, `-linknet-*`) run but miss
  lines: 9 to 27 of 29.
- **PP-OCRv3 English recogniser** `breezedeus/cnocr-ppocr-en_PP-OCRv3` has no € sign.
- **`Felix92/onnxtr-viptr-tiny`** needs operators goonnx lacks (`If`, `ScatterND`).

The models don't have to follow Paddle's conventions. OCR here runs in two
stages: a detector finds the text lines, then a CTC recogniser reads each one.
An installed recogniser is paired with its repo's character list (a `dict.txt`,
a `vocab` in `config.json`, a `character_dict` in `<model>.yml` as PaddlePaddle
exports have, or the model's ONNX metadata) and
with its repo's detector, if it ships one. Otherwise the default DBNet detector
is used. When a model loads, ocrkit finds out:

- the input layout (NCHW or NHWC, channels, fixed height or width)
- the output layout (`[N,T,C]`, `[T,N,C]` or `[N,C,T]`), and whether it gives logits or probabilities
- where the CTC blank is (first or last), and whether there is a space class
- the pixel scaling, colour order and resize mode. It tries each option on
  rendered test words and keeps the one that reads them back correctly.

`models info` and the web result chips show what was found. If a model still
reads poorly, override any of these under Advanced settings → model input, or
with `-norm`, `-color`, `-resize`, `-words`, `-blank`. A model whose repo has no
character list needs `-dict`. To swap a single stage, use the **Override parts**
panel or `-det/-rec/-dict hf:owner/repo/path`.

What doesn't work yet:

- encoder-decoder recognisers such as TrOCR or Donut
- models that need ONNX Runtime contrib ops (many quantized exports)

Recognisers trained on single words have no space class, so ocrkit splits each
line at its gaps and reads it word by word. Monospaced text can split
mid-word.

**Advanced settings** apply per run, from the web UI's panel, the TUI's `A`
overlay or CLI flags:

| Setting | Default | Effect |
| --- | --- | --- |
| preset | balanced | `fast` (736 px, 150 DPI), `balanced`, `accurate` (1600 px, 300 DPI, keeps fainter text) |
| detector size `-max-side` | 1280 (960) | longest side fed to the detector; raise for small print |
| pixel / box threshold | 0.3 / 0.5 (0.3 / 0.6) | detection sensitivity |
| box expansion `-unclip` | 1.5 (1.8) | grow boxes before recognition |
| min line confidence `-min-conf` | keep all (0.5) | drop uncertain lines |
| PDF DPI `-dpi` | 150 (200) | PDF render resolution |
| review below `-review-below` | the model's threshold, 0.5 (0.8) | flag low-confidence fields |
| tables `-layout` | builtin | `pleias`: rebuild tables with Pleias-OCR's structure model ([Tables](#tables)) |
| model input `-norm -color -resize -words -blank` | auto | recogniser scaling (`paddle`, `imagenet`, `unit`, `raw`), `rgb`/`bgr`, `pad`/`stretch`, word-by-word, blank `first`/`last` |

The first default is `paddle-page-v1`'s, used by every reviewed model; the
one in brackets applies to models you install yourself or give with
`-det/-rec/-dict`. A setting left at its default follows the model.

### Pleias readers

`-model` also accepts readers ported to Go from Pleias-OCR. Each
downloads its files on first use (or `ocrkit models pull <id>`), checked
against the hashes in ocr-formulas. `-det/-rec/-dict` and the detector
settings do not apply to them; lines under 0.8 confidence are flagged.

| `-model` | Input | Notes |
| --- | --- | --- |
| `pleias-document` | pages | Pleias-OCR's whole page pipeline: printed text in several scripts, handwriting and maths sent to their own readers, orientation, layout, tables; about 90 MB |
| `pleias-extended-document` | pages | as `pleias-document`, plus handwriting readers for CJK, right-to-left and other scripts; about 180 MB |
| `pleias-printed` | pages | `pleias-document`, reading everything as print |
| `pleias-handwriting` | pages | finds lines with LineNet, reads Latin handwriting |
| `pleias-handwriting-line` | a 64 px high crop, 8 to 4096 px wide | Latin handwriting |
| `pleias-math-line` | a 96 px high crop, 16 to 2048 px wide | one formula as LaTeX |

The line readers match Pleias's Python on its sample crops, and
`pleias-document` matches its elements and Markdown on the test pages. On printed
text the handwriting reader can confuse symbols, such as € with £. They
are CLI and MCP options; the web and terminal UIs do not list them.

### Myna reader

`-model myna-document` is a Go port of the raster path of
[myna-ocr](https://pypi.org/project/myna-ocr/) 1.0.0: skew and orientation,
line finding, routed recognisers for many scripts, layout, tables, reading
order and formulas as LaTeX. PDFs are rendered at 200 dpi.

On eight sample pages seven give the same HTML as myna-ocr, and the eighth
differs in one line. These took about 1.5 to 5 s a page on 4 cores, about
twice as long as myna-ocr.

Not ported: the PDF text layer (myna-ocr takes text from it where it can;
ocrkit reads every PDF page as a scan), searchable PDF and overlay output.
On very large pages the skew search takes an even sample of the ink where
myna-ocr takes a random one. Table cells have no boxes of their own.

### OCRia-nano reader

`-model ocria-nano-document` finds, routes and reads lines with a Go port of
the OCRia-nano reader in [LiteParse](https://github.com/run-llama/liteparse);
ocrkit's own layout, tables and Markdown then write the document, so its
output differs from LiteParse's. PDFs are rendered at 250 dpi.

The models are not open source. `ocrkit models pull -accept-license
ocria-nano-document` downloads them once you have read and accepted the
[OCRia-nano Model License](https://huggingface.co/llamaindex/OCRia-nano/blob/main/LICENSE),
which also covers the text they produce.

Compared with LiteParse's reader on eight sample pages:

- the same line boxes on all eight, but for one line;
- the same text on 95% or more of lines on six;
- less on two with very small print: 64% on an Arabic table and 81% on a
  maths page. The recognisers are quantised, which goonnx runs in floating
  point; onnxruntime with its integer fusions switched off differs from
  itself by as much on those pages.

It is slower than LiteParse: about 11 s for a dense table page on 4 cores,
against 4.5 s on one. LiteParse's table model and its tiling of very large
pages are not ported.

### Tables

By default ocrkit builds tables from where text sits on the page. That
handles ruled and borderless tables, but not cells that wrap onto several
lines (the table stops after the first row) or headers that span columns (they
drop out of the table). `-layout pleias`, or **Advanced settings → Tables →
Pleias model**, or the TUI's `A` overlay, rebuilds tables with `rel2`, the
4M-parameter table structure model of
[Pleias-OCR](https://huggingface.co/PleIAs/Pleias-OCR) (MIT). It predicts
which lines share a row, a column and a cell, which are headers, and how far
cells span. ocrkit runs it in Go on the lines its own OCR read, whichever
model read them. Its two files (16 MB) download the first time it is used, or
ahead of time with `ocrkit models pull pleias-tables`. On the test pages it
adds about 0.1 s a page:

```
$ ocrkit md -layout pleias spanning.png      # built-in: "Q1 Q2" and "Product" fall out
| Product | Q1 Units | Q1 Value | Q2 Units | Q2 Value |
| --- | --- | --- | --- | --- |
| Widget | 120 | 2,400 | 140 | 2,800 |
```

Spanning cells fill every column they cover, and stacked header rows fold
into one ("Q1 Units"), so Markdown, CSV and schema extraction read them as
usual. The JSON output keeps each cell's row, column, spans, lines and box
under `cells`, with `header_rows`. When rel2's grid for a table has more
empty cells than the built-in one, the built-in table is kept. Pleias's
reading order, page roles and form fields aren't used.

## Terminal UI

Built on Bubble Tea v2 and the `go.kenn.io/kit` terminal packages: split
layout, Markdown rendering, help footer and overlays. It uses the kit-ui
palette and picks light or dark from the terminal background. Hub results
and files are OSC 8 links.

![TUI](screenshots/tui-md.png)

## Web UI

Drop one document or a batch. Each document's fields sit beside the page they
were read from. **All** sums up a batch and exports it. The Models tab lists
the reviewed models, one row per family with a size or language picker, and
**Use**, download and remove; models installed from search are listed under
Other models. The Hugging Face tab searches, installs and checks the rest.

A Svelte 5 app made from [kit-ui](https://github.com/kenn-io/kit-ui)
components, in `web/ui`. `make web` builds it into `web/static`, which the
binary embeds. kit-ui is pinned to a commit SHA in `web/ui/package.json`.
Only the shiki grammars the UI uses (JSON, YAML) are bundled; see
`web/ui/vite.config.ts`.

For development, run `ocrkit serve` and `npm run dev` in `web/ui`. Vite
proxies `/api` to port 8080.

![Web UI: fields with their sources, and the page they were read from](screenshots/web-extract.png)

![Web UI: a batch, with fields to check per document](screenshots/web-batch.png)

## Building from source

```sh
make build    # bin/ocrkit, models download on first use
make embed    # offline binary with the english model compiled in
make web      # rebuild the web UI
make dist     # cross-compile for linux, darwin and windows on amd64 and arm64
```

To work on goonnx and ocrkit together, clone them side by side and use a
workspace, so ocrkit builds against your local goonnx:

```sh
go work init ./ocrkit ./goonnx
```

On macOS, clear a downloaded binary's quarantine first:
`xattr -d com.apple.quarantine ocrkit-darwin-*`. Releases include
`SHA256SUMS` to check downloads against.
