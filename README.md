# ocrkit

A portable OCR toolkit in one static Go binary: OCR, image or PDF to Markdown,
plain text, JSON, schema-driven field extraction and CSV export, one document
or a whole batch. It runs on [goonnx](https://github.com/CathalByrneGit/goonnx),
a pure-Go ONNX runtime. Language packs for eleven script families work out of
the box. Other text detectors and recognisers can be searched for and
installed from Hugging Face, and [some are known to work](#known-to-work).
Tables with wrapped cells or spanning headers can be rebuilt with
[Pleias-OCR's table structure model](#tables).

```sh
ocrkit md invoice.png                 # Markdown
ocrkit extract -schema s.json a.pdf   # JSON fields
ocrkit csv -what tables invoice.png   # CSV
ocrkit tui *.png                      # terminal UI
ocrkit serve                          # web UI on http://127.0.0.1:8080
ocrkit md -layout pleias report.pdf   # tables rebuilt by a structure model
ocrkit models known                   # Hugging Face models checked to read well
ocrkit models search paddleocr        # Hugging Face search, with sizes and links
ocrkit schema sample.pdf > s.json     # suggest a schema from a sample
ocrkit csv -what records -schema s.json -o out.csv docs/*.pdf   # batch, one row per document
ocrkit mcp                            # MCP server for agents
```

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

![Nested schema in the web UI](docs/screenshots/web-schema.png)

In the web UI, groups and tables collapse to a one-line summary, and each
field's page labels open from its tag button. **Paste JSON** (or Ctrl/Cmd+V
over the field list) loads a schema in any of the forms above. The JSON tab
checks the text as you type and says where it breaks (line and column), and
a run with a broken schema is refused with the same message.

## Models and settings

You choose one model. It can be a language pack or an OCR recogniser
installed from Hugging Face. The web UI has a single **Model** dropdown and a
**Use** button on the Models and Hugging Face tabs; the TUI's Models screen
uses `enter`; the CLI takes `-model`:

```sh
ocrkit models list                      # packs and installed models, with their IDs
ocrkit models install PaddlePaddle/PP-OCRv6_small_rec_onnx
ocrkit md -model PaddlePaddle/PP-OCRv6_small_rec_onnx scan.png
ocrkit models info PaddlePaddle/PP-OCRv6_small_rec_onnx    # how it is fed and read
```

The language packs are PaddleOCR models (PP-OCRv3 detection, PP-OCRv5
recognition) from [monkt/paddleocr-onnx](https://huggingface.co/monkt/paddleocr-onnx),
pinned and checked by SHA-256:

| Pack | Scripts | Size |
| --- | --- | --- |
| english | English | 8 MB |
| latin | English, French, German, Spanish, Italian, Portuguese, Dutch, Polish, Nordic, Turkish, ... | 8 MB |
| chinese | Chinese (simplified/traditional), Japanese, English | 84 MB |
| korean | Korean, English | 13 MB |
| eslav | Russian, Ukrainian, Belarusian | 8 MB |
| greek | Greek | 8 MB |
| arabic | Arabic, Persian, Urdu | 9 MB |
| hindi | Hindi, Marathi, Nepali | 9 MB |
| thai | Thai | 8 MB |
| tamil | Tamil | 9 MB |
| telugu | Telugu | 9 MB |

The size is the pack's recogniser. All packs share one 2.4 MB detector. A pack
downloads the first time it's used, or ahead of time with
`ocrkit models pull <pack>` or the Models tab. `ocrkit models rm <pack>`, the
Models tab's bin icon or the TUI's `x` removes it again. The shared detector
goes with the last pack. `make embed` compiles a pack into the binary for
offline use.

### Known to work

These Hugging Face models were installed with `ocrkit models install <repo>`
and run with ocrkit's defaults on two test invoices (29 known strings). They
were checked in December 2026; `ocrkit models known` and the Hugging Face
tab list them too.

| Repo | Reads | Size | Read right | Notes |
| --- | --- | --- | --- | --- |
| [PaddlePaddle/PP-OCRv6_tiny_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx) | text | 4 MB | 29/29 | fastest |
| [PaddlePaddle/PP-OCRv6_small_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx) | text | 21 MB | 29/29 | |
| [PaddlePaddle/PP-OCRv6_medium_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | text | 77 MB | 29/29 | |
| [PaddlePaddle/PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx) | text | 17 MB | 29/29 | Chinese, English, Japanese |
| [PaddlePaddle/PP-OCRv5_server_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_onnx) | text | 85 MB | 29/29 | slow on CPU |
| [PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx) | text | 8 MB | 29/29 | English |
| [PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx) | text | 8 MB | 29/29 | Latin-script languages |
| [Felix92/onnxtr-crnn-mobilenet-v3-small](https://huggingface.co/Felix92/onnxtr-crnn-mobilenet-v3-small) | text | 8 MB | 27/29 | docTR CRNN, reads word by word |
| [Felix92/onnxtr-crnn-mobilenet-v3-large](https://huggingface.co/Felix92/onnxtr-crnn-mobilenet-v3-large) | text | 18 MB | 27/29 | docTR CRNN, reads word by word |
| [Felix92/onnxtr-crnn-vgg16-bn](https://huggingface.co/Felix92/onnxtr-crnn-vgg16-bn) | text | 63 MB | 27/29 | docTR CRNN, slow on CPU |
| [PaddlePaddle/PP-OCRv6_tiny_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx) | lines | 2 MB | 29/29 | detector: use with `-det` |
| [PaddlePaddle/PP-OCRv6_small_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx) | lines | 10 MB | 29/29 | detector |
| [PaddlePaddle/PP-OCRv5_mobile_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx) | lines | 5 MB | 29/29 | detector |
| [PaddlePaddle/PP-OCRv6_medium_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx) | lines | 62 MB | 29/29 | detector |
| [PaddlePaddle/PP-OCRv5_server_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det_onnx) | lines | 88 MB | 29/29 | detector, slow on CPU |
| [PleIAs/Pleias-OCR](https://huggingface.co/PleIAs/Pleias-OCR) | tables | 16 MB | – | `rel2` only, for `-layout pleias`: see [Tables](#tables) |

Recognisers run with the default detector, and detectors with the english
pack's recogniser. Detectors replace the default one under **Override parts**,
or with `-det hf:PaddlePaddle/PP-OCRv6_small_det_onnx/inference.onnx`.

What was tried and left out:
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
| detector size `-max-side` | 960 | longest side fed to the detector; raise for small print |
| pixel / box threshold | 0.3 / 0.6 | detection sensitivity |
| box expansion `-unclip` | 1.8 | grow boxes before recognition |
| min line confidence `-min-conf` | 0.5 | drop uncertain lines |
| PDF DPI `-dpi` | 200 | PDF render resolution |
| review below `-review-below` | 0.8 | flag low-confidence fields |
| tables `-layout` | builtin | `pleias`: rebuild tables with Pleias-OCR's structure model ([Tables](#tables)) |
| model input `-norm -color -resize -words -blank` | auto | recogniser scaling (`paddle`, `imagenet`, `unit`, `raw`), `rgb`/`bgr`, `pad`/`stretch`, word-by-word, blank `first`/`last` |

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
model read them. Install its two files (16 MB) once:

```sh
ocrkit models install PleIAs/Pleias-OCR -p rel2.onnx -p rel2_gemb.npy
```

or pick it under **Find tables** in the Hugging Face tab. On the test pages it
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

![TUI](docs/screenshots/tui-md.png)

## Web UI

Drop one document or a batch. Each document's fields sit beside the page they
were read from. **All** sums up a batch and exports it. The Models tab lists
the packs and installed models, with **Use**, download and remove. The Hugging
Face tab starts from the models known to work, then searches, installs and
checks the rest.

A Svelte 5 app made from [kit-ui](https://github.com/kenn-io/kit-ui)
components, in `web/ui`. `make web` builds it into `web/static`, which the
binary embeds. kit-ui is pinned to a commit SHA in `web/ui/package.json`.
Only the shiki grammars the UI uses (JSON, YAML) are bundled; see
`web/ui/vite.config.ts`.

For development, run `ocrkit serve` and `npm run dev` in `web/ui`. Vite
proxies `/api` to port 8080.

![Web UI: fields with their sources, and the page they were read from](docs/screenshots/web-extract.png)

![Web UI: a batch, with fields to check per document](docs/screenshots/web-batch.png)

## Install

Download a binary for Linux, macOS or Windows (amd64 or arm64) from the
[releases page](https://github.com/CathalByrneGit/ocrkit/releases), check it
against `SHA256SUMS`, and put it on your `PATH`. On macOS, clear the download
quarantine first: `xattr -d com.apple.quarantine ocrkit-darwin-*`.

Or with Go:

```sh
go install github.com/CathalByrneGit/ocrkit/cmd/ocrkit@latest
```

Or from a checkout:

```sh
make build    # bin/ocrkit, models download on first use
make embed    # offline binary with a language pack compiled in
make web      # rebuild the web UI
make dist     # cross-compile for linux, darwin and windows on amd64 and arm64
```

To work on goonnx and ocrkit together, clone them side by side and use a
workspace, so ocrkit builds against your local goonnx:

```sh
go work init ./ocrkit ./goonnx
```

## Licence

MIT, see [LICENSE](LICENSE). The table structure code in `layout/pleias` is
ported from Pleias-OCR (MIT); see [NOTICE](NOTICE).
